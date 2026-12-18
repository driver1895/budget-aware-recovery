"""Matched supervised and online updates in the offline simulator."""

import gc
import math
import random
import time

import torch

from recovery.protocol import issue
from recovery.records import compact, digest, restore

from .experiment import current, evaluate, mark, outside, simulate
from .inputs import read_json, require, write_json
from .policy import CAP, SEED, Policy, adapter_digest, adapter_params, build_model, save_adapter

LEARNING_RATE = 5e-6
SUPERVISION_WEIGHT = 0.2


def rollout(policy, row, split, batch, slot, replicate):
    public = row["x"]
    teacher, start = restore(public)
    world_seed = [SEED, split, batch, slot]
    draw = random.Random(digest(world_seed))
    index = draw.choices(range(len(teacher.prior)), [weight for _, weight in teacher.prior])[0]
    turns = []

    def choose(view):
        case = current(public, view)
        seed = int(digest(world_seed + [replicate, len(turns)])[:15], 16)
        turn = policy.generate(case, seed)
        turn["reason"] = turn["error"] or issue(view, turn["action"])
        turn["outside"] = turn["action"] == "unresolved" and outside(compact(case))
        turns.append(turn)
        return turn["action"], turn["reason"], turn["key"]

    result = simulate(start, teacher.prior[index][0], choose)
    reward = mark(result, any(turn["outside"] for turn in turns))
    return dict(fid=row["fid"], world=index, slot=slot, rep=replicate, turns=turns, result=result, r=reward)


def probe_gate(logs):
    winning_families = {family for log in logs for family in log["wins"]}
    active = sum(log["active"] for log in logs)
    premature = sum(log["quit_wins"] for log in logs)
    return dict(families=len(winning_families), active=active, quit_wins=premature,
                passed=len(logs) == 8 and len(winning_families) >= 2 and
                any(log["pg_norm"] > 0 for log in logs) and 2 * premature <= active)


def policy_gradient(policy, params, episodes):
    """Replay two trajectories per start and return their leave-one-out gradient."""
    require(bool(episodes) and len(episodes) % 2 == 0, "Expected two trajectories per start")
    policy.model.zero_grad(set_to_none=True)
    nstarts = len(episodes) // 2
    active = premature = tokens = back_tokens = 0
    peak = net = 0.0
    wins = []
    for first, second in zip(episodes[::2], episodes[1::2]):
        require(first["slot"] == second["slot"] and first["world"] == second["world"],
                "Trajectory pairs must share the same start and sampled world")
        difference = first["r"] - second["r"]
        if difference:
            active += 1
            winner = first if difference > 0 else second
            if winner["r"] == 1:
                wins.append(winner["fid"])
            premature += int(winner["turns"][0]["outside"])
        for episode, sign in ((first, -1), (second, 1)):
            for turn in episode["turns"]:
                lp, error, drift = policy.replay(turn)
                peak, net = max(peak, error), max(net, drift)
                tokens += len(turn["tokens"])
                if difference:
                    (sign * 0.5 * difference * lp / nstarts).backward()
                    back_tokens += len(turn["tokens"])
                del lp
    require(all(p.grad is not None or not back_tokens for p in params), "Disconnected policy gradient")
    grad = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
    norm = float(torch.stack([g.norm() for g in grad]).norm())
    require(math.isfinite(norm) and (active or norm == 0), "Invalid policy gradient")
    policy.model.zero_grad(set_to_none=True)
    return grad, dict(active=active, wins=wins, quit_wins=premature, peak=peak, net=net,
                      tokens=tokens, back_tokens=back_tokens, pg_norm=norm)


def batch_step(policy, params, optimizer, rows, batch, split, index, arm, output, save_traces=False):
    started = time.monotonic()
    episodes = [rollout(policy, rows[key], split, index, slot, replicate)
                for slot, key in enumerate(batch["roots"]) for replicate in (0, 1)]
    if save_traces:
        write_json(output / f"episodes-{index:02d}.json", episodes)
    pg, metrics = policy_gradient(policy, params, episodes)
    metrics.update(batch=index, roots=batch["roots"], rewards=[ep["r"] for ep in episodes],
                   trace=digest([[ep["world"], ep["r"], [t["tokens"] for t in ep["turns"]]]
                                 for ep in episodes]))
    if optimizer is not None:
        anchor_loss = 0.0
        for key in batch["anchors"]:
            loss = SUPERVISION_WEIGHT * policy.supervised_loss(rows[key]) / len(batch["anchors"])
            anchor_loss += float(loss.detach())
            loss.backward()
        ce_norm = float(torch.stack([p.grad.norm() for p in params]).norm())
        require(ce_norm > 0 and math.isfinite(ce_norm), "Invalid supervised gradient")
        if arm == "R":
            for param, gradient in zip(params, pg):
                param.grad.add_(gradient)
        before_clip = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        policy.cache.clear()
        metrics.update(anchor=anchor_loss, ce_norm=ce_norm, preclip=float(before_clip),
                       end=adapter_digest(policy.model))
    metrics["seconds"] = time.monotonic() - started
    write_json(output / f"step-{index:02d}.json", metrics)
    return metrics


def run_arm(data, arm, output, tokenizer, device, deadline, *, base=None, adapter=None,
            initial=None, cap=CAP, save_traces=False):
    require(arm in {"probe", "B", "S", "R"}, "Unknown training arm")
    output.mkdir()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = build_model(base, adapter, tokenizer, device)
    policy = Policy(model, tokenizer, deadline, cap=cap)
    params = adapter_params(model)
    start = adapter_digest(model)
    require(initial is None or initial == start, "Initial adapter differs from the approved probe")
    write_json(output / "start.json", dict(arm=arm, start=start, device=str(device), tiny=base is None))
    optimizer = (torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.0)
                 if arm in {"S", "R"} else None)
    split = "probe" if arm == "probe" else "train"
    logs = []
    zeros = 0
    if arm != "B":
        for index, batch in enumerate(data[split]):
            log = batch_step(policy, params, optimizer, data["inputs"], batch, split, index, arm,
                             output, save_traces)
            logs.append(log)
            zeros = 0 if log["pg_norm"] else zeros + 1
            print(f"{arm} batch {index + 1}, unequal rewards {log['active']}, PG norm {log['pg_norm']:.5g}",
                  flush=True)
            require(optimizer is None or zeros < 8, "Eight consecutive zero policy-gradient batches")
    end = adapter_digest(model)
    summary = dict(arm=arm, start=start, end=end, steps=len(logs),
                   train_seconds=sum(log["seconds"] for log in logs))
    if arm == "probe":
        require(start == end, "Probe modified the initial adapter")
        summary["gate"] = probe_gate(logs)
    else:
        if optimizer is not None:
            require(start != end, "Training did not modify the initial adapter")
            optimizer.zero_grad(set_to_none=True)
            del optimizer
            first_key = data["train"][0]["roots"][0]
            summary["adapter"] = save_adapter(policy, output, data["inputs"][first_key]["x"])
        model.eval()
        started = time.monotonic()
        if save_traces:
            with (output / "paths.jsonl").open("x", encoding="utf-8") as stream:
                result = evaluate(data, policy.greedy, stream)
        else:
            result = evaluate(data, policy.greedy)
        write_json(output / "eval.json", result)
        summary.update(eval_seconds=time.monotonic() - started, generations=len(policy.cache))
    if device.type == "cuda":
        summary.update(gpu_peak_bytes=torch.cuda.max_memory_allocated(device),
                       gpu_reserved_bytes=torch.cuda.max_memory_reserved(device))
    write_json(output / "done.json", summary)
    return summary


def run_comparison(data, output, tokenizer, device, deadline, **settings):
    results = {}
    for arm in ("B", "S", "R"):
        results[arm] = run_arm(data, arm, output / arm, tokenizer, device, deadline, **settings)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    require(len({result["start"] for result in results.values()}) == 1,
            "Comparison arms did not start from the same adapter")
    supervised, online = (read_json(output / arm / "step-00.json") for arm in ("S", "R"))
    require(all(supervised[key] == online[key] for key in ("trace", "anchor", "ce_norm", "pg_norm")),
            "S and R did not share the initial sample and supervised objective")
    write_json(output / "comparison.json", results)
    return results
