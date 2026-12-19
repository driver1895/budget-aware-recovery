"""Cross-check the GPU probe receipt against the eight saved batches, without loading weights."""

import math

from recovery.records import digest

from .inputs import read_json, require


def probe_gate(logs):
    winning_families = {family for log in logs for family in log["wins"]}
    active = sum(log["active"] for log in logs)
    premature = sum(log["quit_wins"] for log in logs)
    return dict(families=len(winning_families), active=active, quit_wins=premature,
                passed=len(logs) == 8 and len(winning_families) >= 2 and
                any(log["pg_norm"] > 0 for log in logs) and 2 * premature <= active)


def check_batch(log, index, data):
    roots = data["probe"][index]["roots"]
    require(log["batch"] == index and log["roots"] == roots, f"Probe batch {index} has different roots")
    rewards = log["rewards"]
    require(len(rewards) == 2 * len(roots) == 16 and
            all(type(r) is int and r in (-1, 0, 1) for r in rewards), "Invalid probe rewards")
    winners = [data["inputs"][key]["fid"] for key, a, b in zip(roots, rewards[::2], rewards[1::2])
               if a != b and max(a, b) == 1]
    active = sum(a != b for a, b in zip(rewards[::2], rewards[1::2]))
    require(log["active"] == active and log["wins"] == winners and
            type(log["quit_wins"]) is int and 0 <= log["quit_wins"] <= active - len(winners),
            f"Probe batch {index} disagrees with its paired rewards")
    norm = log["pg_norm"]
    require(math.isfinite(norm) and norm >= 0 and (active or norm == 0) and
            0 <= log["peak"] <= 0.02 and 0 <= log["net"] <= 0.05,
            f"Invalid probe gradient or replay error at batch {index}")


def probe_receipt(directory, identity, data):
    """Derive a receipt from the stored run, including the input and log identities."""
    require(read_json(directory / "inputs.json") == identity,
            "Probe and comparison differ in inputs, runtime, device or source files")
    arm = directory / "probe"
    start = read_json(arm / "start.json")
    result = read_json(arm / "done.json")
    require(start["arm"] == result["arm"] == "probe" and start["tiny"] is False and
            start["start"] == result["start"] == result["end"] and result["steps"] == len(data["probe"]) == 8,
            "Expected a completed frozen 4B probe")
    logs = []
    for index in range(8):
        log = read_json(arm / f"step-{index:02d}.json")
        check_batch(log, index, data)
        logs.append(log)
    gate = probe_gate(logs)
    require(result["gate"] == gate and result["gate"]["passed"] is gate["passed"],
            "Recorded probe gate disagrees with the eight batch summaries")
    return dict(result, inputs_digest=digest(identity), batches_digest=digest(logs))


def verify_probe(directory, identity, data):
    receipt = read_json(directory / "probe_receipt.json")
    expected = probe_receipt(directory, identity, data)
    require(digest(receipt) == digest(expected), "Probe receipt differs from the saved run")
    require(expected["gate"]["passed"] is True, "No passing probe on the starting adapter")
    return expected
