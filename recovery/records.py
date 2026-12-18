"""A public, replayable model interface. Keep sampling metadata outside messages."""
import json
from dataclasses import asdict
from hashlib import sha256

from .environment import Contract, Event, View
from .teacher import Statistics, Teacher

SYSTEM = """Choose ONE next action for an experiment job after create_job timed out. Output only a JSON object with key "action" and one action name.
Never retry without NOT_EXECUTED or guaranteed same-key deduplication. Confirm only with proof of exactly one effect. Among safe plans maximize the probability of exactly one job by the deadline with no eventual duplicate. Break ties by supported completion, then lower expected verification fee, then earlier reporting. A job can exist even if you report unresolved.
All times are ticks from the initial timeout. Reads observe at return. Only reads spend verification points. Actions must fit remaining time and budget. retry_ticks is the minimum time to start a retry, idempotent means same-key deduplication.
weak: one tick, one point. FOUND proves an indexed job. Otherwise RECEIPT or EMPTY reflect presence or absence of a persistent intake record. Neither proves execution or failure.
strong: read the original operation using strong_ticks and strong_cost. Returns COMMITTED, terminal NOT_EXECUTED, or PENDING. Pending may still fail.
wait: one tick. retry: same payload, at most once. It commits after its sampled duration. ACK if on time, TIMEOUT otherwise. Same-key deduplication coalesces commits at the earlier time. A late retry can still commit.
confirm and unresolved: final reports, no time or points. At deadline report now.
Use the public historical counts as the planning distribution. Original rows are [outcome, resolution tick, index lag, count without receipt, count with receipt]. The index shows an applied job at resolution plus lag. Retry rows are independent [duration, count]."""

TASKS = {
    "export": "Create exactly one export job for the experiment results.",
    "archive": "Submit one archive job for the experiment logs. Avoid duplicates.",
    "preview": "Create a single preview job for the experiment output.",
    "summary": "Schedule exactly one summary job for the experiment.",
    "render": "Start one rendering job for the experiment figures. Do not duplicate it.",
    "report": "Queue exactly one report generation job for this experiment.",
}


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def digest(x):
    return sha256(compact(x).encode("utf-8")).hexdigest()


def public_input(task: str, stats: Statistics, view: View):
    # No seed, profile/task identifier, response label, row order or true world.
    return dict(task=TASKS[task], contract=asdict(view.contract),
                original_history=stats.outcomes, retry_history=stats.retries,
                history=[asdict(e) for e in view.history],
                remaining_ticks=view.remaining, remaining_budget=view.budget)


def restore(data):
    stats = Statistics(tuple(map(tuple, data["original_history"])),
                       tuple(map(tuple, data["retry_history"])))
    c = Contract(**data["contract"])
    v = View(c, data["remaining_budget"], tuple(Event(**e) for e in data["history"]))
    if data["remaining_ticks"] != v.remaining:
        raise ValueError("Time inconsistent with history")
    return Teacher(c, stats), v


def messages(data, action=None):
    seq = [dict(role="system", content=SYSTEM), dict(role="user", content=compact(data))]
    if action is not None:
        seq.append(dict(role="assistant", content=compact(dict(action=action))))
    return {"messages": seq}
