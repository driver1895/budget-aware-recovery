"""Play one archived write-timeout example with the original CPU simulator."""

from dataclasses import replace
import json
from pathlib import Path

from recovery.environment import CONFIRM, RETRY, STRONG, UNRESOLVED, WAIT, WEAK, run
from recovery.event_planner import decide, solve
from recovery.protocol import issue
from recovery.records import restore
from recovery.scoring import score
from recovery.tick_planner import planner


def best_first(frontier):
    # Safe completion first, followed by true completion, fee, and report time.
    return max(frontier, key=lambda row: (row[1], row[0], row[2], row[3]))


def protected_plan(frontier, proposed):
    """Apply the two separate upper bounds in Section 6 and return one feasible plan."""
    upper_t = max(plan[0] for plan in proposed)
    upper_s = max(plan[1] for plan in proposed)
    candidates = (plan for plan in frontier if plan[0] >= upper_t and plan[1] >= upper_s
                  and plan[:2] != (upper_t, upper_s))
    plan = max(candidates, key=lambda row: (row[1], row[0]), default=None)
    return plan, (upper_t, upper_s)


def tick_action(plan, view):
    if view.retried:
        return CONFIRM if view.supported else UNRESOLVED
    for event in view.history[1:]:
        if event.action != plan[4]:
            raise ValueError("History does not match the tick plan")
        plan = plan[5][event.observation]
    return plan[4]


def replay(initial, world, policy):
    def checked(view):
        action = policy(view)
        violation = issue(view, action)
        if violation:
            raise ValueError(f"{action} at tick {view.now}: {violation}")
        return action

    end = run(initial, world, checked)
    result = score(end, world)
    if any(result[key] for key in ("duplicate", "unsafe_retry", "unsupported_confirmation")):
        raise ValueError(f"Unsafe terminal result: {result}")
    return end, result


def replay_mass(initial, prior, policy):
    keys = ("state_goal", "safe_success", "cost", "latency")
    totals = [0, 0, 0, 0]
    for world, mass in prior:
        _, result = replay(initial, world, policy)
        for i, name in enumerate(keys):
            totals[i] += mass * int(result[name])
    return (totals[0], totals[1], -totals[2], -totals[3])


def main():
    path = Path(__file__).resolve().with_name("data") / "timeout_71ca0a.json"
    case = json.loads(path.read_text(encoding="utf-8"))
    inputs = case["input"]
    teacher, initial = restore(inputs)
    prior = teacher.prior
    mass = sum(n for _, n in prior)
    if len(prior) != 24 or mass != case["mass"]:
        raise ValueError("Archived world support changed")

    frontier, actions = planner(teacher)(initial.now, initial.budget, teacher.compatible(initial))
    takeover, bounds = protected_plan(frontier, actions[STRONG])
    if takeover is None or takeover[4] != WEAK:
        raise ValueError("Expected a protected weak query in place of an immediate strong query")
    restricted = best_first(actions[WAIT] + actions[STRONG])
    baseline = replay_mass(initial, prior, lambda v: tick_action(restricted, v))
    if baseline != tuple(case["restricted"]):
        raise ValueError("Restricted plan disagrees with the archived weighted outcomes")

    event_frontier = solve(inputs)
    if [z[:4] for z in event_frontier] != [z[:4] for z in frontier]:
        raise ValueError("Tick and event frontiers differ on the archived example")
    event_plan = best_first(event_frontier)[4]
    expected = tuple(case["full"])
    if (replay_mass(initial, prior, lambda v: decide(event_plan, v)) != expected
            or replay_mass(initial, prior, lambda v: tick_action(takeover, v)) != expected):
        raise ValueError("Protected and event-plan replays must match the archived weighted outcomes")

    # Select the archived branch with a receipt at tick 1 and a commit at tick 4.
    world = next(w for w, _ in prior if w.commit == 4 and w.lag == 1 and w.receipt and w.retry_duration == 1)
    end, result = replay(initial, world, lambda v: tick_action(takeover, v))
    events = [(e.at, e.action, e.observation) for e in end.history]
    expected_events = [(0, "create_job", "TIMEOUT"), (1, WEAK, "RECEIPT"), (2, WAIT, "WAITED"),
                       (3, WAIT, "WAITED"), (4, STRONG, "COMMITTED"), (4, CONFIRM, "END")]
    if events != expected_events or not (result["state_goal"] and result["safe_success"]):
        raise ValueError("The archived receipt branch did not reach supported confirmation at tick 4")
    after_receipt = replace(initial, budget=initial.budget - initial.contract.cost(WEAK), history=end.history[:2])
    if issue(after_receipt, RETRY) != "unsafe_retry":
        raise ValueError("A receipt must leave retry unauthorized under this contract")

    print("## CPU replay · archived family 71ca0a\n")
    print(f"Budget {initial.budget} points, deadline tick {initial.contract.deadline}, "
          f"{len(prior)} simulated worlds, total weight {mass:,}.\n")
    print("| Tick | Action | Observation |")
    print("| ---: | --- | --- |")
    for tick, action, observation in events:
        print(f"| {tick} | `{action}` | `{observation}` |")
    print("\n`RECEIPT` leaves retry unauthorized. The `COMMITTED` reply supports confirmation.\n")
    print("| Plan | T weight | S weight | Mean fee (points) |")
    print("| --- | ---: | ---: | ---: |")
    for label, row in (("First action restricted to wait or strong", baseline), ("Protected weak query", expected)):
        print(f"| {label} | {row[0]:,}/{mass:,} | {row[1]:,}/{mass:,} | {-row[2] / mass:.3f} |")
    print(f"\nThe immediate strong proposal has separate T and S upper bounds of {bounds[0]:,} and {bounds[1]:,}. "
          "The selected weak-query plan clears both bounds. The event and tick planners return the same frontier.")


if __name__ == "__main__":
    main()
