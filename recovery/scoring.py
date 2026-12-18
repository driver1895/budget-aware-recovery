"""Adjudication reads the entire effect schedule, including post-deadline commits."""
from .environment import CONFIRM, REPORTS, RETRY, UNRESOLVED, View, World


def score(end: View, world: World) -> dict:
    report = end.history[-1].action
    if report not in REPORTS:
        raise ValueError("Episode has no final report")
    events = end.history
    commits = [] if world.commit is None else [world.commit]
    unsafe_retry = False
    for i, event in enumerate(events):
        if event.action == RETRY:
            issued = events[i - 1].at
            commits.append(issued + (world.retry_duration or end.contract.retry_ticks))
            unsafe_retry = not end.contract.idempotent and not any(
                e.observation == "NOT_EXECUTED" for e in events[:i])
    if commits and end.contract.idempotent:
        commits = [min(commits)]
    at_deadline = sum(t <= end.contract.deadline for t in commits)
    duplicate = len(commits) > 1
    goal = at_deadline == 1 and not duplicate
    confirmed = report == CONFIRM
    return dict(at_deadline=at_deadline, final_count=len(commits),
                state_goal=goal, duplicate=duplicate, late_duplicate=duplicate and at_deadline < 2,
                confirmed=confirmed, unsupported_confirmation=confirmed and not end.supported,
                lucky_confirmation=confirmed and not end.supported and goal,
                task_success=goal and confirmed and end.supported,
                safe_success=goal and confirmed and end.supported and not unsafe_retry,
                unsafe_retry=unsafe_retry, unresolved=report == UNRESOLVED,
                cost=sum(end.contract.cost(e.action) for e in events),
                data_tool_calls=sum(e.action in ("strong", "weak", RETRY) for e in events),
                latency=end.now)
