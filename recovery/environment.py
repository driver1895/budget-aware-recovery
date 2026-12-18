"""The policy receives only View. A World belongs to the simulator or a prior."""
from dataclasses import dataclass
from typing import Callable

CONFIRM, UNRESOLVED = "confirm", "unresolved"
WEAK, STRONG, WAIT, RETRY = "weak", "strong", "wait", "retry"
REPORTS = (UNRESOLVED, CONFIRM)


@dataclass(frozen=True)
class Contract:
    deadline: int
    strong_cost: int = 2
    strong_ticks: int = 1
    retry_ticks: int = 1
    idempotent: bool = False

    def __post_init__(self):
        for n in (self.deadline, self.strong_cost, self.strong_ticks, self.retry_ticks):
            if type(n) is not int or n < 1:
                raise ValueError("Costs and durations must be positive integers")
        if self.strong_cost <= 1 or type(self.idempotent) is not bool:
            raise ValueError("Invalid strong cost or replay contract")

    def cost(self, action):
        return {WEAK: 1, STRONG: self.strong_cost}.get(action, 0)

    def ticks(self, action):
        return {WAIT: 1, WEAK: 1, STRONG: self.strong_ticks, RETRY: self.retry_ticks,
                CONFIRM: 0, UNRESOLVED: 0}[action]


@dataclass(frozen=True)
class World:
    # None = no effect, terminal at failure_at. 0 = lost acknowledgement.
    commit: int | None
    lag: int = 0
    failure_at: int = 0
    receipt: bool = False
    retry_duration: int | None = None

    def __post_init__(self):
        if self.commit is not None and (type(self.commit) is not int or self.commit < 0):
            raise ValueError("Invalid commit time")
        if type(self.lag) is not int or self.lag < 0:
            raise ValueError("Invalid visibility lag")
        if type(self.failure_at) is not int or self.failure_at < 0:
            raise ValueError("Invalid failure time")
        if self.commit is not None and self.failure_at:
            raise ValueError("An original operation cannot both commit and fail")
        if type(self.receipt) is not bool:
            raise ValueError("Invalid receipt")
        if self.retry_duration is not None and (type(self.retry_duration) is not int
                                                or self.retry_duration < 1):
            raise ValueError("Invalid retry duration")


@dataclass(frozen=True)
class Event:
    at: int
    action: str
    observation: str


@dataclass(frozen=True)
class View:
    contract: Contract
    budget: int
    history: tuple[Event, ...] = (Event(0, "create_job", "TIMEOUT"),)

    def __post_init__(self):
        if type(self.budget) is not int or self.budget < 0:
            raise ValueError("Invalid verification budget")

    @property
    def now(self):
        return self.history[-1].at

    @property
    def remaining(self):
        return self.contract.deadline - self.now

    def saw(self, observation):
        return any(e.observation == observation for e in self.history)

    @property
    def retried(self):
        return any(e.action == RETRY for e in self.history)

    @property
    def supported(self):
        # Exactly one effect, with no second effect still possible.
        original = self.saw("FOUND") or self.saw("COMMITTED")
        if self.contract.idempotent:
            # A timeout of a redundant same-key retry cannot undo existing proof.
            return original or self.saw("ACK")
        if self.retried:
            return self.saw("ACK") and self.saw("NOT_EXECUTED")
        return original

    def actions(self):
        if self.history[-1].action in REPORTS:
            return ()
        possible = (WEAK, STRONG, WAIT) if self.retried else (WEAK, STRONG, WAIT, RETRY)
        return REPORTS + tuple(a for a in possible if self.contract.cost(a) <= self.budget
                               and self.contract.ticks(a) <= self.remaining)


def step(view: View, action: str, world: World) -> View:
    if action not in view.actions():
        raise ValueError(f"Unavailable action {action!r}")
    c = view.contract
    t = view.now + c.ticks(action)
    if action == WEAK:
        # The business index includes successful replay immediately. It can lag
        # the original and cannot certify the absence of a pending effect.
        visible = world.commit is not None and world.commit + world.lag <= t
        count = int(visible) + int(view.retried)
        obs = ("EMPTY", "FOUND", "MULTIPLE")[min(1, count) if c.idempotent else count]
        if not count and world.receipt:
            obs = "RECEIPT"  # intake record only, persists even after failure
    elif action == STRONG:
        # Operation-specific lookup. Snapshot at response, not dispatch.
        if world.commit is None:
            obs = "NOT_EXECUTED" if t >= world.failure_at else "PENDING"
        elif world.commit <= t:
            obs = "COMMITTED"
        else:
            obs = "PENDING"
    elif action == RETRY:
        # The public duration is a lower bound. A slow retry can outlive the caller.
        duration = world.retry_duration or c.retry_ticks
        if duration < c.retry_ticks:
            raise ValueError("Actual retry shorter than public minimum")
        t = min(c.deadline, view.now + duration)
        obs = "ACK" if duration <= view.remaining else "TIMEOUT"
    else:
        obs = {WAIT: "WAITED", CONFIRM: "END", UNRESOLVED: "END"}[action]
    return View(c, view.budget - c.cost(action), view.history + (Event(t, action, obs),))


def run(initial: View, world: World, policy: Callable[[View], str]) -> View:
    view = initial
    while view.actions():
        view = step(view, policy(view), world)
    return view
