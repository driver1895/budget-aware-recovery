"""State-first, safety-constrained finite-horizon teacher for the timing study.

The only distributional input is an aggregate public history table. A node
contains a subset of this table compatible with *observations*, not a trial ID.
"""
from dataclasses import dataclass
from typing import NamedTuple

from .environment import (CONFIRM, REPORTS, RETRY, STRONG, UNRESOLVED, WAIT, WEAK,
                          Contract, Event, View, World, step)
from .search import Prior
from .scoring import score


@dataclass(frozen=True)
class Statistics:
    # (effect, time resolved, index lag, no receipt count, receipt count)
    outcomes: tuple[tuple[str, int, int, int, int], ...]
    # (duration, count). Retry latency independent of original conditional on table.
    retries: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if not self.outcomes or not self.retries:
            raise ValueError("Empty service statistics")
        for kind, t, lag, n, r in self.outcomes:
            if kind not in ("applied", "no_effect") or (kind == "no_effect" and lag):
                raise ValueError("Invalid historical outcome")
            if any(type(i) is not int or i < 0 for i in (t, lag, n, r)) or n + r == 0:
                raise ValueError("Invalid counts or times")
        if any(type(i) is not int or i <= 0 for row in self.retries for i in row):
            raise ValueError("Invalid retry history")

    def prior(self) -> Prior:
        return tuple(
            (World(t if kind == "applied" else None, lag, t if kind == "no_effect" else 0,
                   receipt, duration), count * frequency)
            for kind, t, lag, n, r in self.outcomes
            for receipt, count in ((False, n), (True, r)) if count
            for duration, frequency in self.retries
        )


class Value(NamedTuple):
    # Unnormalized integer masses. Ties broken in the order of the fields.
    state: int
    certified: int
    neg_fee: int
    neg_time: int


@dataclass(frozen=True)
class Choice:
    scores: dict[str, Value]
    mass: int

    @property
    def action(self):
        return max(self.scores, key=self.scores.get)

    @property
    def best(self):
        return self.scores[self.action]

    def near(self, epsilon):
        # Only the primary objective defines a state-sensitive decision.
        # Exact ties in state must not become hard budget labels.
        return tuple(sorted(a for a, q in self.scores.items()
                            if self.best.state - q.state <= epsilon * self.mass + 1e-10))

    def gap(self):
        states = sorted((v.state for v in self.scores.values()), reverse=True)
        return (states[0] - states[1]) / self.mass if len(states) > 1 else 0.0

    def values(self):
        return {a: {"state": q.state / self.mass, "certified": q.certified / self.mass,
                    "fee": -q.neg_fee / self.mass, "time": -q.neg_time / self.mass}
                for a, q in self.scores.items()}


class Teacher:
    def __init__(self, contract: Contract, stats: Statistics):
        if min(d for d, _ in stats.retries) != contract.retry_ticks:
            raise ValueError("Contract must advertise minimum retry duration")
        self.contract, self.stats = contract, stats
        self.prior = stats.prior()
        self.indices = tuple(range(len(self.prior)))
        self._nodes = {}
        self._views = {}
        self._read = {}
        for a in (STRONG, WEAK):
            for t in range(contract.ticks(a), contract.deadline + 1):
                # Observations before the single replay are functions of read time.
                prefix = View(contract, contract.cost(a), (Event(t-contract.ticks(a), WAIT, "WAITED"),))
                self._read[a, t] = tuple(step(prefix, a, w).history[-1].observation
                                         for w, _ in self.prior)

    def compatible(self, view: View):
        """Reconstruct the public posterior, including off-policy replay prefixes."""
        if view.contract != self.contract or view.history[:1] != View(self.contract, 0).history:
            raise ValueError("Invalid task history")
        if not view.actions():
            raise ValueError("Already reported")
        if view.retried:
            budget = view.budget + sum(self.contract.cost(e.action) for e in view.history)
            origin = View(self.contract, budget)
            matches = []
            for i, (world, _) in enumerate(self.prior):
                cursor = origin
                for event in view.history[1:]:
                    cursor = step(cursor, event.action, world)
                    if cursor.history[-1] != event:
                        break
                else:
                    if cursor == view:
                        matches.append(i)
            if not matches:
                raise ValueError("Impossible retry history")
            return tuple(matches)
        ids = self.indices
        now = 0
        for event in view.history[1:]:
            a = event.action
            if a not in (STRONG, WEAK, WAIT) or event.at != now + self.contract.ticks(a):
                raise ValueError("Expected a valid pre-retry history")
            now = event.at
            if now > self.contract.deadline or (a == WAIT and event.observation != "WAITED"):
                raise ValueError("Invalid event")
            if a != WAIT:
                obs = self._read[a, now]
                ids = tuple(i for i in ids if obs[i] == event.observation)
                if not ids:
                    raise ValueError("History has zero probability under public statistics")
        return ids

    def decide(self, view: View):
        if view not in self._views:
            ids = self.compatible(view)
            if view.retried:
                # Safe ACKs are final proof. A timeout consumes all remaining time.
                # A previous unsafe replay makes safe_success irrevocably zero.
                action = CONFIRM if view.supported else UNRESOLVED
                state = safe = mass = 0
                for i in ids:
                    world, weight = self.prior[i]
                    result = score(step(view, action, world), world)
                    mass += weight
                    state += weight * result["state_goal"]
                    safe += weight * result["safe_success"]
                self._views[view] = Choice({action: Value(state, safe, 0, 0)}, mass)
            else:
                proof = "done" if view.supported else "failed" if view.saw("NOT_EXECUTED") else ""
                self._views[view] = self._solve(view.now, view.budget, ids, proof)
        return self._views[view]

    def __call__(self, view):
        if view.history[-1].action in REPORTS or view.contract != self.contract:
            raise ValueError("No decision on this view")
        return self.decide(view).action

    def _solve(self, t, b, ids, proof):
        key = t, b, ids, proof
        if key in self._nodes:
            return self._nodes[key]
        c = self.contract
        mass = sum(self.prior[i][1] for i in ids)
        committed = sum(self.prior[i][1] for i in ids if self.prior[i][0].commit is not None
                        and self.prior[i][0].commit <= c.deadline)
        scores = {UNRESOLVED: Value(committed, 0, 0, 0)}
        if proof == "done":
            # Once certified, other calls cannot improve the state or evidence.
            scores = {CONFIRM: Value(mass, mass, 0, 0)}
        else:
            if (c.idempotent or proof == "failed") and t + c.retry_ticks <= c.deadline:
                state = certified = elapsed = 0
                for i in ids:
                    w, m = self.prior[i]
                    on_time = t + w.retry_duration <= c.deadline
                    certified += m * on_time
                    state += m * (on_time or (w.commit is not None and w.commit <= c.deadline))
                    elapsed += m * min(w.retry_duration, c.deadline - t)
                scores[RETRY] = Value(state, certified, 0, -elapsed)
            if not proof:
                for a in (WAIT, STRONG, WEAK):
                    duration, price = c.ticks(a), c.cost(a)
                    if t + duration > c.deadline or b < price:
                        continue
                    if a == WAIT:
                        branches = {"WAITED": ids}
                    else:
                        branches = {}
                        obs = self._read[a, t + duration]
                        for i in ids:
                            branches.setdefault(obs[i], []).append(i)
                    state = cert = 0
                    fee, time = -mass * price, -mass * duration
                    for obs, group in branches.items():
                        new_proof = ("done" if obs in ("FOUND", "COMMITTED") else
                                     "failed" if obs == "NOT_EXECUTED" else "")
                        q = self._solve(t + duration, b - price, tuple(group), new_proof).best
                        state += q.state
                        cert += q.certified
                        fee += q.neg_fee
                        time += q.neg_time
                    scores[a] = Value(state, cert, fee, time)
        choice = Choice(scores, mass)
        self._nodes[key] = choice
        return choice
