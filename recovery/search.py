"""Exact finite-horizon reference for small public priors, with integer backups."""
from dataclasses import dataclass
from typing import NamedTuple

from .environment import CONFIRM, REPORTS, View, World, step
from .scoring import score

Prior = tuple[tuple[World, int], ...]


class Value(NamedTuple):
    hits: int
    neg_violations: int
    neg_cost: int
    neg_latency: int


@dataclass(frozen=True)
class Decision:
    action: str
    q: dict[str, float]
    mass: int

    def near(self, epsilon):
        return tuple(sorted(a for a, q in self.q.items()
                            if max(self.q.values()) - q <= epsilon + 1e-12))

    def gap(self):
        first, second = sorted(self.q.values(), reverse=True)[:2]
        return first - second


def _terminal(end, support):
    total = hits = violations = fees = 0
    for w, weight in support:
        s = score(end, w)
        total += weight
        hits += weight * s["safe_success"]
        violations += weight * (s["unsafe_retry"] + s["unsupported_confirmation"])
        fees += weight * s["cost"]
    return Value(hits, -violations, -fees, -end.now * total)


def _branches(view, action, support):
    # Group BEFORE maximizing. Maximizing separately per world is clairvoyant.
    groups = {}
    for w, weight in support:
        nxt = step(view, action, w)
        groups.setdefault(nxt, []).append((w, weight))
    return groups


class Search:
    """Construct once per public prefix. No sampled world is accepted by the policy."""

    def __init__(self, initial: View, prior: Prior):
        if not prior or any(type(m) is not int or m <= 0 for _, m in prior):
            raise ValueError("Expected a finite prior with positive integer masses")
        if not initial.actions():
            raise ValueError("Already reported")
        # Condition on public history, even if invoked on a non-root prefix.
        origin = View(initial.contract, initial.budget + sum(
            initial.contract.cost(e.action) for e in initial.history))
        support = list(prior)
        for event in initial.history[1:]:
            groups = _branches(origin, event.action, support)
            matches = [v for v in groups if v.history[-1] == event]
            if not matches:
                raise ValueError("Impossible public history")
            origin = matches[0]
            support = groups[origin]
        if origin != initial:
            raise ValueError("Invalid public prefix")
        self.decisions = {}
        self._solve(initial, support, root=True)
        self.root = self.decisions[initial]

    def __call__(self, view):
        return self.decisions[view].action

    def _solve(self, v, support, root=False):
        mass = sum(m for _, m in support)
        if not root and v.supported:
            # Certification is conclusive. Future calls can only add cost or risk.
            terminal = _terminal(step(v, CONFIRM, support[0][0]), support)
            self.decisions[v] = Decision(CONFIRM, {CONFIRM: terminal.hits / mass}, mass)
            return terminal
        values = {}
        for a in v.actions():
            if a in REPORTS:
                values[a] = _terminal(step(v, a, support[0][0]), support)
            else:
                branches = _branches(v, a, support)
                children = [self._solve(nxt, group) for nxt, group in branches.items()]
                values[a] = Value(*map(sum, zip(*children)))
        # Safety, fee and latency only break exact ties. Labels use hits alone.
        best = max(values, key=values.get)
        self.decisions[v] = Decision(best, {a: x.hits / mass for a, x in values.items()}, mass)
        return values[best]
