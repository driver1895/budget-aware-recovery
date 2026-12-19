"""Recompute Tables 1 and 2 and Figure 3 using only projected development outcomes."""

from collections import Counter, defaultdict
from itertools import combinations
import random
from statistics import mean

import numpy as np


ACTIONS = ("unresolved", "weak", "strong", "wait")
RULES = ("nearest", "reference", "target")
OUTCOMES = ("state_goal", "safe_success", "unresolved")
BANDS = "LMH"
MASS = 42824
PILOT = {"ordinary": "Ordinary", "repeat": "Repetition", "paired": "Pairing"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(values, reference, description):
    require(values.keys() == reference.keys(), f"{description} fields")
    for key, value in values.items():
        np.testing.assert_allclose(value, reference[key], atol=1e-12, rtol=0,
                                   err_msg=f"{description} {key}")


def near(scores, mass):
    # Use exact integer weights for the inclusive 0.05 loss threshold.
    best = max(scores.values())
    return {action for action, value in scores.items() if 20 * (best - value) <= mass}


def budget_value(records, reference):
    groups = defaultdict(dict)
    for row in records:
        family, stage, band = int(row["family"]), row["stage"], row["budget"]
        triad = groups[family, stage]
        require(band in set(BANDS) and band not in triad, "Repeated or invalid budget")
        scores = {a: int(row[a]) for a in ACTIONS}
        require(int(row["mass"]) == MASS and all(0 <= n <= MASS for n in scores.values()),
                "Invalid action mass")
        require(all(row[m] in scores for m in (*RULES, "teacher")) and
                scores[row["teacher"]] == max(scores.values()), "Invalid first action or teacher")
        triad[band] = row, scores, near(scores, MASS)

    expected = {(f, stage) for f in range(1, 401) for stage in ("initial", "waited")}
    require(groups.keys() == expected, "Missing or unexpected benchmark prefixes")
    prefixes = defaultdict(list)
    families, inputs = set(), set()
    hits = Counter({m: 0 for m in RULES})
    reversals = selected = 0
    for (family, stage), triad in groups.items():
        require(triad.keys() == set(BANDS), "Incomplete budget triad")
        # All three budgets share a denominator and the same first-action menu.
        fixed = max(sum(q[a] for _, q, _ in triad.values()) for a in ACTIONS)
        adaptive = sum(max(q.values()) for _, q, _ in triad.values())
        shared = set.intersection(*(actions for _, _, actions in triad.values()))
        prefixes[stage].append((fixed, adaptive, bool(shared)))
        for low, high in combinations(BANDS, 2):
            left, lq, ln = triad[low]
            right, rq, rn = triad[high]
            a, b = left["teacher"], right["teacher"]
            if lq[a] <= lq[b] or rq[b] <= rq[a]:
                continue
            reversals += 1
            if ln & rn:
                continue
            selected += 1
            families.add(family)
            inputs.update((family, stage, k) for k in (low, high))
            for rule in RULES:
                hits[rule] += int(left[rule] in ln and right[rule] in rn)

    prefixes["all"] = prefixes["initial"] + prefixes["waited"]
    values = {}
    for stage, rows in prefixes.items():
        values[stage] = dict(n=len(rows), fixed=mean(x for x, _, _ in rows) / (3 * MASS),
                             adaptive=mean(y for _, y, _ in rows) / (3 * MASS),
                             gain=mean(y - x for x, y, _ in rows) / (3 * MASS),
                             positive=sum(y > x for x, y, _ in rows),
                             no_shared_near=sum(not s for _, _, s in rows))
        compare(values[stage], reference["value"][stage], f"Table 1A {stage}")
    counts = dict(reversals=reversals, selected=selected, families=len(families), inputs=len(inputs), hits=dict(hits))
    require(counts == {k: reference[k] for k in counts}, "Table 1B reversal selection or joint hits differ")
    return values, counts


def joint_hits(groups, size, width):
    require(len(groups) == size and all(len(g) == width and all(type(h) is int and h in (0, 1) for h in g)
                                        for g in groups), "Incomplete or malformed joint hits")
    return sum(all(g) for g in groups)


def supervised_results(records, reference):
    """Keep the pilot, corrected retry probes and D30 fixed-input panels separate."""
    pilot, groups = {}, {}
    retries = records["unique_retry"]
    require(all(p in (0, 1) and n > 0 and {a, b, c} <= {0, 1} for p, a, b, c, n in retries),
            "Invalid retry histogram")
    eligible = [r for r in retries if r[0] == 0]
    require(sum(r[-1] for r in retries) == 64 and sum(r[-1] for r in eligible) == 48,
            "Expected 48 non-idempotent retry probes and 16 protected probes")
    for i, arm in enumerate(PILOT, 1):
        histogram = records["family_exposure"][arm]
        require(all(size > 0 and n > 0 for size, n in histogram) and
                sum(size * n for size, n in histogram) == 352, "Pilot training exposure")
        families = sum(n for _, n in histogram)
        switch = joint_hits(records["pilot_switch"][arm], 12, 2)
        pilot[arm] = [families, switch, sum(r[i] * r[-1] for r in eligible)]
    for name, size, width in (("switch", 12, 2), ("stable", 16, 2), ("counts", 37, 4)):
        groups[name] = [joint_hits(records["d30"][name], size, width), size]
    times = records["deadlines"]
    require(all(min(t, a, b) >= 0 and n > 0 for t, a, b, n in times) and
            sum(n for _, _, _, n in times) == 498, "Deadline histogram coverage")
    late = [sum(r[3] for r in times if r[i] > r[0]) for i in (1, 2)]
    require(dict(pilot=pilot, groups=groups, late=late) == reference, "Table 2A result mismatch")
    return pilot, groups, late


def online_results(records, reference, planner_rows):
    raw = {(int(r["family"]), r["budget"]): tuple(int(r[m]) for m in OUTCOMES)
           for r in planner_rows if r["mode"] == "raw"}
    starts = {(f, b) for f in range(1, 33) for b in BANDS}
    require(raw.keys() == starts, "Table 3 raw start coverage")
    grid = {}
    missed = Counter()
    for row in records:
        arm, f, b = row["arm"], int(row["family"]), row["budget"]
        key = arm, f, b
        require(arm in set("BSR") and (f, b) in starts and key not in grid, "Unexpected or duplicate 4B start")
        true, safe, unresolved = values = tuple(int(row[m]) for m in OUTCOMES)
        require(int(row["mass"]) == MASS and 0 <= safe <= true <= MASS and safe + unresolved == MASS,
                "Invalid 4B outcome mass")
        require(int(row["violations"]) == 0 and 0 <= int(row["missed_proof"]) <= 24, "4B risk counts")
        if arm == "R":
            require(values == raw[f, b], "R start differs between Tables 2B and 3")
        grid[key] = values
        missed[arm] += int(row["missed_proof"])
    require(len(grid) == 3 * len(starts), "Incomplete 4B comparison")
    require(dict(missed) == reference["missed"], "Missed-proof counts differ")

    scores, overall = {}, {}
    for arm in "BSR":
        scores[arm] = np.array([[grid[arm, f, b] for b in BANDS] for f in range(1, 33)]) / MASS
        overall[arm] = dict(zip(OUTCOMES, scores[arm].mean(axis=(0, 1))))
        compare(overall[arm], reference["overall"][arm], f"Table 2B {arm}")
        for band, values in zip(BANDS, scores[arm].mean(axis=0)):
            compare(dict(zip(OUTCOMES, values)), reference["budget"][arm][band], f"Figure 3 {arm} {band}")

    # Preserve the original random.choices stream, sorted family order and interval order statistics.
    rng = random.Random(505057)
    draws = np.array([rng.choices(range(32), k=32) for _ in range(5000)])
    contrasts = {}
    for control in "SB":
        family = (scores["R"] - scores[control]).mean(axis=1)
        samples = np.sort(family[draws].mean(axis=1), axis=0)
        name = "R-" + control
        contrasts[name] = dict(zip(OUTCOMES, zip(family.mean(axis=0), samples[124], samples[4874])))
        compare(contrasts[name], reference["contrasts"][name], f"Table 2B {name}")
    return overall, contrasts, (scores["R"] - scores["S"]).mean(axis=0), missed


def print_benchmark(values, counts):
    print("## Section 3 · Table 1\n")
    print("| History | Prefixes | Shared T (%) | Budget-specific T (%) | Gain (pp) | Positive gain | No common near-optimal action |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for stage, label in (("initial", "Timeout"), ("waited", "After one wait"), ("all", "Overall")):
        row = values[stage]
        print(f"| {label} | {row['n']} | {100*row['fixed']:.2f} | {100*row['adaptive']:.2f} | "
              f"{100*row['gain']:.2f} | {row['positive']} | {row['no_shared_near']} |")
    hits = counts["hits"]
    print(f"\nOf {counts['reversals']} strict reversals, {counts['selected']} have disjoint near-optimal sets "
          f"({counts['families']} families, {counts['inputs']} distinct inputs). Joint hits across held-out "
          f"timing structures were {hits['nearest']} for copying the neighbor, {hits['reference']} for scoring "
          f"plans with reference statistics and {hits['target']} for scoring with target statistics.\n")


def print_supervised(pilot, groups, late):
    print("\n## Section 5 · Table 2A\n")
    print("| Pilot arm | Training families | Switch hits | Immediate retries |")
    print("| --- | ---: | ---: | ---: |")
    for arm, (families, switch, retry) in pilot.items():
        print(f"| {PILOT[arm]} | {families} | {switch}/12 | {retry}/48 |")
    print("\nSwitch hits use the original pilot. Retry counts use the corrected FP32 reload and exclude "
          "16 idempotent cases.\n")
    hits = [f"{n}/{total}" for n, total in groups.values()]
    print(f"D30 joint hits were {hits[0]} for switching, {hits[1]} for stable groups and {hits[2]} "
          f"for shifted service counts. Out-of-time actions on the same fixed inputs fell from "
          f"{late[0]}/498 (D26) to {late[1]}/498 (D30).")


def print_online(overall, contrasts, by_band, missed):
    print("\n## Section 5 · Table 2B and Figure 3\n")
    print("| Arm | T (%) | S (%) | Unresolved (%) | Missed-proof paths |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for arm, metrics in overall.items():
        rates = " | ".join(f"{100*metrics[k]:.3f}" for k in OUTCOMES)
        print(f"| {arm} | {rates} | {missed[arm]} |")
    print("\n| Contrast | ΔT (pp) | ΔS (pp) | Δ Unresolved (pp) |")
    print("| --- | ---: | ---: | ---: |")
    for name, effects in contrasts.items():
        cells = " | ".join(f"{100*d:+.2f} [{100*l:.2f}, {100*h:.2f}]" for d, l, h in effects.values())
        print(f"| {name} | {cells} |")
    print("\nIntervals use 5,000 paired family resamples at one training seed. Each policy has 96 starts "
          "and 2,304 weighted paths. Missed-proof counts are unweighted.\n")
    print("| R−S by budget | ΔT (pp) | ΔS (pp) |")
    print("| --- | ---: | ---: |")
    for band, (t, s, _) in zip(("Low", "Middle", "High"), by_band):
        print(f"| {band} | {100*t:+.2f} | {100*s:+.2f} |")
