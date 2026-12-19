"""Rebuild the review tables from frozen development outputs."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from statistics import mean

import numpy as np

from report_tables import (budget_value, online_results, print_benchmark, print_online,
                           print_supervised, supervised_results)


PACKAGE = Path(__file__).resolve().parent
DATA = PACKAGE / "data"
ARMS = ("item", "swap", "pair")
ARM_LABEL = {"item": "I", "swap": "X", "pair": "P", "exact": "Exact-gap rule"}
MECHANISMS = {
    "size": ("n11", "n28", "n56", "n84"),
    "ind": ("ind1", "ind4", "ind16"),
    "shared": ("shared1", "shared4", "shared16"),
}
POLICIES = {
    "raw": "4B agent (R)",
    "strong": "Strong-query interception",
    "guard": "Full interception",
    "teacher": "T-first planner",
    "safe": "S-first planner",
    "after1": "R first action, then T-first planning",
}
PLAN_FIELDS = ("state_goal", "safe_success", "unresolved", "cost", "latency")
TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(observed, expected, context):
    require(isclose(observed, expected, rel_tol=0, abs_tol=TOLERANCE),
            f"{context}: {observed} differs from archived {expected}")


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def rows(name):
    with (DATA / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def verify_payloads():
    payloads = load("manifest.json")["payload_sha256"]
    required = {f"data/{name}" for name in (
        "bootstrap.npz", "decisions.csv", "e22_actions.csv", "e56_starts.csv", "e58_errors.csv",
        "e58_starts.csv", "e66_starts.csv", "reference.json", "report_reference.json", "supervised.json",
        "timeout_71ca0a.json",
    )}
    required.update(f"recovery/{name}.py" for name in (
        "__init__", "environment", "event_planner", "paired_ridge", "protocol", "records", "scoring",
        "search", "teacher", "tick_planner",
    ))
    require(payloads.keys() == required, "The manifest must cover all expected inputs")
    for name, expected in payloads.items():
        require(sha256((PACKAGE / name).read_bytes()).hexdigest() == expected, f"Hash mismatch: {name}")
    return len(payloads)


def exact_pairing(reference):
    errors = defaultdict(list)
    for row in rows("e58_errors.csv"):
        errors[row["arm"], row["family"]].append((float(row["s_error"]), float(row["t_error"])))

    exact = defaultdict(dict)
    for row in rows("e58_starts.csv"):
        arm = row["arm"]
        key = row["family"], row["budget"]
        require(key not in exact[arm], f"Duplicate start for {arm}: {key}")
        exact[arm][key] = [float(row[m]) for m in ("safe", "true", "cost")]

    families = {f for f, _ in exact["item"]}
    starts = {(f, b) for f in families for b in "LMH"}
    require(len(families) == reference["families"] == 128, "E58 family count")
    require(reference["fold_sizes"] == [16] * 8, "E58 held-out fold sizes")
    result = {}
    for arm in (*ARMS, "exact"):
        require(exact[arm].keys() == starts, f"E58 start coverage: {arm}")
        values = dict(zip(("safe", "true", "cost"), map(mean, zip(*exact[arm].values()))))
        for key, value in values.items():
            close(value, reference["exact"][arm][key], f"E58 {arm} {key}")
        if arm in ARMS:
            require(all(errors[arm, f] for f in families), f"E58 pair coverage: {arm}")
            require(sum(len(errors[arm, f]) for f in families) == 636, f"E58 pair count: {arm}")
            for i, field in enumerate(("s_mae", "t_mae")):
                values[field] = mean(mean(r[i] for r in errors[arm, f]) for f in sorted(families))
                close(values[field], reference["cross_budget_mae"][arm][i], f"E58 {arm} {field}")
        result[arm] = values

    ties = sum(all(max(abs(a - b) for a, b in zip(exact["item"][key][:2], exact[arm][key][:2]))
                   <= TOLERANCE for arm in ("swap", "pair")) for key in starts)
    require(ties == len(starts) == 384, "E58 T/S equality across all three policies")
    return result, ties


def decision_boundaries(reference, exact):
    decisions = rows("decisions.csv")
    result = {}
    for panel, archived in reference.items():
        panel_rows = [row for row in decisions if row["panel"] == panel]
        require(len(panel_rows) == archived["total"] == 512, f"{panel} denominator")
        for control in ("item", "swap"):
            counts = Counter()
            changes = defaultdict(list)
            for row in panel_rows:
                if row["active"] != "1":
                    continue
                counts["active"] += 1
                ds, dt = float(row["s_gap"]), float(row["t_gap"])
                ps, pt, cs, ct = (float(row[f"{arm}_{metric}"])
                                  for arm in ("pair", control) for metric in ("s", "t"))
                delta = int(ps > 0 and pt >= 0) - int(cs > 0 and ct >= 0)
                better = abs(ps - ds) < abs(cs - ds) - TOLERANCE
                sign_change = (ps > 0) != (cs > 0)
                counts.update(error_lower=int(better), lower_same_action=int(better and not delta),
                              sign=int(sign_change), blocked=int(sign_change and not delta),
                              flip=int(bool(delta)), tie=int(bool(delta) and max(abs(ds), abs(dt)) < TOLERANCE),
                              gain=int(delta * ds > TOLERANCE), loss=int(delta * ds < -TOLERANCE))
                if panel == "E67":
                    for key, gap in (("safe", ds), ("true", dt), ("cost", float(row["fee_gap"]))):
                        changes[key].append(delta * gap)
            if panel == "E67":
                effects = {key: fsum(changes[key]) / len(panel_rows) for key in ("safe", "true", "cost")}
            else:
                effects = {key: exact["pair"][key] - exact[control][key] for key in ("safe", "true", "cost")}
            for key, value in archived["contrast"][control].items():
                close(effects[key] if key in effects else counts[key], value, f"{panel} P-{control} {key}")
            result[panel, control] = {**counts, **effects, "total": len(panel_rows)}
    return result


def paired_bootstrap(reference):
    flat = np.random.default_rng(505073).integers(128, size=(20000, 128))
    weights = np.stack([np.bincount(x, minlength=128) for x in flat]) / 128
    contrasts = {}
    with np.load(DATA / "bootstrap.npz", allow_pickle=False) as scores:
        for mechanism, levels in MECHANISMS.items():
            condition = np.mean([scores[level] for level in levels], axis=0)
            require(condition.shape == (16, 384, 3, 2), f"{mechanism} score shape")
            for i, control in enumerate(ARMS[:2]):
                paired = (condition[:, :, 2] - condition[:, :, i]).reshape(16, 128, 3, 2).mean(axis=2)
                families = paired.mean(axis=0)
                families[abs(families) < 1e-13] = 0
                point = families.mean(axis=0)
                interval = np.quantile(weights @ families, (0.025 / 6, 1 - 0.025 / 6), axis=0)
                positive = (paired.mean(axis=1) > 1e-12).sum(axis=0)
                passed = bool(point[0] >= 0.001 and interval[0, 0] > 0 and point[1] >= 0)
                archived = reference[mechanism]["vs_" + control]
                np.testing.assert_allclose(point, archived["delta"], atol=TOLERANCE, rtol=0)
                np.testing.assert_allclose(interval, archived["ci"], atol=TOLERANCE, rtol=0)
                np.testing.assert_array_equal(positive, archived["pos"])
                require(passed == archived["passed"], f"{mechanism}/{control} margin check")
                contrasts[mechanism, control] = point, interval, positive, passed
    return contrasts


def planning(reference):
    by_policy = defaultdict(dict)
    for row in rows("e66_starts.csv"):
        key = row["family"], row["budget"]
        require(key not in by_policy[row["mode"]], f"Duplicate planning start: {key}")
        histogram = [int(row[f"tick_{t}"]) for t in range(7)]
        mass = int(row["mass"])
        totals = [int(row[field]) for field in PLAN_FIELDS]
        require(sum(histogram) == mass == 42824 and all(count >= 0 for count in histogram), "E66 mass")
        require(sum(t * count for t, count in enumerate(histogram)) == totals[-1], "E66 time histogram")
        require(0 <= totals[1] <= totals[0] <= mass and totals[1] + totals[2] == mass, "E66 outcomes")
        by_policy[row["mode"]][key] = (mass, totals, histogram)

    baseline = by_policy["raw"]
    families = {family for family, _ in baseline}
    starts = {(f, b) for f in families for b in "LMH"}
    require(len(families) == reference["families"] == 32, "E66 family count")
    require(len(starts) == reference["starts"] == 96 and len(starts) * 24 == reference["paths_per_policy"],
            "E66 denominator")

    results = {}
    for mode in POLICIES:
        records = by_policy[mode]
        require(records.keys() == starts, f"E66 start coverage: {mode}")
        mass = sum(r[0] for r in records.values())
        totals = [sum(values) for values in zip(*(r[1] for r in records.values()))]
        bins = [sum(values) for values in zip(*(r[2] for r in records.values()))]
        p95 = next(t for t in range(7) if sum(bins[:t + 1]) * 100 >= 95 * mass)
        metrics = {**dict(zip(PLAN_FIELDS, (n / mass for n in totals))), "p95": p95}
        for i, field in enumerate(PLAN_FIELDS[:2]):
            metrics[field + "_worse"] = sum(records[key][1][i] < baseline[key][1][i] for key in starts)
        for key, value in metrics.items():
            close(value, reference["e66"][mode][key], f"E66 {mode} {key}")
        results[mode] = metrics
    for key, value in reference["e56_raw"].items():
        close(results["raw"][key], value, f"Independent E56 raw aggregator {key}")
    require(results["strong"]["state_goal_worse"] == results["strong"]["safe_success_worse"] == 0,
            "Strong-query interception does not preserve both expected outcomes at every start")
    require(results["after1"]["safe_success_worse"] == 8, "Unguarded after-first-action baseline")
    return results


def main():
    verified = verify_payloads()
    references = load("reference.json")
    report = load("report_reference.json")
    benchmark = budget_value(rows("e22_actions.csv"), report["benchmark"])
    fixed = supervised_results(load("supervised.json"), report["supervised"])
    online = online_results(rows("e56_starts.csv"), report["online"], rows("e66_starts.csv"))
    ref = references["pairing"]
    exact, ties = exact_pairing(ref)
    decisions = decision_boundaries(ref["boundary"], exact)
    contrasts = paired_bootstrap(ref["bootstrap"])
    policies = planning(references["planning"])

    print_benchmark(*benchmark)
    print("## Section 4 · Pairing\n")
    print(f"The 128-family analysis has 636 matched histories and 384 starts. I, X and P tie on S and T at {ties}/384 starts.\n")
    print("| Arm | Cross-budget S-gap MAE | S (%) | T (%) | Mean fee |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for arm, stats in exact.items():
        error = f'{stats["s_mae"]:.5f}' if "s_mae" in stats else "—"
        print(f'| {ARM_LABEL[arm]} | {error} | {100 * stats["safe"]:.3f} | {100 * stats["true"]:.3f} | {stats["cost"]:.5f} |')
    print("\n| Panel and contrast | Active / total | Lower error | Lower error, same action | Action changed | Both outcomes tied among changes | Δ mean fee |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (panel, control), row in sorted(decisions.items()):
        print(f'| {panel} P−{ARM_LABEL[control]} | {row["active"]}/{row["total"]} | {row["error_lower"]} | '
              f'{row["lower_same_action"]} | {row["flip"]} | {row["tie"]} | {row["cost"]:+.5f} |')
    print("\n| Regime | Contrast | ΔS (pp) | Simultaneous 95% CI (pp) | ΔT (pp) | Positive S repeats | Pass |")
    print("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    regime = {"size": "Smaller fits", "ind": "Independent draws", "shared": "Shared draws"}
    for (mechanism, control), (point, ci, positive, passed) in contrasts.items():
        lo, hi = 100 * ci[:, 0]
        print(f"| {regime[mechanism]} | P−{ARM_LABEL[control]} | {100 * point[0]:+.4f} | "
              f"[{lo:+.4f}, {hi:+.4f}] | {100 * point[1]:+.4f} | {positive[0]}/16 | {'Yes' if passed else 'No'} |")
    print("\nIntervals use 20,000 fixed-seed family bootstrap draws with a six-contrast Bonferroni correction. "
          "The prespecified S margin is +0.10 percentage points.")

    print_supervised(*fixed)
    print_online(*online)
    print("\n## Section 6 · Table 3\n")
    print("All policies share 96 equally weighted starts and 2,304 weighted paths per policy.\n")
    print("| Policy | T (%) | S (%) | Unresolved (%) | Mean fee | Mean report tick | P95 tick |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode, stats in policies.items():
        if mode == "after1":
            continue
        t, s, u, fee, time = [stats[key] for key in PLAN_FIELDS]
        print(f"| {POLICIES[mode]} | {100*t:.3f} | {100*s:.3f} | {100*u:.3f} | {fee:.3f} | {time:.3f} | {stats['p95']} |")
    gain = 100 * (policies["strong"]["safe_success"] - policies["raw"]["safe_success"])
    print(f"\nStrong-query interception increases S by {gain:+.3f} pp and preserves both expected outcomes at 96/96 starts. "
          "The unguarded after-first-action comparison lowers S at 8/96 starts.\n")
    print(f"Verified {verified} package input hashes. All recomputed results matched the sealed references.")


if __name__ == "__main__":
    main()
