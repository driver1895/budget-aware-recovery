"""Offline protocol checks with invented public rows and batch summaries."""

import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gpu_training.inputs import (
    INITIAL_EVENT, check_budget_group, check_evidence, check_families, pair_kind, read_json, write_json,
)
from gpu_training.probe import probe_gate, probe_receipt, verify_probe
from recovery.environment import Contract, Event, View
from recovery.records import digest


class PanelChecks(unittest.TestCase):
    def setUp(self):
        self.contract = Contract(deadline=5)
        self.views = {}
        self.rows = {}
        self.group = dict(budget=[], pairs=[])
        for stage in ("initial", "waited"):
            history = (INITIAL_EVENT,) if stage == "initial" else (INITIAL_EVENT, Event(1, "wait", "WAITED"))
            for budget, near in zip((2, 3, 4), (["wait"], ["weak"], ["weak", "wait"])):
                key = stage + str(budget)
                self.views[key] = View(self.contract, budget, history)
                self.rows[key] = dict(near=near)
                self.group["budget"].append(key)
            for (left, right), kind in zip(itertools.combinations(self.group["budget"][-3:], 2),
                                           ("switch", "overlap", "overlap")):
                self.group["pairs"].append([left, right, kind, stage])

    def test_exact_six_pairs_and_multi_action_classification(self):
        check_budget_group(self.group, self.rows, self.views)
        self.assertEqual(pair_kind({"wait"}, {"wait"}), "stable")
        self.assertEqual(pair_kind({"wait", "weak"}, {"strong"}), "disjoint_multi")
        self.assertEqual(pair_kind({"wait", "weak"}, {"wait", "weak"}), "overlap")

    def test_swapped_budgets_and_wrong_wait_prefix(self):
        keys = self.group["budget"]
        keys[0], keys[1] = keys[1], keys[0]
        with self.assertRaisesRegex(ValueError, "initial budget"):
            check_budget_group(self.group, self.rows, self.views)
        keys[0], keys[1] = keys[1], keys[0]
        self.views[keys[3]] = self.views[keys[0]]
        with self.assertRaisesRegex(ValueError, "waited budget"):
            check_budget_group(self.group, self.rows, self.views)

    def test_repeated_pair_wrong_stage_and_wrong_kind(self):
        original = self.group["pairs"][0]
        for replacement in (self.group["pairs"][1], [*original[:3], "waited"],
                            [*original[:2], "stable", "initial"], [original[0], "waited3", *original[2:]]):
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, "pairs differ"):
                self.group["pairs"][0] = replacement
                check_budget_group(self.group, self.rows, self.views)

    def test_evidence_requires_both_ack_histories_and_the_right_band(self):
        for index in range(4):
            outcome = "PENDING" if index < 2 else "NOT_EXECUTED"
            history = (INITIAL_EVENT, Event(1, "strong", outcome))
            if index % 2:
                history += (Event(2, "retry", "ACK"),)
            self.views[index] = View(self.contract, 0, history)
        check_evidence(self.views, range(4), 0)
        for keys, band in ((range(4), 1), ([0, 3, 2, 1], 0)):
            with self.assertRaisesRegex(ValueError, "evidence contrast"):
                check_evidence(self.views, keys, band)

    def test_relabeling_or_reordering_cannot_hide_reused_statistics(self):
        public = dict(task="demo", contract={}, original_history=[["applied", 0, 1, 3, 2],
                                                                 ["no_effect", 1, 0, 2, 1]],
                      retry_history=[[1, 2], [2, 1]], remaining_budget=2)
        first = dict(x=public, fid="a", key=digest(public))
        second = dict(public, remaining_budget=4)
        check_families({"L": first, "H": dict(x=second, fid="a", key=digest(second))})
        for other, fid, message in ((public, "a", "Repeated"), (second, "b", "reused"),
                                    (dict(second, task="other"), "a", "context changed"),
                                    (dict(second, retry_history=[[2, 1], [1, 2]]), "b", "reused")):
            with self.subTest(case=message), self.assertRaisesRegex(ValueError, message):
                check_families({"1": first, "2": dict(x=other, fid=fid, key=digest(other))})


class ProbeChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.identity = {"source": "fixture"}
        self.data = {"probe": [], "inputs": {}}
        self.arm = self.path / "probe"
        self.arm.mkdir()
        write_json(self.path / "inputs.json", self.identity)
        write_json(self.arm / "start.json", dict(arm="probe", start="a", tiny=False))
        logs = []
        for index in range(8):
            roots = [str(8 * index + j) for j in range(8)]
            self.data["probe"].append(dict(roots=roots))
            self.data["inputs"].update({key: dict(fid=str(int(key) // 2)) for key in roots})
            log = dict(batch=index, roots=roots, rewards=[1, 0] + [0] * 14, active=1,
                       wins=[str(4 * index)], quit_wins=0, pg_norm=1.0, peak=0.0, net=0.0)
            logs.append(log)
            write_json(self.arm / f"step-{index:02d}.json", log)
        write_json(self.arm / "done.json", dict(arm="probe", steps=8, start="a", end="a", gate=probe_gate(logs)))
        self.receipt = probe_receipt(self.path, self.identity, self.data)
        write_json(self.path / "probe_receipt.json", self.receipt)

    def test_intact_receipt_and_input_drift(self):
        self.assertEqual(verify_probe(self.path, self.identity, self.data), self.receipt)
        with self.assertRaisesRegex(ValueError, "differ in inputs"):
            verify_probe(self.path, {"source": "other"}, self.data)

    def test_stale_or_inconsistent_batch(self):
        path = self.arm / "step-00.json"
        log = read_json(path)
        for change in (dict(pg_norm=2.0), dict(rewards=[0] * 16), dict(wins=["other"]),
                       dict(roots=log["roots"][::-1]), dict(quit_wins=1), dict(peak=0.021),
                       dict(net=0.051), dict(pg_norm=float("inf"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(log, **change)), encoding="utf-8")
                verify_probe(self.path, self.identity, self.data)

    def test_boolean_in_receipt_cannot_override_zero_signal(self):
        for index in range(8):
            path = self.arm / f"step-{index:02d}.json"
            path.write_text(json.dumps(dict(read_json(path), pg_norm=0.0)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "gate disagrees"):
            verify_probe(self.path, self.identity, self.data)


if __name__ == "__main__":
    unittest.main()
