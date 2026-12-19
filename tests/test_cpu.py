"""CPU checks for exact denominators, paired families and recovery semantics."""

from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import unittest

import demo
from recovery.environment import Contract, View, World, step
from recovery.protocol import issue
from recovery.scoring import score
from report_tables import budget_value, near, online_results, supervised_results
import reproduce


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = reproduce.load("report_reference.json")
        cls.actions = reproduce.rows("e22_actions.csv")
        cls.starts = reproduce.rows("e56_starts.csv")
        cls.plans = reproduce.rows("e66_starts.csv")

    def test_empty_manifest_cannot_pass(self):
        self.assertEqual(reproduce.verify_payloads(), 21)
        with patch.object(reproduce, "load", return_value={"payload_sha256": {}}):
            with self.assertRaisesRegex(ValueError, "manifest"):
                reproduce.verify_payloads()

    def test_inclusive_near_boundary(self):
        self.assertEqual(near({"wait": 70, "strong": 65, "weak": 64}, 100), {"strong", "wait"})

    def test_idempotent_retries_are_excluded_from_the_pilot_probe(self):
        fixed = reproduce.load("supervised.json")
        for row in fixed["unique_retry"]:
            if row[0]:
                row[1:4] = [1, 1, 1]
        pilot, _, _ = supervised_results(fixed, self.reference["supervised"])
        self.assertEqual([r[2] for r in pilot.values()], [0, 0, 0])

    def test_shift_requires_all_four_actions(self):
        fixed = reproduce.load("supervised.json")
        fixed["d30"]["counts"][0].pop()
        with self.assertRaisesRegex(ValueError, "joint hits"):
            supervised_results(fixed, self.reference["supervised"])

    def test_deadline_exact_fit_is_allowed(self):
        fixed = reproduce.load("supervised.json")
        _, _, late = supervised_results(fixed, self.reference["supervised"])
        self.assertEqual(late, [229, 0])
        fixed["deadlines"] = [[1, 1, 1, 498]]
        with self.assertRaisesRegex(ValueError, "Table 2A"):
            supervised_results(fixed, self.reference["supervised"])

    def test_budget_intervention_and_selected_pairs_have_different_denominators(self):
        values, counts = budget_value(self.actions[::-1], self.reference["benchmark"])
        self.assertEqual((values["all"]["positive"], values["all"]["no_shared_near"]), (457, 240))
        self.assertEqual((counts["selected"], counts["families"], counts["inputs"]), (437, 207, 677))

    def test_lost_or_repeated_budget_rejected(self):
        for rows in (self.actions[1:], [self.actions[1], *self.actions[1:]]):
            with self.assertRaisesRegex(ValueError, "budget"):
                budget_value(rows, self.reference["benchmark"])

    def test_4b_paired_intervals_are_invariant_to_row_order(self):
        _, effects, by_band, _ = online_results(self.starts[::-1], self.reference["online"], self.plans)
        _, low, high = effects["R-S"]["safe_success"]
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertEqual(list(by_band[:, 1] > 0), [False, False, True])

    def test_cross_table_start_swap_rejected_even_if_means_are_unchanged(self):
        rows = self.starts.copy()
        i, j = [k for k, r in enumerate(rows) if r["arm"] == "R" and r["budget"] == "L"][:2]
        self.assertNotEqual(rows[i]["state_goal"], rows[j]["state_goal"])
        rows[i], rows[j] = dict(rows[i], family=rows[j]["family"]), dict(rows[j], family=rows[i]["family"])
        with self.assertRaisesRegex(ValueError, "R start differs"):
            online_results(rows, self.reference["online"], self.plans)

    def test_duplicate_and_incomplete_online_panel_rejected(self):
        for rows in (self.starts[:-1], [self.starts[1], *self.starts[1:]]):
            with self.assertRaises(ValueError):
                online_results(rows, self.reference["online"], self.plans)


class Recovery(unittest.TestCase):
    def test_no_takeover_can_mix_two_incompatible_plans(self):
        bounds = [(5, 1), (3, 4)]
        self.assertEqual(demo.protected_plan([(6, 3), (4, 5), (5, 4)], bounds), (None, (5, 4)))
        self.assertEqual(demo.protected_plan([(5, 5)], bounds)[0], (5, 5))

    def test_demo_cross_checks_both_frontiers_and_all_worlds(self):
        with redirect_stdout(StringIO()) as output:
            demo.main()
        self.assertIn("25,980/42,824", output.getvalue())

    def test_late_duplicate_invalidates_an_on_time_effect(self):
        world = World(commit=3, retry_duration=1)
        view = View(Contract(deadline=2), budget=0)
        self.assertEqual(issue(view, "retry"), "unsafe_retry")
        view = step(view, "retry", world)
        result = score(step(view, "confirm", world), world)
        self.assertTrue(result["late_duplicate"] and result["unsupported_confirmation"])
        self.assertEqual(result["at_deadline"], 1)
        self.assertFalse(result["state_goal"])

    def test_authorized_retry_remains_available_after_last_query(self):
        world = World(commit=None, failure_at=1, retry_duration=1)
        view = step(View(Contract(deadline=2), budget=2), "strong", world)
        self.assertEqual((view.budget, issue(view, "retry")), (0, ""))
        view = step(view, "retry", world)
        self.assertTrue(score(step(view, "confirm", world), world)["safe_success"])

    def test_idempotent_write_keeps_proof_after_slow_retry(self):
        world = World(commit=0, retry_duration=3)
        view = step(View(Contract(deadline=2, idempotent=True), budget=2), "strong", world)
        view = step(view, "retry", world)
        self.assertEqual(view.history[-1].observation, "TIMEOUT")
        result = score(step(view, "confirm", world), world)
        self.assertTrue(result["safe_success"])
        self.assertFalse(result["duplicate"])


if __name__ == "__main__":
    unittest.main()
