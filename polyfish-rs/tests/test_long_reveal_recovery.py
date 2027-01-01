import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_reveal_pairs import classify
from long_reveal_recovery import evaluate


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.a = [2, 10, 11]
        self.b = [2, 21, 22]
        self.before = {
            "seat": 1,
            "turn": 6,
            "orders": [self.a, self.b],
            "completed": [True, False],
            "initially_met": [False, False],
        }
        self.fog = {
            "original_targets": [[12], [12]],
            "original_orders": None,
            "revealed": [12],
            "victory": False,
        }
        self.actions = [[2, 10, 11, 192], [1, 21, 23, 192], [10, 121, 121, 192]]
        self.old = (self.before, self.actions, [])
        self.rows = [
            {
                "order": self.b,
                "footprint": [12],
                "remaining": 0,
                "last": "lower_tier",
                "areas": self.fog["original_targets"],
            }
        ]

    def branch(self, grade, actions):
        return {
            "seed": 99,
            "seat": 1,
            "turn_details": [grade],
            "traces": [{"turn": 6, "plan": actions, "used": len(actions)}],
        }

    def test_removed_order_is_not_a_recovered_step(self):
        after = dict(
            self.before,
            orders=[self.a],
            completed=[True],
            initially_met=[False],
            fog=dict(self.fog, original_orders=self.before["orders"]),
        )
        branch = self.branch(after, self.actions)
        stats = evaluate("assign", branch, (99, 1, 6), self.old, self.rows)
        self.assertEqual(stats["removed"], 1)
        self.assertEqual(stats["recovered"], 0)
        self.assertEqual(stats["all_assigned"], 1)
        self.assertEqual(stats["all_original"], 0)
        self.assertEqual(stats["covered_orders"], 1)
        result = classify(
            dict(self.before, fog=self.fog), self.actions, after, self.actions
        )
        self.assertEqual(result["all_up_same_play"], 1)
        self.assertEqual(result["coverage_net"], 0)

    def test_swapping_units_is_not_a_free_recovery(self):
        after = dict(self.before, completed=[False, True], fog=self.fog)
        actions = [[2, 21, 22, 192], self.actions[-1]]
        stats = evaluate(
            "protect", self.branch(after, actions), (99, 1, 6), self.old, self.rows
        )
        self.assertEqual(stats["recovered"], 1)
        self.assertEqual(stats["recovered_and_preserved"], 0)
        self.assertEqual(stats["attacks_retained"], 0)

    def test_same_grade_check_includes_original_fog(self):
        grade = dict(self.before, fog=dict(self.fog, revealed=[]))
        with self.assertRaisesRegex(ValueError, "visibility mismatch"):
            evaluate(
                "control",
                self.branch(grade, self.actions),
                (99, 1, 6),
                self.old,
                self.rows,
            )
