import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_explore_replay import kept
from long_explore_report import can_order, reason, stage


class ExploreTests(unittest.TestCase):
    def test_partial_vs_joint(self):
        self.assertTrue(can_order([[1, 2, 3], [1], [1, 2], []]))
        self.assertFalse(can_order([[7], [7]]))
        self.assertFalse(can_order([[7, 9], [9, 8], [7, 8]]))
        self.assertTrue(can_order([[7, 9], [9, 8]]))

    def test_tier_precedes_cap_and_ranking(self):
        target = [2, 5, 6, 192]
        line = {"stage": "finalist", "path": [target]}
        row = {
            "lines": [{"path": [[1, 9, 12, 192]]}, {"path": [target]}],
            "tie": 1,
            "chosen": 0,
            "ranked": True,
            "used": 1,
            "kept": [0],
            "useful": True,
        }
        self.assertEqual(stage(line, row), "lower_tier")
        row["tie"] = 2
        self.assertEqual(stage(line, row), "cap")
        row["kept"].append(1)
        self.assertEqual(stage(line, row), "final_selection")
        row["chosen"] = 1
        with self.assertRaises(ValueError):
            stage(line, row)
        self.assertEqual(
            stage({"stage": "lost_after_endpoint"}, row), "lost_after_endpoint"
        )

    def test_late_step_committed_prefix(self):
        seq = [[1, 4, 10, 192], [2, 5, 6, 192]]
        row = {"lines": [{"path": seq}], "chosen": 0, "used": 1}
        self.assertEqual(
            stage({"stage": "finalist", "path": seq}, row), "selected_later"
        )
        row["useful"] = False
        self.assertEqual(kept(row, 20), ([0], False))

    def test_tier_explanation(self):
        def why(winner, other, overlap=0):
            return reason(
                {
                    "held": 0,
                    "chosen": 0,
                    "lines": [{"done": winner, "key": 100, "overlap": 0}],
                },
                {"done": other, "key": 90, "overlap": overlap},
            )

        self.assertEqual(why(3, 4), "order_count")
        self.assertEqual(why(1, 2), "order_priority")
        self.assertEqual(why(2, 1, 1), "overlap_penalty")
        with self.assertRaises(ValueError):
            why(2, 1)
