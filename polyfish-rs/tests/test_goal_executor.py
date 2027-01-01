import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np

from goal_executor_report import grade_row, paired, same_start, turns


def record(met, action):
    return {
        "seat": 2,
        "traces": [
            {"turn": 4, "plan": [action, [10, 121, 121, 192]], "used": 1},
            {"turn": 4, "plan": [[10, 121, 121, 192]], "used": 1},
        ],
        "turn_details": [
            {
                "seat": 2,
                "turn": 4,
                "orders": [[3, 7, 7], [2, 9, 10]],
                "initially_met": [True, False],
                "completed": [True, met],
            }
        ],
    }


class GradingTest(unittest.TestCase):
    def test_orders_held_and_required(self):
        game = record(False, [2, 9, 8, 192])
        ((t, moves),) = turns(game)
        self.assertEqual(len(moves), 2)
        self.assertEqual(grade_row(t).tolist(), [0, 1, 0, 1, 0, 1])
        t["initially_met"] = [True, True]
        self.assertEqual(grade_row(t).tolist(), [0, 0, 0, 0, 0, 1])

    def test_crossed_turn_fails(self):
        game = record(False, [10, 121, 121, 192])
        with self.assertRaises(AssertionError):
            list(turns(game))

    def test_paired(self):
        rows = np.array([[1, 2, 1, 2], [4, 6, 2, 2]])
        self.assertEqual(paired(rows, rows)["ci"], [[0.0, 0.0], [0.0, 0.0]])
        full = record(True, [2, 9, 10, 192])
        masked = record(False, [2, 9, 8, 192])
        result = same_start({"games": [full]}, {"games": [masked]})
        self.assertEqual(result, {"eligible": 1, "conditioned": 1, "blind": 0, "sequences_changed": 1})
