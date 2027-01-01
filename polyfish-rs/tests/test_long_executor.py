import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch

from long_match import classify
from long_spatial import frontier


class LongPaths(unittest.TestCase):
    def test_share_only_in_root_and_stop_before_reward(self):
        a, b, c = [2, 2, 3, 192], [1, 3, 4, 192], [9, 121, 5, 183]
        rows = [
            {
                "tie": 3,
                "lines": [
                    {"path": [a, b], "n": 2},
                    {"path": [a, c], "n": 1},
                    {"path": [c], "n": 0},
                    {"path": [c], "n": 1},
                ],
            },
            {"tie": 1, "lines": [{"path": [a, b], "n": 2}]},
        ]
        layers, ends, roots = frontier(rows)
        self.assertEqual(len(layers), 2)
        torch.testing.assert_close(layers[0][0], torch.tensor([0, 1]))
        torch.testing.assert_close(layers[1][0], torch.tensor([0, 1]))
        torch.testing.assert_close(ends, torch.tensor([4, 2, 0, 5]))
        torch.testing.assert_close(roots, torch.tensor([0, 0, 0, 1]))
        rows[0]["lines"][1]["n"] = 2
        with self.assertRaises(ValueError):
            frontier(rows)

    def test_first_better_equivalent_beats_missing_exact_action(self):
        line = {"path": [[10, 121, 121, 192]], "real": {"key": 1, "used": 1, "value": 0.4}}
        row = {"engine": {"key": 1, "score": 0.5, "missing": 0}, "lines": [line], "tie": 1}
        self.assertEqual(classify(row), "missing_code")
        row["engine"]["missing"] = None
        self.assertEqual(classify(row), "absent_after_search")
        alternative = {"path": [[2, 7, 9, 192]], "real": {"key": 1, "used": 1, "value": 0.6}}
        row["lines"].append(alternative)
        self.assertEqual(classify(row), "different_goal_rank")
        row["tie"] = 2
        self.assertEqual(classify(row), "available_in_tie")
        row["lines"].reverse()
        self.assertEqual(classify(row), "matches_or_beats")
        alternative["real"]["used"] = 0
        self.assertEqual(classify(row), "absent_after_search")
