import math
import unittest
from collections import Counter
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_fork_cache import labels
from long_fork_data import reserve


def example():
    row = {
        "tie": 3,
        "training": {"state": [0] * 12},
        "downstream": {"branches": [], "before": [0] * 12},
        "lines": [],
    }
    for i in range(3):
        path = [[2, 2, i + 3, 192], [10, 121, 121, 192]]
        row["lines"].append(
            {
                "key": 123,
                "path": path,
                "n": 1,
                "real": {"key": 123, "used": 2, "prefix": 0.1 * i},
            }
        )
        row["downstream"]["branches"].append(
            {
                "line": i,
                "legal": True,
                "used": 2,
                "own": path.copy(),
                "reply": [path[-1]],
                "terminal": False,
                "key": 45,
                "value": 0.2 * i,
                "fallback": False,
            }
        )
    return row


class ForkLabels(unittest.TestCase):
    def test_strict_at_turn_boundaries(self):
        for key in ["own", "reply"]:
            row = example()
            row["downstream"]["branches"][1][key].pop()
            with self.assertRaises(ValueError):
                labels(row, Counter())

    def test_keep_only_highest_realized_goal_with_alternatives(self):
        row = example()
        row["downstream"]["branches"][2]["key"] = 42
        stats = Counter()
        own, reply = labels(row, stats)
        self.assertEqual(own, [0.0, 0.1, 0.2])
        self.assertEqual(reply[:2], [0.0, 0.2])
        self.assertEqual((stats["reply_lines"], stats["decisive"]), (2, 1))
        row["downstream"]["branches"][1]["terminal"] = True
        self.assertTrue(all(map(math.isnan, labels(row, Counter())[1])))

    def test_failed_real_replay_invalidates_both_targets(self):
        row = example()
        row["lines"][0]["real"]["used"] = 1
        self.assertTrue(all(math.isnan(v[0]) for v in labels(row, Counter())))

    def test_reserved_ranges(self):
        with (
            patch("long_fork_data.SPLITS", {}),
            patch("long_fork_data.manifest", return_value=[{"seed": 98811000}]),
            self.assertRaises(ValueError),
        ):
            reserve()
