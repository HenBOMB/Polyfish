import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_regret import EPS, Panel, breakdown, group, rank


def line(path, value, goal=0, used=None):
    codes = [[1, i, 0, 0] for i in path]
    return {
        "path": codes,
        "key": 0,
        "real": {"used": len(codes) if used is None else used, "key": goal, "value": value},
    }


def decision(*lines):
    return {
        "id": [1, 2, 3, 0],
        "lines": list(lines),
        "tie": len(lines),
        "rerank_eligible": True,
        "engine": {"path": [[1, 5, 0, 0]], "key": 0, "score": 2.0, "loss": {"depth": 2, "stage": "beam"}},
    }


class RegretTest(unittest.TestCase):
    def test_credit_best_complete_suffix_only(self):
        lines = [line([1, 2], 0), line([1, 3], 3), line([2], 2), line([4, 2], 5, used=1)]
        choices = group(lines, 1)
        self.assertEqual(len(choices), 2)
        self.assertEqual(rank(choices, ((1, 1, 0, 0),)), ("1", 0))
        self.assertEqual(rank(choices, ((1, 4, 0, 0),)), ("unrated", None))
        stats = Panel()
        stats.add(decision(*lines), {"plan": lines[0]["path"], "used": 1})
        summary = stats.report()
        self.assertEqual(summary["reasons"], {"continuation": 1})
        self.assertEqual(summary["counts"]["competitive_same_committed_prefix"], 1)
        self.assertEqual(summary["ranks"]["plan"]["ranks"][2], 1)
        self.assertEqual(summary["ranks"]["action"]["ranks"][0], 1)

    def test_ties_and_priority(self):
        values = {1: (1, 0), 2: (1, EPS / 2), 3: (1, -2), 4: (0, 100)}
        self.assertEqual(rank(values, 1), ("1", 0))
        self.assertEqual(rank(values, 2), ("1", 0))
        self.assertEqual(rank(values, 3), ("3", 2 + EPS / 2))
        self.assertEqual(rank(values, 4), ("4", None))
        values.pop(3)
        values.pop(4)
        self.assertEqual(rank(values, 2), ("equal", None))
        values.pop(1)
        self.assertEqual(rank(values, 2), ("only", None))

    def test_filter_and_unavailable(self):
        row = decision(line([1], 0), line([2], 2))
        self.assertEqual(breakdown(row, 0), "first_action")
        self.assertEqual(breakdown(row, 1), "matched")
        row["rerank_eligible"] = False
        self.assertEqual(breakdown(row, 0), "no_rerank")
        row["tie"] = 1
        self.assertEqual(breakdown(row, 0), "goal_filter")
        row["engine"]["key"] = 1
        self.assertEqual(breakdown(row, 0), "missing")

    def test_shortfall_splits_at_best_available_score(self):
        row = decision(line([1], 0), line([2], 1.5))
        stats = Panel()
        stats.add(row, {"plan": row["lines"][0]["path"], "used": 1})
        summary = stats.report()
        self.assertEqual(summary["missing"], {"first_absent": 1})
        self.assertEqual(summary["score_shortfall"]["coverage"], 0.5)
        self.assertEqual(summary["score_shortfall"]["selection"], 1.5)
        self.assertEqual(summary["turns_with_miss"], 1)
        self.assertEqual(summary["divergence_after_first"], {"beam": 1})
        self.assertEqual(summary["ranks"]["action_unique_best"]["ranks"][1], 1)
