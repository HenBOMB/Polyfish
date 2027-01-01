import random
import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_edge_budget import EdgeBudget, restrict, select
from long_spatial import frontier


def line(path, n=None):
    return {
        "path": [(2, src, 2, 0) for src in path],
        "n": len(path) if n is None else n,
    }


def group(*paths):
    return {"packed": None, "lines": list(paths), "tie": len(paths)}


class MockRank:
    def __init__(self):
        self.rows = []

    def choose(self, rows):
        self.rows.extend(rows)
        return [r["tie"] - 1 for r in rows]

    def report(self):
        levels = frontier(self.rows)[0]
        return {
            "roots": len(self.rows),
            "steps": {i: len(a) for i, (a, _) in enumerate(levels)},
        }


class ForecastBudgetTests(unittest.TestCase):
    def setUp(self):
        self.config = {"binary": True, "rerank": True, "burst": 3}

    def test_share_prefixes_and_keep_whole_lines(self):
        rows = [
            line(range(8)),
            line([*range(7), 12]),
            line(range(4)),
            line([7]),
            line([8]),
        ]
        self.assertEqual(list(select(rows, 11)), [0, 1, 2, 3, 4])
        self.assertEqual(list(select(rows, 10)), [0, 2, 3, 4])

    def test_charges_supported_prefix_only_and_keeps_mixed_actions(self):
        a = line(range(10))
        zero = {"n": 0, "path": [(10, 0, 0, 0)]}
        lines = [a, line([2], 1), line(range(7, 17), 1), zero]
        self.assertEqual(list(select(lines, 11)), [0, 1, 3])
        self.assertEqual(list(select(lines, 10)), [0, 3])

    def test_restore_indices_and_skip_when_committed_actions_are_identical(self):
        budget = EdgeBudget(MockRank(), 10, self.config)
        a = group(line(range(9)), line([0, 1, 2, 10]), line([30, 31]))
        b = group(line(range(7)), line([0, 9, 10, 11, 12]), line([4, 5, 6]))
        self.assertEqual(restrict(a, 10, 3), (None, [0]))
        self.assertEqual(budget.choose([a, b, a]), [0, 2, 0])
        self.assertEqual(
            budget.report()["budget"],
            {"cap": 10, "eligible": 3, "limited": 3, "bypassed": 2, "offered": 9},
        )

    def test_reject_incomplete_gating_and_invalid_limits(self):
        for limit in (9, -1, 0, True, 12.5):
            with self.assertRaises(ValueError):
                EdgeBudget(MockRank(), limit, self.config)
        with self.assertRaises(ValueError):
            EdgeBudget(MockRank(), 24, dict(self.config, adaptive="consensus"))
        with self.assertRaises(ValueError):
            EdgeBudget(MockRank(), 20, self.config).choose([], with_scores=True)

    def test_matches_real_frontier_counts(self):
        rng = random.Random(7581)
        for _ in range(120):
            cap = rng.randint(10, 50)
            lines = [
                line(rng.choices(range(4), k=rng.randint(1, 10)))
                for _ in range(rng.randint(2, 24))
            ]
            ids = list(select(lines, cap))
            self.assertEqual(ids, sorted(set(ids)))
            self.assertEqual(ids[0], 0)
            rows = [group(*(lines[i] for i in ids))]
            self.assertLessEqual(sum(len(x) for x, _ in frontier(rows)[0]), cap)
