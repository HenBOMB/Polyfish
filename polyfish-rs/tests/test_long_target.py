import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch

from long_fork_value import Panel
from long_target_assess import compare
from long_target_cache import issue, outcome, select
from long_target_fit import Target, comparable, dataset


class ReplayTest(unittest.TestCase):
    def test_reserved_caches_are_unavailable_to_fits(self):
        for shard in ("train19", "train20", "valid", "test", "smoke"):
            with self.assertRaisesRegex(ValueError, "reserved shard"):
                dataset([shard], torch.ones(1), fitting=True)

    def setUp(self):
        self.open = [2, 2, 4, 192]
        self.stop = [10, 121, 121, 192]
        self.plan = [self.open, self.stop]
        self.second = [self.open, [2, 6, 9, 192], self.stop]

    def test_dispute_keeps_different_continuations_and_collapses_only_exact_copies(
        self,
    ):
        uid = (1, 2, 3, 4)
        padded = [
            p + [[0, 0, 0, 0]] * (10 - len(p))
            for p in (self.plan, self.second, self.plan)
        ]
        data = {
            "ids": torch.tensor([uid]),
            "lengths": torch.tensor([3]),
            "paths": torch.tensor(padded),
            "reply": torch.tensor([0.1, torch.nan, torch.nan]),
        }
        trace = {"plan": self.plan}
        _, picks, aliases, stats = issue({uid: (trace, [])}, data, [[1, 1, 2]], False)
        self.assertEqual(picks.tolist(), [[0, 1, 0]])
        self.assertEqual(aliases.tolist(), [0, 1, 0])
        self.assertEqual(trace["targets"], [(0, self.plan), (1, self.second)])
        self.assertEqual(stats["same_opening_only"], 1)
        self.assertEqual(stats["old_coverage"], 0)

    def test_verify_whole_handoffs_and_goals(self):
        x = {
            "own": self.plan,
            "reply": [self.stop],
            "legal": True,
            "used": 2,
            "terminal": False,
            "fallback": False,
            "key": 17,
        }
        self.assertEqual(outcome(x, self.plan, 17), "exact")
        self.assertEqual(outcome(x, self.plan, 16), "goal")
        for field in ("fallback", "terminal"):
            self.assertEqual(outcome(dict(x, **{field: True}), self.plan, 17), field)
        self.assertEqual(outcome({"legal": False}, self.plan, 17), "illegal")
        with self.assertRaises(ValueError):
            outcome(dict(x, reply=[self.stop, self.stop]), self.plan, 17)


class ForecastTest(unittest.TestCase):
    def setUp(self):
        self.p = Panel(
            {
                "lengths": torch.tensor([3, 2]),
                "seeds": torch.tensor([1, 1]),
                "x": torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]]),
                "n": torch.tensor([1, 1, 1, 1, 0]),
                "base": torch.zeros(5),
                "score": torch.zeros(5),
                "first": torch.ones(5, 4, dtype=torch.long),
                "y": torch.zeros(5),
                "reply": torch.tensor([0.1, 0.2, torch.nan, 0.4, 0.7]),
                "key": torch.ones(5),
            },
            torch.ones(1),
        )
        self.p.selected = torch.tensor([[0, 1, 1], [3, 4, 3]])
        self.p.done = torch.tensor([1, 1, -1, 0, 1])
        self.p.turns = torch.tensor([[1, 2, 1], [1, 2, 1]])
        self.p.old_reply = torch.tensor([0.1, torch.nan, torch.nan, 0.4, 0.7])
        self.p.prefix = self.p.first[:, None, :].clone()

    def test_position_change_is_unmasked_and_only_jointly_measured_changed_plans_count(
        self,
    ):
        forecast = select(self.p, torch.nn.Identity())
        self.assertEqual(forecast.tolist(), [2, 0])
        self.assertEqual(comparable(self.p, self.p.selected).tolist(), [True, False])
        summary = compare(self.p, *self.p.selected[:, :2].T)
        self.assertEqual(
            (summary["turns"], summary["changed"], summary["both"]), (1, 2, 1)
        )
        self.assertEqual((summary["old_only"], summary["new_only"]), (1, 1))
        self.assertAlmostEqual(summary["on_comparable"]["mean"], 0.1)
        obj = Target(self.p, torch.nn.Identity(), 0.3)
        self.assertEqual(obj.rows.tolist(), [0])
        self.assertEqual(obj.valid[0].tolist(), [True, True, False])
        raw = torch.zeros((1, 3), requires_grad=True)
        obj.loss(raw, obj.rows).sum().backward()
        self.assertLess(float(raw.grad[0, 1]), 0)
        self.assertLess(float(raw.grad[0, 2]), 0)


if __name__ == "__main__":
    unittest.main()
