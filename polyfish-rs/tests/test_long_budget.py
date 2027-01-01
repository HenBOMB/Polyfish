import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from long_budget import proposals, score, terms
from long_budget_data import edges
from long_budget_goals import protected, slots
from long_budget_turns import grade


class BudgetTests(unittest.TestCase):
    def test_only_distinct_ready_orders_make_a_multi_order_state(self):
        examples = [
            [0] * 42 + [flag, value]
            for flag, value in [(0, 0), (1, 1), (1, 1), (1, 0.5)]
        ]
        self.assertEqual(list(slots(examples)), [0, 1, 1, 2])
        data = {
            "start": torch.tensor([0, 1, 3]),
            "length": torch.tensor([1, 2, 3]),
            "ready": torch.tensor([0, 1, 1, 1, 2, 0]),
            "kind": torch.tensor([2, 2, 1, 1, 1, 10]),
            "hidden": torch.eye(6),
        }
        parent = torch.zeros(6)
        candidate = torch.tensor([0.0, 0.0, 0.0, 1.0, -1.0, 0.0], requires_grad=True)
        g = protected(data, torch.arange(3), candidate, parent)
        self.assertEqual(g["active"].tolist(), [False, True, True])
        self.assertEqual(g["multi"].tolist(), [False, False, True])
        self.assertEqual(g["step"].tolist(), [False, True, False])
        self.assertGreater(g["cost"][2], 0)
        g["cost"].sum().backward()
        self.assertTrue(torch.isfinite(candidate.grad).all())

    def test_completed_turn_excludes_initially_met_and_uses_late_action(self):
        data = {
            "orders": [[2, 1, 2], [5, 2, 3], [3, 5, 6]],
            "initially_met": [False, False, True],
            "completed": [False, False, False],
        }
        counts = grade(data, [[1, 2, 3, 192], [2, 1, 2, 192], [10, 121, 121, 192]])
        self.assertEqual(counts["actions"], 3)
        self.assertEqual(counts["mixed_explore"], 1)
        self.assertEqual(counts["incomplete"], 1)
        self.assertEqual(counts["explore_without_direct_step"], 0)
        self.assertEqual(counts["defend_orders"], 0)

    def test_prefix_reuse_tier_and_three_move_commitment(self):
        path = [[2, 1, 2, 192], [1, 2, 3, 192], [2, 4, 5, 192], [3, 5, 6, 192]]
        tier = [
            {"n": 4, "path": path},
            {"n": 4, "path": path[:3] + [[2, 6, 7, 192]]},
            {"n": 2, "path": path[:1] + [[2, 1, 4, 192], [10, 121, 121, 192]]},
            {"n": 1, "path": [[1, 7, 8, 192]]},
        ]
        self.assertEqual(edges({"lines": tier, "tie": 2}), 0)
        self.assertEqual(edges({"lines": tier, "tie": 3}), 6)

    def test_proposal_cutoff_mask_cap_and_gradient(self):
        logits = torch.tensor([[0.0, -0.75, -0.76, 8.0]], requires_grad=True)
        mask = torch.tensor([[True, True, True, False]])
        soft, hard = proposals(logits, mask)
        self.assertEqual(hard.item(), 2)
        soft.sum().backward()
        self.assertLess(logits.grad[0, 0].item(), 0)
        self.assertEqual(logits.grad[0, 3].item(), 0)
        _, capped = proposals(
            torch.zeros((2, 16)), torch.arange(16) < torch.tensor([[0], [16]])
        )
        self.assertEqual(capped.tolist(), [0, 12])

    def test_handoff_drift_and_padding(self):
        data = {
            "start": torch.tensor([0, 2]),
            "length": torch.tensor([2, 1]),
            "kind": torch.tensor([1, 10, 10]),
            "hidden": torch.eye(3),
        }
        old = torch.tensor([0.0, 1.0, 0.0])
        new = torch.tensor([2.0, 1.0, 0.0])
        values = terms(data, torch.arange(2), new, old, old)
        self.assertLess(values["end_shift"][0], 0)
        self.assertEqual(values["fan"].tolist(), [1.0, 0.0])
        self.assertEqual(values["rank_loss"].tolist(), [1.0, 0.0])
        self.assertEqual(values["tv"][1].item(), 0)

    def test_selection_rejects_drift_and_excess(self):
        baseline = {"fan": 2.0}
        parent = {"regret": 0.1}
        good = {"regret": 0.09, "fan": 1.9, "tv": 0.04, "end_shift": 0.0001}
        self.assertEqual(score(good, baseline, parent, 1, 0.1), 0.09)
        for key, value in (
            ("regret", 0.2),
            ("fan", 2.1),
            ("tv", 0.11),
            ("end_shift", -0.003),
        ):
            record = {**good, key: value}
            self.assertEqual(score(record, baseline, parent, 1, 0.1), float("inf"))
