import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch

from long_fork_rank import EPS, Panel, Rank, allowed, choices, drift


def fixture():
    return {
        "lengths": torch.tensor([4, 2]),
        "seeds": torch.tensor([4, 5]),
        "x": torch.zeros((6, 1)),
        "n": torch.tensor([1, 0, 1, 2, 1, 1]),
        "base": torch.zeros(6),
        "score": torch.zeros(6),
        "first": torch.tensor([[i, 1, 2, 192] for i in [2, 10, 2, 1, 3, 5]]),
        "key": torch.tensor([15] * 4 + [27] * 2),
        "y": torch.tensor([0.0, 0.1, 0.2, 0.0, 0.3, 0.5]),
        "reply": torch.tensor([0.2, 0.0, 0.3, torch.nan, 0.2, 0.2 + EPS / 2]),
    }


class RankTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.data = fixture()
        self.original = torch.zeros(6)

    def objective(self):
        return Rank(Panel(self.data, torch.ones(1)), self.original)

    def test_strict_masks_near_ties_and_action_identity(self):
        objective = self.objective()
        self.assertEqual(objective.count.tolist(), [2, 0])
        self.assertAlmostEqual(float(objective.weights.sum()), 0.5)
        self.data["y"][0] = torch.nan
        self.assertEqual(self.objective().count.tolist(), [1, 0])
        self.data["key"][2] = 3
        with self.assertRaises(ValueError):
            self.objective()

    def test_loss_favors_better_replies_and_anchors_unobserved_only_to_original(self):
        obj = self.objective()
        pred = self.original[obj.panel.index].requires_grad_()
        obj.loss(pred, obj.rows).sum().backward()
        self.assertLess(float(pred.grad[0, 2]), float(pred.grad[0, 0]))
        self.assertEqual(float(pred.grad[0, 1]), 0)
        self.assertEqual(float(pred.grad[0, 3]), 0)
        self.assertTrue((pred.grad[1] == 0).all())
        altered = pred.detach().clone()
        altered[0, 3] = 0.1
        altered[1, 2:] = 0.1
        delta = obj.loss(altered, obj.rows) - obj.loss(pred.detach(), obj.rows)
        self.assertGreater(float(delta[0]), 0)
        self.assertEqual(float(delta[1]), 0)

    def test_unrestricted_drift_checks_both_selected_lines_and_validation_guard(self):
        panel = self.objective().panel
        parent = choices(panel, self.original)
        after = choices(panel, torch.tensor([0, 0, 0, 1, 0, 1]))
        changes = drift(panel, parent, after, torch.tensor([1, 2]))
        self.assertEqual(changes["changed"], 2)
        self.assertEqual(changes["unsupported"], 1)
        self.assertEqual(changes["tied"], 1)
        metrics = {"drift": changes, "own": {"opening": {"regret": 0.1}}}
        self.assertFalse(allowed(metrics, metrics))
        changes["unsupported"] = 0
        self.assertTrue(allowed(metrics, metrics))
        self.assertFalse(allowed(metrics, {"own": {"opening": {"regret": 0.09}}}))


if __name__ == "__main__":
    unittest.main()
