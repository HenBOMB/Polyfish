import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ImportError:
    raise unittest.SkipTest("the strategic critic requires PyTorch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from continue_strategic_forecast import score
from train_live_portfolio_critic import report_scores
from train_strategic_portfolio_forecast import exact_scores, expected_regret, panel, train_critic


class StrategicCriticTests(unittest.TestCase):
    def test_expected_cost_is_local_to_board_and_reply_policy(self):
        outcomes = torch.tensor([[[1., 0.5, 0.], [0., 0., 0.]], [[1., 1., 1.], [0., 1., 1.]]])
        logits = torch.tensor([0.5, 0.3, 0.2]).log().expand_as(outcomes).clone().requires_grad_()
        loss = expected_regret(logits, outcomes)
        self.assertAlmostEqual(float(loss.detach()), (0.35 + 0.5) / 4)
        loss.backward()
        self.assertEqual(int(logits.grad[0, 1].count_nonzero()), 0)
        self.assertEqual(int(logits.grad[1, 0].count_nonzero()), 0)
        self.assertLess(float(logits.grad[0, 0, 0]), 0)
        self.assertGreater(float(logits.grad[0, 0, 2]), 0)
        with self.assertRaises(ValueError):
            expected_regret(logits, outcomes[:, 0])

    def test_default_critic_cost_is_zero_for_equal_outcomes(self):
        outcomes = torch.ones(2, 1, 3)
        data = SimpleNamespace(seeds=[1, 2], replies=torch.ones(2, 1, 3, 2),
                               outcomes=outcomes, live=outcomes.bool())
        _, _, history = train_critic(data, data, SimpleNamespace(scale=torch.ones(2)), steps=1)
        for row in history:
            self.assertEqual(row["train_loss"], 0)
            self.assertEqual(row["validation"]["loss"], 0)

    def test_rank_raw_scores_even_when_sigmoid_rounds_both_to_one(self):
        outcomes = torch.tensor([[[0., 1., 0.]]])
        data = SimpleNamespace(seeds=[1], outcomes=outcomes, live=torch.ones_like(outcomes).bool())
        forecasts = torch.tensor([[[30.], [31.], [-30.]]])
        scores = score(torch.nn.Identity(), forecasts, data, SimpleNamespace(scale=torch.ones(1)))
        torch.testing.assert_close(exact_scores(scores), scores)
        two_opponents = torch.cat((scores, -scores), dim=1)
        torch.testing.assert_close(exact_scores(two_opponents), two_opponents.sigmoid())
        self.assertEqual(int(scores.sigmoid().argmax()), 0)
        stats = report_scores(scores, panel(data), from_logits=True)
        self.assertEqual(stats["regret"], 0)
        self.assertAlmostEqual(stats["brier"], 1 / 3)
