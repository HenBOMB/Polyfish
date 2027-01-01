import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("the hierarchy requires PyTorch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from portfolio_hierarchy import EndpointRanker, Hierarchy, choose_with_inertia, goal_catalog, goal_tensor, load_hierarchy


class GoalReviewTests(unittest.TestCase):
    def test_spatial_ranker_preserves_the_lower_planners_target(self):
        baseline = Hierarchy(8)
        ranker = EndpointRanker(8 + 48, use_map=True)
        refit = load_hierarchy({
            "state": baseline.state_dict(),
            "endpoint_ranker": {
                "version": 1, "use_map": True, "forecast": ranker.forecast.state_dict(),
                "critic": ranker.value.state_dict(),
            },
        }, 8)
        row = {"commitments": [{"target": 4}], "candidates": [], "commitment_capital": 38}
        code, valid = goal_tensor([goal_catalog(row)])
        state = torch.ones((1, 8))
        spatial = torch.ones((1, 32, 11, 11))
        expected_indices, expected_target, _ = baseline.plan(state, code, valid)
        indices, target, scores = refit.plan(state, code, valid, spatial=spatial)
        torch.testing.assert_close(indices, expected_indices)
        torch.testing.assert_close(target, expected_target)
        context = baseline.context(state, code[:, indices[0]])
        torch.testing.assert_close(scores, ranker(context, spatial).squeeze(-1))

    def test_inertia_requires_clear_gain_over_incumbent(self):
        indices = torch.tensor([[2, 0], [2, 0], [2, 0], [2, 0]])
        values = torch.tensor([[0.5, 0.53], [0.5, 0.625], [0.5, 0.66], [0.5, 0.53]])
        incumbent = torch.tensor([2, 2, 2, -1])
        selected = choose_with_inertia(indices, values.logit(), incumbent, margin=0.125)
        self.assertEqual(selected.tolist(), [0, 0, 1, 1])

    def test_inertia_distinguishes_roundoff_from_a_clear_gain(self):
        indices = torch.tensor([[2, 0], [2, 0]])
        for dtype in (torch.float32, torch.float64):
            eps = torch.finfo(dtype).eps
            values = torch.tensor([[0.5, 0.625 + eps / 2], [0.5, 0.625 + 16 * eps]], dtype=dtype)
            selected = choose_with_inertia(indices, values.logit(), torch.tensor([2, 2]), margin=0.125)
            self.assertEqual(selected.tolist(), [0, 1])

    def test_affordable_incumbent_stays_in_catalog_and_shortlist(self):
        goal = {"target": 3, "keep": 5, "paced": True}
        row = {"commitments": [{"target": 1}, {"target": 4}], "candidates": [],
               "commitment_capital": 38}
        catalog = goal_catalog(row, goal)
        self.assertEqual(catalog[-1], goal)
        model = Hierarchy(8)
        with torch.no_grad():
            model.proposal[-1].weight.zero_()
            model.proposal[-1].bias.zero_()
        code, valid = goal_tensor([catalog])
        indices, forecasts, values = model.plan(torch.zeros((1, 8)), code, valid, torch.tensor([4]))
        self.assertIn(4, indices[0].tolist())
        self.assertEqual(forecasts.shape, (1, 3, 192))
        self.assertTrue(values.isfinite().all())

    def test_review_with_two_options_ignores_batch_padding(self):
        row = {"commitments": [], "candidates": [], "commitment_capital": 38}
        small = goal_catalog(row)
        large = goal_catalog({**row, "commitments": [{"target": 4}]})
        code, valid = goal_tensor([small, large])
        model = Hierarchy(8)
        incumbent = torch.tensor([0, -1])
        indices, _, values = model.plan(torch.zeros((2, 8)), code, valid, incumbent)
        self.assertEqual(int(values[0].isfinite().sum()), 2)
        slots = choose_with_inertia(indices, values, incumbent, margin=0.05)
        self.assertLess(int(indices[0, slots[0]]), 2)
