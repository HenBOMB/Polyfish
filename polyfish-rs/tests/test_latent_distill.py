import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch
from torch.nn import functional as F

from latent_search import distill as policy
from latent_search.distill import edges, proposals, score, terms


class BudgetTests(unittest.TestCase):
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
        _, capped = proposals(torch.zeros((2, 16)), torch.arange(16) < torch.tensor([[0], [16]]))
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


def groups():
    return [
        (
            1,
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([0.8, 0.2]),
            torch.tensor([0.4, 0.1]),
        ),
        (
            2,
            torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]),
            torch.tensor([0.2, 0.3, 0.5]),
            torch.tensor([0.1, 0.2, 0.3]),
        ),
    ]


class PolicyTests(unittest.TestCase):
    def test_vectorized_matches_individual(self):
        data = policy.pack(groups())
        weight = torch.tensor([0.4, -0.1], requires_grad=True)
        loss, match, regret = policy.batch(data, torch.arange(2), weight)
        for i, (_, hidden, prob, scores) in enumerate(groups()):
            logits = hidden @ weight
            self.assertTrue(torch.allclose(loss[i], -(prob * F.log_softmax(logits, dim=0)).sum()))
            self.assertEqual(
                match[i].item(),
                float(scores[logits.argmax()] >= scores.max() - policy.GAP),
            )
            self.assertTrue(torch.allclose(regret[i], scores.max() - scores[logits.argmax()]))
        loss.mean().backward()
        self.assertTrue(torch.isfinite(weight.grad).all())
        result = policy.evaluate(data, weight)
        self.assertEqual((result["maps"], result["groups"]), (2, 2))
        self.assertAlmostEqual(result["loss"], loss.mean().item())

    def test_merge_rejects_overlap(self):
        data = policy.pack(groups())
        data.update(
            schema=1,
            seeds=[1, 2],
            frozen_hash="abc",
            teacher={"id": 1},
            source={"panel_sha256": "x"},
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.pt"
            torch.save(data, path)
            with self.assertRaisesRegex(ValueError, "overlapping maps"):
                policy.merge([path, path], "abc")
            with self.assertRaisesRegex(ValueError, "actor mismatch"):
                policy.merge([path], "bad")

    def test_frozen_hash_excludes_only_policy_row(self):
        actor = policy.Actor()
        original = policy.frozen_hash(actor)
        with torch.no_grad():
            actor.out.weight[0].add_(1)
        self.assertEqual(policy.frozen_hash(actor), original)
        with torch.no_grad():
            actor.out.weight[1, 0].add_(1)
        self.assertNotEqual(policy.frozen_hash(actor), original)
