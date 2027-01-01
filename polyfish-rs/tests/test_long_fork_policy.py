import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import long_fork_policy as policy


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
            self.assertTrue(
                torch.allclose(loss[i], -(prob * F.log_softmax(logits, dim=0)).sum())
            )
            self.assertEqual(
                match[i].item(),
                float(scores[logits.argmax()] >= scores.max() - policy.GAP),
            )
            self.assertTrue(
                torch.allclose(regret[i], scores.max() - scores[logits.argmax()])
            )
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


if __name__ == "__main__":
    unittest.main()
