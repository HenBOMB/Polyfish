import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch

import long_distill
from goal_executor_train import Actor


class DistillationTests(unittest.TestCase):
    def test_features_are_frozen_and_restricted_to_supported_actions(self):
        actor = Actor()
        actor.requires_grad_(False)
        row = {
            "id": [8, 1, 0, 0],
            "input": {
                "legal": [[2, 1, 2, 3], [2, 1, 3, 4], [10, 121, 121, 192]],
                "features": [[1.0] * 48, [2.0] * 48, [3.0] * 48],
            },
            "targets": {
                "policy": {
                    "indices": [0, 2],
                    "probabilities": [0.2, 0.8],
                    "scores": [0.1, 0.3],
                }
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text(json.dumps(row) + "\n")
            seed, hidden, probability, score = long_distill.load(path, actor)[0]
        expected = torch.relu(
            actor.first(
                torch.tensor([row["input"]["features"][0], row["input"]["features"][2]])
            )
            + actor.code(torch.tensor([3, 192]))
        )
        self.assertEqual(seed, 8)
        self.assertTrue(torch.allclose(hidden, expected))
        self.assertFalse(hidden.requires_grad)
        self.assertTrue(torch.allclose(probability, torch.tensor([0.2, 0.8])))
        self.assertTrue(torch.allclose(score, torch.tensor([0.1, 0.3])))
        self.assertTrue(all(not p.requires_grad for p in actor.parameters()))

    def test_map_weighting_and_tied_best_scores(self):
        # Two observations on one map and one on another get equal map weight.
        features = torch.tensor([[1.0], [0.0]])
        probability = torch.tensor([0.5, 0.5])
        groups = [
            (1, features, probability, torch.tensor([1.0, 1.0])),
            (1, features, probability, torch.tensor([0.0, 2.0])),
            (2, features, probability, torch.tensor([3.0, 0.0])),
        ]
        metrics = long_distill.evaluate(groups, torch.tensor([1.0]), torch.tensor(0.0))
        self.assertEqual(metrics["maps"], 2)
        self.assertEqual(metrics["groups"], 3)
        self.assertAlmostEqual(metrics["match"], 0.75)
        self.assertAlmostEqual(metrics["regret"], 0.5)
        self.assertAlmostEqual(metrics["by_map"]["1"][2], 1.0)
        self.assertAlmostEqual(metrics["by_map"]["2"][2], 0.0)

    def test_rejects_actor_provenance_before_loading_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out, baseline = root / "data", root / "student", root / "baseline"
            data.mkdir()
            baseline.mkdir()
            (baseline / "actor.f32").write_bytes(b"original")
            manifest = {
                "schema": 1,
                "teacher": {
                    "usage_source": "long1",
                    "usage_device": "mps",
                    "config": {"burst": 1},
                    "model_sha256": {"actor.f32": "incorrect"},
                },
            }
            (data / "manifest.json").write_text(json.dumps(manifest))
            with (
                patch.object(long_distill, "OUT", baseline),
                patch.object(long_distill, "load") as load,
            ):
                with self.assertRaisesRegex(ValueError, "actor provenance mismatch"):
                    long_distill.fit(data, out, epochs=0)
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
