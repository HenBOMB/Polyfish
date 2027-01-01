import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np
import torch

from latent_search import actor, ranking
from latent_search.generator import (
    bce,
    dataset,
    encode,
    lookup,
    metrics,
    network,
    table,
)


class GeneratorTests(unittest.TestCase):
    def test_packed_lookup_matches_neural_logits(self):
        words = np.random.default_rng(42).integers(0, 2**32, 5000, dtype=np.int64)
        words[:4] = [0, 255, 1 << 31, (1 << 32) - 1]
        with torch.random.fork_rng():
            torch.manual_seed(7)
            model = network()
        for cutoff in (0.25, 0.5, 0.9):
            packed = table(model, cutoff)
            direct = model(encode(words)).flatten().detach().numpy()
            logits = lookup(packed, words)
            np.testing.assert_allclose(logits, direct - np.log(cutoff / (1.0 - cutoff)), atol=2e-6)

    def test_unrepresented_positives_count_against_recall(self):
        # word, prefix length, is legal, vocabulary group, multiplicity
        rows = np.array(
            [[17, 1, 1, 0, 10], [2, 1, 1, 1, 2], [4, 2, 1, 2, 3], [2, 3, 1, 3, 4], [4, 1, 0, 2, 1]]
        )
        scores = metrics(rows, np.ones(len(rows), bool))
        self.assertAlmostEqual(scores["unlocks"]["recall"], 5 / 9)
        self.assertAlmostEqual(scores["unlocks"]["precision"], 5 / 6)
        self.assertEqual(scores["by_depth"][3]["recall"], 0)
        self.assertAlmostEqual(scores["extended"]["ceiling"], 3 / 7)
        x, neg, pos = dataset(rows)
        self.assertEqual(x.size(0), 3)
        self.assertEqual(pos.sum(), 15)
        self.assertEqual(neg.sum(), 1)

    def test_collapsed_loss_counts_mixed_labels(self):
        rows = np.array([[17, 1, 1, 0, 4], [17, 2, 0, 0, 1], [9, 1, 0, 1, 5], [1, 1, 1, 3, 99]])
        _, neg, pos = dataset(rows)
        score = torch.tensor([0.1, -0.4])
        target = torch.tensor([0.0] * 5 + [1.0] * 4 + [0.0])
        expected = torch.nn.functional.binary_cross_entropy_with_logits(score.repeat_interleave(5), target)
        torch.testing.assert_close(bce(score, neg, pos), expected)


class PolicyTests(unittest.TestCase):
    def test_ranker_rejects_reserved_maps_in_either_cache_and_overlapping_splits(self):
        reserved = next(iter(ranking.load_seed_file()))
        for a, b in [(reserved, 4), (4, reserved), (4, 4)]:
            panels = [
                dict(seeds=torch.tensor([seed]), lengths=torch.tensor([1]), y=torch.ones(1, 5))
                for seed in (a, b)
            ]
            with self.subTest(train=a, valid=b), patch.object(ranking, "cache", side_effect=panels):
                with self.assertRaisesRegex(ValueError, "seeds"):
                    ranking.train()

    def test_demo_records_use_acting_seat_and_preserve_legal_rows(self):
        rows = []
        for seat in (1, 2):
            rows.extend([2, 1, seat, 3])
            rows.extend(np.zeros(actor.V))
            rows.extend(np.arange(2 * (actor.N + 1)))
            rows.extend(actor.STEP)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "game.bin"
            np.asarray([*rows, 0, 1], dtype="<f4").tofile(path)
            first, second = actor.records(path)
        self.assertEqual((first[-1], second[-1]), (1, -1))
        self.assertEqual(first[0].shape, (2, actor.N + 1))
        self.assertEqual(first[0][first[1], 0], actor.N + 1)
        np.testing.assert_array_equal(second[3] - second[2], actor.STEP)

    def test_ranking_only_compares_complete_replays_within_each_root(self):
        rows = torch.tensor(
            [
                [1, 0, 1, 0.1, 0.25],
                [2, 0, 2, 0.2, 0.75],
                [5, 0, 9, 0.9, float("nan")],
                [3, 0, 8, 0.3, 0.05],
                [5, 0, 1, 0.4, 0.30],
            ]
        )
        data = ranking.prepare({"lengths": torch.tensor([3, 2]), "y": rows})
        self.assertEqual(data["valid"].tolist(), [True] * 5)
        result = ranking.stats(data, torch.zeros(5))
        self.assertEqual(result["decisive"], 2)
        self.assertEqual(result["best"], 0.5)
        self.assertAlmostEqual(result["regret"], 0.125)
