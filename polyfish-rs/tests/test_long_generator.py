import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np
import torch

from long_generator import bce, dataset, encode, lookup, metrics, network, table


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
        rows = np.array([[17, 1, 1, 0, 10], [2, 1, 1, 1, 2], [4, 2, 1, 2, 3], [2, 3, 1, 3, 4], [4, 1, 0, 2, 1]])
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
