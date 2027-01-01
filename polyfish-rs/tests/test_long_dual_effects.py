import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np

from long_dual_effects import differences, integer, rates


class EffectTests(unittest.TestCase):
    def test_exact_engine_results(self):
        for result in ("-1.0", "0", "1.0"):
            self.assertEqual(integer(result), float(result))
        for value in ("0.1", "nan", "inf"):
            with self.assertRaises(ValueError):
                integer(value)

    def test_pairing_retains_identical_samples(self):
        samples = rates(np.asarray([[3, 4, 30, 40], [1, 2, 9, 10], [2, 2, 0, 1]]))
        np.testing.assert_array_equal(samples[0], [0.75, 0.75])
        np.testing.assert_array_equal(
            differences(samples, samples)["ci95"], [[0.0, 0.0], [0.0, 0.0]]
        )

    def test_difference_direction(self):
        a = np.tile([0.75, 0.875], (3, 1))
        b = np.tile([0.5, 1.0], (3, 1))
        self.assertEqual(differences(a, b)["delta"], [0.25, -0.125])
