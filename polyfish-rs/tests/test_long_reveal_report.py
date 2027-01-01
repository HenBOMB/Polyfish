import unittest
from collections import Counter
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_reveal_report import RATES, paired


class RevealReport(unittest.TestCase):
    def row(self, win, done, eligible):
        row = Counter()
        for a, b, _ in RATES.values():
            row.update({a: 1, b: 1})
        row["games"] = 1
        row["wins"] = win
        row["ordinary_all_completed_turns"] = done
        row["ordinary_all_eligible_turns"] = eligible
        return row

    def test_map_pairs_and_weighted_turns(self):
        a, b = self.row(1, 1, 1), self.row(0, 0, 9)
        result = paired({"control": [a, b, a, b], "both": [b, a, b, a]}, draws=500)
        self.assertEqual(result["maps"], 2)
        self.assertEqual(result["rates"]["control"]["win"], 50)
        self.assertEqual(result["rates"]["both"]["all"], 10)
        self.assertEqual(result["differences"]["both-control"]["win"], [0, 0, 0])

    def test_incomplete_pairs(self):
        with self.assertRaises(ValueError):
            paired({"control": [self.row(1, 1, 1)]})
