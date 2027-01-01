import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import long_fork_ready as ready


class ReadyTests(unittest.TestCase):
    def test_load_weights_and_reject_duplicates(self):
        ids = torch.tensor(
            [[10, 1, 1, 0], [10, 1, 1, 1], [10, 1, 2, 0], [10, 2, 1, 0], [10, 2, 1, 1]]
        )
        shard = {
            "ids": ids,
            "x": torch.zeros((5, 28)),
            "y": torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0]),
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ready.pt"
            torch.save(shard, path)
            data, seeds, _ = ready.load([path])
            self.assertEqual(seeds, [10])
            self.assertTrue(
                torch.allclose(
                    data["w"],
                    torch.tensor([0.125, 0.125, 0.25, 0.25, 0.25], dtype=torch.float64),
                )
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                ready.load([path, path])

    def test_reject_inconsistent_outcomes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.pt"
            torch.save(
                {
                    "ids": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
                    "x": torch.zeros((2, 28)),
                    "y": torch.tensor([1.0, -1.0]),
                },
                path,
            )
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                ready.load([path])


if __name__ == "__main__":
    unittest.main()
