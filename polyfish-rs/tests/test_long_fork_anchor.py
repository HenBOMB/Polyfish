import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from long_fork_anchor import drift, terms


class AnchorTests(unittest.TestCase):
    def test_masked_kl_tv_and_map_means(self):
        data = {
            "ids": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [2, 1, 1, 0]]),
            "length": torch.tensor([2, 3, 2]),
            "start": torch.tensor([0, 2, 5]),
            "hidden": torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 1.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                ]
            ),
        }
        old = torch.tensor([0.4, -0.2])
        new = torch.tensor([-0.1, 0.3], requires_grad=True)
        kl, tv, _change = terms(data, torch.tensor([0, 1, 2]), old, new)
        for i in range(3):
            h = data["hidden"][data["start"][i] : data["start"][i] + data["length"][i]]
            p = (h @ old).softmax(0)
            q = (h @ new).softmax(0)
            self.assertTrue(torch.allclose(kl[i], (p * (p.log() - q.log())).sum()))
            self.assertTrue(torch.allclose(tv[i], (p - q).abs().sum() / 2))
        kl.mean().backward()
        self.assertTrue(torch.isfinite(new.grad).all())
        result = drift(data, old, new)
        self.assertAlmostEqual(result["tv"], ((tv[:2].mean() + tv[2]) / 2).item())
        same = drift(data, old, old)
        self.assertEqual(same["kl"], 0.0)
        self.assertEqual(same["tv"], 0.0)


if __name__ == "__main__":
    unittest.main()
