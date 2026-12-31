import base64
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError as err:
    raise unittest.SkipTest("requires PyTorch and NumPy") from err

from recursive_search import (
    BOARD,
    OBS,
    PACKED,
    choose,
    levels,
    material,
    search,
    unpack,
)
from recursive_search_report import compare, paired


class SearchChecks(unittest.TestCase):
    def test_packed_frame(self):
        x = np.arange(OBS + 30 + BOARD, dtype=np.float32) / 1000
        packed, economy, enemy = unpack({"packed": base64.b64encode(x)})
        self.assertEqual(len(packed), PACKED)
        np.testing.assert_array_equal(economy, x[OBS + 4 : OBS + 8])
        np.testing.assert_array_equal(packed[-BOARD:], x[-BOARD:].astype(np.float16))
        self.assertFalse(packed[OBS + 30 : -BOARD].any())
        self.assertFalse(enemy.any())

    def test_discount_and_order(self):
        self.assertEqual(choose([[4, -1], [4, 0]]), [0, 1])
        self.assertEqual(choose([[4], [3, 2]]), [1, 2])
        self.assertEqual(choose([[4], [3, 2]], 1), [0, 1])
        self.assertEqual(choose([[-1], [-2]]), [0, 1])

    def test_owner_sign_and_partial_hp(self):
        result = material(
            torch.tensor([[1, 2, 1], [1, 0, 2]]),
            torch.tensor([[0.8, 0.4, 0.7], [0.5, 0.0, 0.5]]),
            torch.tensor([[0, 1], [2, 1]]),
        )
        self.assertEqual(result.tolist(), [8, -30])

    def test_prefix_reuse_and_branch_guard(self):
        row = {"codes": [[1, 0, 3, 192], [1, 1, 3, 192], [1, 2, 4, 192]], "plans": [[0, 1, 2], [0, 2], [2, 1]]}
        edges = list(levels([row, row], 5))
        self.assertEqual(list(map(len, edges)), [4, 6, 2])
        self.assertEqual(edges[0][0][2], [(0, 0), (0, 1)])

        def advance(mem, code):
            result = mem.clone()
            result[torch.arange(len(code)), code[:, 2], :] = 0
            return result

        scenario = torch.zeros(2, 121, 23)
        scenario[:, :3, 3] = 1
        scenario[:, 3:5, 3] = 2
        scenario[:, :5, 7] = 1
        model = SimpleNamespace(s=SimpleNamespace(local=advance))
        with patch("recursive_search.view", return_value=scenario), patch("recursive_search.unpack"):
            rows, count = search(model, [row, row], False, 5)
        self.assertEqual(count, 8)
        self.assertEqual(rows, [[[40], [40, 40], [40, 40]]] * 2)
        self.assertEqual(float(scenario[0, 3, 3]), 2)

    def test_first_choice_ties_and_replay_cutoff(self):
        q = {
            "plans": [[0, 1], [1, 0]],
            "scores": [[4, 7], [4, 7]],
            "exact": [0, 2],
            "greedy": [0, 1],
            "raw": {"pick": [1, 2]},
            "audits": [[[4, 7], None], [[4], 1]],
        }
        row = compare(q, "raw")
        self.assertTrue(row["optimal"] and not row["agree"])
        self.assertTrue(row["real_illegal"] and row["past_reveal"])
        self.assertFalse(row["real_optimal"])

    def test_bootstrap_retains_both_seats(self):
        a, b = np.array([1.0, 0.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0, 0.0])
        result = paired(a, b)
        self.assertEqual((result["lo"], result["hi"]), (0.0, 0.0))
