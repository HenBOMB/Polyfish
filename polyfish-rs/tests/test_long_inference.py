import base64
import io
import struct
import unittest
from collections import Counter
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np
import torch

from long_executor import read_rows
from long_spatial import CHECKPOINT, Reranker, Spatial, frame, frontier
from recursive_feedback import encode
from recursive_local import CONSTANT, FIELDS, Local
from world_pilot_graph import BOARD, OBS, PACKED


class LongInputs(unittest.TestCase):
    def test_wire_preserves_full_precision_economy_and_padded_graph(self):
        values = np.arange(PACKED - 30, dtype="<f4") / 997.0
        record = np.zeros(PACKED, dtype="<f4")
        record[: len(values) - BOARD] = values[:-BOARD]
        record[-BOARD:] = values[-BOARD:]
        line = struct.pack("<IIff4B", 1, 1, 1.25, -0.5, 2, 75, 76, 192)
        body = (record.tobytes() + struct.pack("<I", 2) + line * 2) * 2
        header = f"L1B1 2 {len(body)}".encode()
        rows = read_rows(io.BytesIO(body), header)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["tie"], 2)
            self.assertEqual(row["lines"][1], {"path": [(2, 75, 76, 192)], "n": 1, "score": 1.25, "base": -0.5})
            binary = frame(row)
            old = frame({"packed": base64.b64encode(values.tobytes())})
            np.testing.assert_array_equal(binary[0], old[0])
            np.testing.assert_array_equal(binary[1], values[OBS + 4 : OBS + 8])
            np.testing.assert_array_equal(binary[1], old[1])
        with self.assertRaises(EOFError):
            read_rows(io.BytesIO(body[:-1]), header)

    def test_invalid_shader_indices_rejected(self):
        for code in [(2, -1, 0, 1), (3, 122, 1, 2), (4, 1, 122, 5), (5, 121, 121, 193), (9, 1, 1, 1)]:
            with self.assertRaises(ValueError):
                frontier([{"tie": 1, "lines": [{"n": 1, "path": [code]}]}])


class LongPrivateInference(unittest.TestCase):
    def test_private_input_matches_forward_with_duplicate_parents(self):
        table = torch.zeros(12 * 193, 2, FIELDS, 2)
        table[..., 0] = CONSTANT
        table[..., 1] = 7
        local = Local(table).eval()
        parent = torch.arange(2 * BOARD * (FIELDS + 1), dtype=torch.float32).reshape(2, BOARD, FIELDS + 1)
        before = parent.clone()
        ids = torch.tensor([1, 0, 0, 1])
        codes = torch.tensor([[2, 1, 2, 192], [2, 3, 4, 192], [2, 5, 6, 192], [2, 7, 8, 192]])
        gathered = parent.index_select(0, ids)
        original = gathered.clone()
        expected = local(gathered, codes)
        torch.testing.assert_close(gathered, original, rtol=0, atol=0)
        private = parent.index_select(0, ids)
        actual = local._advance_private(private, codes)
        self.assertIs(actual, private)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(parent, before, rtol=0, atol=0)

    def test_candidate_choice_preserves_precision_and_rejects_nonfinite(self):
        rank = Reranker.__new__(Reranker)
        rank.spatial = SimpleNamespace(features=lambda rows: torch.zeros((len(rows[0]["lines"]), 1)), pending=[])
        rank.head = lambda x: x
        rank.scale = torch.ones(1)
        rank.weight = 1.0
        rank.changed = rank.first = rank.calls = rank.n = rank.candidates = 0
        rank.seconds = 0.0
        rank.lengths = Counter()
        def line(score, action):
            return {"score": score, "base": 0.0, "n": 0, "path": [action]}
        row = {"packed": None, "tie": 3, "lines": [line(1.0, 0), line(1.0 + 1e-10, 1), line(1.0 + 1e-10, 2)]}
        self.assertEqual(rank.choose([row]), [1])
        row["lines"][1]["score"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite candidate score"):
            rank.choose([row])
        row["lines"][1]["score"] = float("inf")
        with self.assertRaisesRegex(ValueError, "nonfinite candidate score"):
            rank.choose([row])


@unittest.skipUnless(torch.backends.mps.is_available() and CHECKPOINT.exists(), "needs long1 and MPS")
class LongMetal(unittest.TestCase):
    @torch.inference_mode()
    def test_branching_padded_boards_and_endpoints(self):
        with np.load(CHECKPOINT.with_name("example.npz")) as data:
            frames = [(p, e, None) for p, e in zip(data["packed"][:3], data["economy"][:3], strict=True)]
            actions = torch.as_tensor(data["actions"], dtype=torch.long)
        fast, ref = Spatial(), Spatial(optimized=False)
        state = fast.start(frames)
        parents = torch.tensor([2, 0, 0, 1, 2])
        for depth in range(10):
            codes = actions[depth].index_select(0, torch.tensor([2, 0, 0, 1, 2]))
            state = fast.advance(state, parents, codes)
            torch.testing.assert_close(state[-1][:5].cpu(), encode(state[2]), rtol=0, atol=0)
            parents = torch.arange(5)
        rows = []
        for i, (packed, economy, _) in enumerate(frames):
            x = packed.astype(np.float32)
            x[OBS + 4 : OBS + 8] = economy
            lines = [{"n": n, "path": actions[:n, i].tolist()} for n in (10, 0, 1, 4, 10, 7)]
            rows.append({"packed": x, "tie": len(lines), "lines": lines})
        actual = fast.features(rows).cpu()
        expected = ref.features(rows).cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)
        torch.testing.assert_close(actual[1::6], torch.zeros_like(actual[1::6]))
