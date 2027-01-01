"""Budgeted, adaptive and batched inference against the CPU reference."""

import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import base64
import io
import json
import random
import struct
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from latent_search.executor import EdgeBudget, read_rows, restrict, select
from latent_search.graph import BOARD, OBS, PACKED
from latent_search.spatial import (
    CHECKPOINT,
    Reranker,
    Spatial,
    check_actor,
    frame,
    frontier,
)
from latent_search.transitions import CONSTANT, FIELDS, Local, encode


def line(path, n=None):
    return {
        "path": [(2, src, 2, 0) for src in path],
        "n": len(path) if n is None else n,
    }


def group(*paths):
    return {"packed": None, "lines": list(paths), "tie": len(paths)}


class MockRank:
    def __init__(self):
        self.rows = []

    def choose(self, rows):
        self.rows.extend(rows)
        return [r["tie"] - 1 for r in rows]

    def report(self):
        levels = frontier(self.rows)[0]
        return {
            "roots": len(self.rows),
            "steps": {i: len(a) for i, (a, _) in enumerate(levels)},
        }


class ForecastBudgetTests(unittest.TestCase):
    def setUp(self):
        self.config = {"binary": True, "rerank": True, "burst": 3}

    def test_share_prefixes_and_keep_whole_lines(self):
        rows = [
            line(range(8)),
            line([*range(7), 12]),
            line(range(4)),
            line([7]),
            line([8]),
        ]
        self.assertEqual(list(select(rows, 11)), [0, 1, 2, 3, 4])
        self.assertEqual(list(select(rows, 10)), [0, 2, 3, 4])

    def test_charges_supported_prefix_only_and_keeps_mixed_actions(self):
        a = line(range(10))
        zero = {"n": 0, "path": [(10, 0, 0, 0)]}
        lines = [a, line([2], 1), line(range(7, 17), 1), zero]
        self.assertEqual(list(select(lines, 11)), [0, 1, 3])
        self.assertEqual(list(select(lines, 10)), [0, 3])

    def test_restore_indices_and_skip_when_committed_actions_are_identical(self):
        budget = EdgeBudget(MockRank(), 10, self.config)
        a = group(line(range(9)), line([0, 1, 2, 10]), line([30, 31]))
        b = group(line(range(7)), line([0, 9, 10, 11, 12]), line([4, 5, 6]))
        self.assertEqual(restrict(a, 10, 3), (None, [0]))
        self.assertEqual(budget.choose([a, b, a]), [0, 2, 0])
        self.assertEqual(
            budget.report()["budget"],
            {"cap": 10, "eligible": 3, "limited": 3, "bypassed": 2, "offered": 9},
        )

    def test_reject_incomplete_gating_and_invalid_limits(self):
        for limit in (9, -1, 0, True, 12.5):
            with self.assertRaises(ValueError):
                EdgeBudget(MockRank(), limit, self.config)
        with self.assertRaises(ValueError):
            EdgeBudget(MockRank(), 24, dict(self.config, adaptive="consensus"))
        with self.assertRaises(ValueError):
            EdgeBudget(MockRank(), 20, self.config).choose([], with_scores=True)

    def test_matches_real_frontier_counts(self):
        rng = random.Random(7581)
        for _ in range(120):
            cap = rng.randint(10, 50)
            lines = [line(rng.choices(range(4), k=rng.randint(1, 10))) for _ in range(rng.randint(2, 24))]
            ids = list(select(lines, cap))
            self.assertEqual(ids, sorted(set(ids)))
            self.assertEqual(ids[0], 0)
            rows = [group(*(lines[i] for i in ids))]
            self.assertLessEqual(sum(len(x) for x, _ in frontier(rows)[0]), cap)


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
            self.assertEqual(
                row["lines"][1], {"path": [(2, 75, 76, 192)], "n": 1, "score": 1.25, "base": -0.5}
            )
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
        rank.spatial = SimpleNamespace(
            features=lambda rows: torch.zeros((len(rows[0]["lines"]), 1)), pending=[]
        )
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


class AdaptiveCommitment(unittest.TestCase):
    def test_scored_batch_preserves_picks_and_compact_suffix(self):
        rank = object.__new__(Reranker)
        rank.scale = torch.ones(1)
        rank.head = torch.nn.Identity()
        rank.spatial = SimpleNamespace(
            features=lambda rows: torch.tensor([[2.0], [1.5], [7.0], [1.0], [1.0]]),
            pending=[],
        )
        rank.calls = rank.n = rank.candidates = rank.changed = rank.first = 0
        rank.seconds = 0.0
        rank.weight = 1.0
        rank.lengths = Counter()

        def line(n, score, base, action):
            return {"n": n, "score": score, "base": base, "path": [[action, 0, 0, 0]]}

        rows = [
            {
                "tie": 3,
                "packed": [],
                "lines": [line(1, 2, 2, 1), line(1, 1, 0, 2), line(0, 0, 0, 10)],
            },
            {"tie": 2, "packed": [], "lines": [line(1, 2, 1, 2), line(1, 1, 0, 1)]},
        ]
        picks = rank.choose(rows)
        self.assertEqual(picks, [1, 0])
        scored = json.loads(json.dumps(rank.choose(rows, with_scores=True), allow_nan=False))
        self.assertEqual(scored, [[1, [2.0, 2.5, 0.0]], [0, [2.0, 2.0]]])
        self.assertEqual([j for j, _ in scored], picks)

    def test_only_finite_policy_vector_can_change(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            actor = root / "distilled"
            actor.mkdir()
            base = np.zeros(106059, dtype="<f4")
            base.tofile(root / "actor.f32")
            path = actor / "actor.f32"
            with patch("latent_search.spatial.OUT", root):
                allowed = base.copy()
                allowed[7744:7776] = 1.0
                allowed.tofile(path)
                check_actor(actor)
                for index, value in [
                    (7743, 1.0),
                    (7776, -0.0),
                    (7744, np.nan),
                    (7775, np.inf),
                ]:
                    changed = allowed.copy()
                    changed[index] = value
                    changed.tofile(path)
                    with self.subTest(index=index), self.assertRaises(ValueError):
                        check_actor(actor)
                path.write_bytes(allowed.tobytes() + b"x")
                with self.assertRaises(ValueError):
                    check_actor(actor)
                allowed[:-1].tofile(path)
                with self.assertRaises(ValueError):
                    check_actor(actor)


class LongPaths(unittest.TestCase):
    def test_share_only_in_root_and_stop_before_reward(self):
        a, b, c = [2, 2, 3, 192], [1, 3, 4, 192], [9, 121, 5, 183]
        rows = [
            {
                "tie": 3,
                "lines": [
                    {"path": [a, b], "n": 2},
                    {"path": [a, c], "n": 1},
                    {"path": [c], "n": 0},
                    {"path": [c], "n": 1},
                ],
            },
            {"tie": 1, "lines": [{"path": [a, b], "n": 2}]},
        ]
        layers, ends, roots = frontier(rows)
        self.assertEqual(len(layers), 2)
        torch.testing.assert_close(layers[0][0], torch.tensor([0, 1]))
        torch.testing.assert_close(layers[1][0], torch.tensor([0, 1]))
        torch.testing.assert_close(ends, torch.tensor([4, 2, 0, 5]))
        torch.testing.assert_close(roots, torch.tensor([0, 0, 0, 1]))
        rows[0]["lines"][1]["n"] = 2
        with self.assertRaises(ValueError):
            frontier(rows)
