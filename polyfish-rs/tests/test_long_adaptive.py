import json
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np
import torch

from long_spatial import Reranker, check_actor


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
        scored = json.loads(
            json.dumps(rank.choose(rows, with_scores=True), allow_nan=False)
        )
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
            with patch("long_spatial.OUT", root):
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
