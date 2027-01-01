import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np
import torch

from goal_executor_train import SCALE, Actor
from long_ready_value import (
    Residual,
    compare,
    dataset,
    digest,
    losses,
    partition,
    samples,
)


def fixture():
    rows = {}
    for seat, turn, count in [(1, 0, 3), (1, 1, 1), (2, 0, 1)]:
        for ply in range(count):
            rows[5, seat, turn, ply] = ([seat + turn] * 12 + [ply] * 16, 3 - 2 * seat)
    return rows


class ReadyValue(unittest.TestCase):
    def test_equal_game_turn_then_root_weights(self):
        rows = fixture()
        data = dataset(rows, [5])
        np.testing.assert_allclose(data["w"].numpy(), [1 / 12] * 3 + [0.25, 0.5])
        self.assertEqual(data["y"].tolist(), [1, 1, 1, 1, 0])
        score = losses(torch.zeros(5), data)
        self.assertAlmostEqual(score["brier"].dot(data["w"]).item(), 0.25)
        self.assertAlmostEqual(score["logloss"].dot(data["w"]).item(), np.log(2))
        del rows[5, 1, 0, 1]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            dataset(rows, [5])

    def test_anchor_equivalence_and_readiness_mask(self):
        data = dataset(fixture(), [5])
        value = Actor().value.requires_grad_(False)
        prior = value(data["x"][:, :12] / torch.from_numpy(SCALE)).flatten()
        for use_ready in (True, False):
            model = Residual(value, data, use_ready)
            self.assertTrue(torch.equal(model(data["x"]), prior))
            with torch.no_grad():
                model.head.weight[:, 12:] = 0.125
            self.assertEqual(torch.equal(model(data["x"]), prior), not use_ready)

    def test_split_is_deterministic_and_map_disjoint(self):
        fit, stop = partition(range(72))
        self.assertEqual((len(fit), len(stop)), (56, 16))
        self.assertFalse(set(fit) & set(stop))
        self.assertEqual(partition(reversed(range(72))), (fit, stop))

    def test_bootstrap_retains_paired_maps(self):
        values = {
            k: {"brier": np.array([0.3, 0.1]) + delta}
            for k, delta in (("base", 0), ("state", -0.01), ("ready", -0.03))
        }
        result = compare(values, np.array([[0, 0], [1, 1], [1, 0]]))
        diff = result["ready_minus_state"]["brier"]
        np.testing.assert_allclose([diff["delta"], *diff["ci95"]], -0.02)

    def test_manifest_and_seat_integrity(self):
        with TemporaryDirectory() as name:
            path = Path(name) / "rows.jsonl"
            rows = [
                {
                    "id": uid,
                    "input": {"state": x[:12], "ready": x[12:]},
                    "targets": {"value": y},
                }
                for uid, (x, y) in fixture().items()
            ]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            split = {
                "output_sha256": digest(path),
                "seeds": [5],
                "counts": {"rows": 5, "observed_outcomes": 5},
            }
            self.assertEqual(samples(path, split), fixture())
            rows[1]["targets"]["value"] = -1
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "checksum"):
                samples(path, split)
            split["output_sha256"] = digest(path)
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                samples(path, split)
