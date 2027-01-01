import json
import tempfile
import unittest
from argparse import Namespace
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch

from long_fork_halving import METHODS, compare, stats
from long_fork_value import (
    Objective,
    Panel,
    check_split,
    combine,
    fit,
    paired,
    readout,
    selection,
)
from long_rank_train import regressor


def sample(seed=1):
    return {
        "ids": torch.tensor([[seed, 1, 1, 0], [seed + 1, 2, 1, 0]]),
        "lengths": torch.tensor([4, 2]),
        "seeds": torch.tensor([seed, seed + 1]),
        "x": torch.tensor([[3.0], [0.0], [2.0], [30.0], [-4.0], [1.0]]),
        "n": torch.tensor([1, 0, 1, 2, 1, 1]),
        "base": torch.tensor([1, 0, 1, 1, 1, 1]).float(),
        "score": torch.tensor([1, 0, 1, 1, 1, 1]).float(),
        "first": torch.tensor(
            [[1, 2, 3, 0], [10, 0, 0, 0], [1, 2, 3, 0], [4, 1, 1, 0], [2] * 4, [3] * 4]
        ),
        "key": torch.tensor([5, 5, 5, 5, 1, 1]),
        "y": torch.tensor([0.3, 0, 0.1, 2, 0.0, 0.1]),
        "reply": torch.tensor([0.1, 0.2, 0.3, torch.nan, 0.6, 0.0]),
    }


class ForkValueTest(unittest.TestCase):
    def setUp(self):
        self.data = sample()
        self.panel = Panel(self.data, torch.ones(1))

    def test_parent_mistakes_ignore_unverified_and_cap_outliers(self):
        obj = Objective(self.panel, "reply")
        weights, measured = obj.mistake_weights(torch.nn.Identity())
        self.assertEqual(measured["positive"], 2)
        self.assertAlmostEqual(measured["q75"], 0.5)
        self.assertAlmostEqual(weights.mean().item(), 1.0)
        self.assertLess(float(weights[0]), float(weights[1]))
        self.assertLessEqual(float(weights[1] / weights[0]), 4)
        obj.target.fill_(0.0)
        equal, measured = obj.mistake_weights(torch.nn.Identity())
        self.assertEqual(measured["positive"], 0)
        torch.testing.assert_close(equal, torch.ones_like(equal))

    def test_equal_maps_and_best_continuation_for_chosen_opening(self):
        pred = self.data["x"].flatten()
        result = self.panel.metrics(pred, "reply")
        self.assertEqual(result["labels"], 5)
        self.assertEqual(result["complete"], 1)
        self.assertAlmostEqual(result["plan"]["regret"], 0.4)
        self.assertEqual(result["plan"]["hit"], 0)
        self.assertAlmostEqual(result["opening"]["regret"], 0.3)
        self.assertEqual(result["opening"]["hit"], 0.5)
        self.assertAlmostEqual(selection({"reply": result}, "reply"), 0.35)

    def test_tied_best_openings_and_one_opening_are_uncontested(self):
        self.data["reply"][1] = 0.3
        self.data["first"][5] = self.data["first"][4]
        panel = Panel(self.data, torch.ones(1))
        result = panel.metrics(self.data["x"].flatten(), "reply")
        self.assertEqual(result["plan"]["roots"], 2)
        self.assertEqual(result["opening"]["roots"], 0)
        self.assertIsNone(result["opening"]["regret"])

    def test_score_matches_reranker_with_compact_only_pass(self):
        pred = torch.tensor([0.2, 9.0, 0.1, 0.0, 0.0, 0.0])
        self.assertEqual(self.panel.scores(pred)[1].item(), 0)
        self.data["score"][2] += 0.5
        self.assertAlmostEqual(self.panel.scores(pred)[2].item(), 0.6)
        self.assertEqual(float(self.panel.x.max()), 8)

    def test_shift_invariant_reply_and_masked_gradient(self):
        before = Objective(self.panel, "reply")
        self.data["reply"][:4] += 10
        self.data["reply"][4:] -= 7
        after = Objective(self.panel, "reply")
        pred = torch.zeros_like(before.target).requires_grad_()
        loss = before.loss(pred, before.rows)
        torch.testing.assert_close(loss, after.loss(pred, after.rows))
        loss.sum().backward()
        self.assertTrue(pred.grad.isfinite().all())
        self.assertEqual(pred.grad[0, 1].item(), 0)
        self.assertEqual(pred.grad[0, 3].item(), 0)
        self.assertEqual(pred.grad[1, 3].item(), 0)

    def test_reject_map_overlap_bad_keys_or_missing_preferences(self):
        with self.assertRaises(ValueError):
            check_split({"fit_maps": [5, 6]}, [3], [6])
        with self.assertRaises(ValueError):
            check_split({}, [3], [3])
        self.data["key"][0] = 4
        with self.assertRaises(ValueError):
            Panel(self.data, torch.ones(1))
        self.data["key"][0] = 5
        self.data["reply"].fill_(torch.nan)
        with self.assertRaises(ValueError):
            Objective(Panel(self.data, torch.ones(1)), "reply")

    def test_map_resampling_uses_paired_gaps(self):
        baseline = {"reply": {4: 0.1, 5: 0.6}}
        after = {"reply": {5: 0.4, 4: 0.1}}
        change = paired(baseline, after)["reply"]
        self.assertAlmostEqual(change["delta"], -0.1)
        self.assertAlmostEqual(change["ci95"][0], -0.2)
        self.assertAlmostEqual(change["ci95"][1], 0)
        with self.assertRaises(ValueError):
            paired(baseline, {"reply": {1: 0.1}})

    def test_halving_uses_frozen_opening_reference_and_common_cap(self):
        moves = [((2, i, 0, 0), (10, 121, 121, 192)) for i in range(4)]
        row = {
            "id": [3, 1, 1, 0],
            "lines": [
                {"path": p, "key": 1, "real": {"used": 2, "key": 1, "value": i}}
                for i, p in enumerate(moves)
            ],
        }
        forecasts = {"original": [3, 1, 2, 0], "trained": [0, 1, 2, 3]}
        record = compare(row, forecasts)
        self.assertTrue(record["decisive"])
        self.assertEqual(record["budget"], 4)
        for arm in METHODS:
            trial = record["arms"]["trained"][arm]
            self.assertTrue(trial["own_opening"])
            self.assertFalse(trial["original_opening"])
            self.assertTrue(trial["engine_opening"])
            self.assertEqual(trial["edges"], record["budget"])
        row["lines"][-1]["real"]["value"] = -4
        edited = compare(row, forecasts)
        self.assertFalse(edited["arms"]["trained"]["full"]["engine_winner"])
        self.assertEqual(stats([edited])["arms"]["trained"]["full"]["regret"], 6)
        for arm in METHODS:
            self.assertEqual(
                record["arms"]["trained"][arm]["plan"],
                edited["arms"]["trained"][arm]["plan"],
            )

    def test_frozen_parent_remains_available_after_stall(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train, valid, parent = (
                root / "train.pt",
                root / "valid.pt",
                root / "parent.pt",
            )
            torch.save(sample(4), train)
            torch.save(sample(6), valid)
            with self.assertRaises(ValueError):
                combine([train, train])
            model = regressor(1)
            torch.save(
                {
                    "source": "long1",
                    "scale": torch.ones(1),
                    "model": model.state_dict(),
                },
                parent,
            )
            args = Namespace(
                train=[train],
                valid=[valid],
                parent=parent,
                target="reply",
                batch=4,
                seed=1,
                lr=1e-14,
                patience=1,
                epochs=2,
                output=root,
            )
            fit(args)
            restored, state = readout(root / "readout.pt")
            self.assertEqual(state["fit_maps"], [4, 5])
            self.assertEqual(state["row"]["epoch"], 0)
            self.assertEqual(
                json.loads((root / "summary.json").read_text())["last_epoch"], 1
            )
            torch.testing.assert_close(model(self.panel.x), restored(self.panel.x))


if __name__ == "__main__":
    unittest.main()
