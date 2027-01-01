"""Transitions, rollout alignment and gradients."""

import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from types import SimpleNamespace

import numpy as np
import torch

from latent_search.data import cutoff
from latent_search.graph import PACKED, VISIBILITY, make_model
from latent_search.observations import (
    Readout,
    SpatialRoutes,
    predict,
    prepare,
    training_loss,
)
from latent_search.training import segments
from latent_search.transitions import (
    FIELDS,
    Balances,
    Local,
    battle_edits,
    encode,
    fit_rules,
)


class GoalPrediction(unittest.TestCase):
    def test_transfer_requires_compatible_producer_and_fresh_map_keys(self):
        from latent_search.goals import panels, transfer_maps

        old = dict(count=8, seed=123, sha="before", config={"might": True})
        new = dict(old, seed=124, sha="after")
        entries = {"train": next(panels(8, 124))[2]}
        with self.assertRaisesRegex(ValueError, "compatibility"):
            transfer_maps(old, new, entries, set(), None)
        prior = set()
        transfer_maps(old, new, entries, prior, "before")
        self.assertEqual(len(prior), 8)
        with self.assertRaisesRegex(ValueError, "overlap"):
            transfer_maps(old, new, {"test": next(panels(8, 123))[2]}, set(), "before")

    def test_unit_and_city_share_one_visibility_event_for_effects(self):
        from latent_search.goals import WIDTHS, position_features

        maps = torch.zeros(1, sum(WIDTHS), 1, 1)
        maps[:, sum(WIDTHS[:3]) + 1] = 30
        maps[:, sum(WIDTHS[:4]) + 2] = 30
        args = maps, torch.zeros(1, 4), torch.zeros(1, 8), torch.zeros(1, 77, 1, 1)
        self.assertAlmostEqual(position_features(*args)[0, 5].item(), 0.25)
        self.assertAlmostEqual(position_features(*args, effects=True)[0, 5].item(), 0.5)

    def test_effect_loss_ignores_shared_offsets_and_hidden_occupants(self):
        from latent_search.goals import effect_errors

        b = dict(
            target=torch.zeros(4, 8, 1, 2), spatial=torch.zeros(4, 123, 1, 2),
            end_eco=torch.zeros(4, 4), end_tech=torch.zeros(4, 2), slot=torch.tensor([0, 1, 0, 1]),
        )
        b["target"][:, 7, 0, 0] = 1
        b["target"][1, 3, 0, 1] = 2
        b["target"][3, 3, 0, 0] = 1
        b["end_eco"][1, :2] = torch.tensor([5 / 30, 1 / 20])
        features = torch.zeros(4, 21)
        features[:2, 0] = 2
        features[1, 16:18] = b["end_eco"][1, :2]
        features[3, 0] = 1
        err, truth = effect_errors(features, b)
        self.assertEqual(err.abs().sum().item(), 0)
        self.assertEqual(truth[1, -3:].tolist(), [1, 1, 0])
        self.assertEqual(truth[3, 0].item(), 1)
        features[1, 1] = 2
        err, _ = effect_errors(features.requires_grad_(), b)
        err.square().sum().backward()
        self.assertEqual(features.grad[:, 1].tolist(), [-4, 4, 0, 0])

    def test_action_supervision_includes_the_whole_turn(self):
        from latent_search.goals import action_targets

        moves = [[2, 1, 7, 192], [1, 7, 8, 192], [5, 9, 121, 71], [8, 121, 121, 89]]
        targets = action_targets([dict(moves=moves + [[10, 121, 121, 192]]), dict(moves=moves)])
        for field in targets.values():
            torch.testing.assert_close(field[0], field[1])
        sites = targets["sites"][0].flatten(1)
        self.assertEqual(sites.nonzero().tolist(), [[0, 7], [1, 1], [4, 9], [9, 8], [10, 7]])
        self.assertEqual(targets["kinds"][0].nonzero().flatten().tolist(), [0, 1, 4, 7, 80, 98])
        with self.assertRaisesRegex(ValueError, "invalid action"):
            action_targets([dict(moves=[[2, 123, 4, 192]])])

    def test_action_training_shares_the_trunk_without_changing_inference(self):
        from latent_search.goals import ActionHead, GoalPredictor, action_loss, action_targets, forecast
        from latent_search.graph import TECHS

        model = GoalPredictor().eval()
        actor = ActionHead()
        b = action_targets([dict(moves=[[2, 4, 3, 192]])])
        b["spatial"] = torch.randn(1, 123, 11, 11)
        b["global"] = torch.randn(1, 256 + 4 + TECHS + 128)
        b["bias"] = torch.zeros(1, model.tiles.out_channels, 11, 11)
        forecasts, actions = forecast(model, b, actor)
        torch.testing.assert_close(forecasts, forecast(model, b))
        loss = action_loss(actions, b)
        loss.backward()
        for param in (model.local.weight, actor.sites[0].weight, actor.kinds.weight):
            self.assertGreater(float(param.grad.abs().sum()), 0)
        self.assertIsNone(model.tiles.weight.grad)
        GoalPredictor().load_state_dict(model.state_dict(), strict=True)

    def test_paired_f1_penalizes_invented_differences(self):
        from latent_search.goals import layout

        target = torch.zeros((3, 8, 1, 2), dtype=torch.uint8)
        target[:, 7] = 1
        target[1, 2:4, 0, 0] = 1
        data = dict(base=target.clone(), target=target, slot=torch.arange(3))
        self.assertEqual(layout(data, target)["paired_f1"], 1.0)
        pred = target.clone()
        pred[2, 2:4, 0, 1] = 1
        self.assertAlmostEqual(layout(data, pred)["paired_f1"], 2 / 3)
        pred[0, 2:4, 0, 0] = 2
        self.assertEqual(layout(data, pred)["paired_f1"], 0)

    def test_export_uses_selected_training_objective(self):
        from unittest.mock import patch
        from latent_search.goals import evaluate_checkpoint

        with patch("latent_search.goals.evaluate") as evaluate:
            evaluate_checkpoint(dict(contrast=0.25, include_routes=True), None, {}, "cpu")
            evaluate.assert_called_once_with(None, {}, "cpu", 0.25, True)
            evaluate_checkpoint({}, None, {}, "cpu")
            evaluate.assert_called_with(None, {}, "cpu", 0.0, False)

    def test_paired_loss_needs_shared_visibility_and_trains_both_plans(self):
        from latent_search.goals import WIDTHS, contrast_loss

        logits = torch.zeros(3, sum(WIDTHS), 1, 2, requires_grad=True)
        cells = torch.zeros(3, 8, 1, 2, dtype=torch.long)
        cells[:, 7] = 1
        cells[1, 2] = 3
        cells[0, 7, 0, 1] = 0
        ref = torch.tensor([0, 0, 2])
        contrast_loss(logits, cells, ref).backward()
        self.assertTrue((logits.grad[:2, :, 0, 0].abs().sum(1) > 0).all())
        self.assertEqual(float(logits.grad[:, :, 0, 1].abs().sum()), 0)
        self.assertEqual(float(logits.grad[2].abs().sum()), 0)
        same = cells[ref]
        self.assertEqual(float(contrast_loss(logits.detach(), same, ref)), 0)
        self.assertGreater(float(contrast_loss(logits.detach(), same, ref, cells)), 0)

    def test_regret_head_uses_sibling_pairs_and_ignores_root_offsets(self):
        from latent_search.goals import fit_value

        data = dict(slot=torch.tensor([0, 1, 2, 0, 1]), result=torch.tensor([0., -1., 1., 1., 1.]))
        features = torch.tensor([[0.], [-1.], [1.], [10.], [11.]])
        coef = fit_value(features, data, regret=True)
        self.assertGreater(coef.item(), fit_value(features, data).item())
        features[3:] -= 50
        torch.testing.assert_close(coef, fit_value(features, data, regret=True))
        data["result"].zero_()
        self.assertEqual(fit_value(features, data, regret=True).item(), 0.)

    def test_collection_must_be_complete_and_consistent(self):
        import gzip
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from latent_search.goals import collection, load, panels, save_json

        with TemporaryDirectory() as folder:
            path = Path(folder)
            info = dict(seed=123, count=8, config={"might": True}, sha="version")
            with self.assertRaisesRegex(ValueError, "missing completed"):
                collection(path)
            save_json(path / "collection.json", info)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                collection(path)
            for split, i, entries in panels(8, 123):
                with gzip.open(path / f"{split}_{i:03d}.json.gz", "wt") as f:
                    json.dump(
                        dict(entries=entries, split=split, roots=[], config=info["config"], sha="other"), f
                    )
            with self.assertRaisesRegex(ValueError, "collector"):
                load(path, "test", None)

    def test_selector_artifact_replays_the_position_score(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from latent_search.goals import save_scores, selection

        data = dict(slot=torch.tensor([0, 1]), result=torch.tensor([-1.0, 1.0]), seeds=torch.tensor([7, 7]))
        y = dict(features=torch.tensor([[1.0], [2.0]]), score=torch.tensor([1.0, 0.0]))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.pt"
            save_scores(path, y, data, torch.tensor([0.25]), 0.1)
            saved = torch.load(path, weights_only=True)
        replay = selection(saved, saved["selector_scores"], saved["margin"])
        self.assertEqual(replay["better_same_worse"], [1, 0, 0])
        self.assertEqual(selection(saved, saved["head_scores"])["switches"], 0)

    def test_village_features_use_the_packed_village_channel(self):
        from latent_search.goals import WIDTHS, position_features, proposals

        frames = []
        for channel in (43, 54):
            raw = np.zeros(PACKED, dtype=np.float32)
            raw[channel * 121 + 60] = 1
            frames.append((raw, np.zeros(4, np.float32), np.zeros(121, bool)))
        data = proposals(make_model("units256", "own").eval(), frames, [[[]], [[]]])
        logits = torch.zeros(2, sum(WIDTHS), 11, 11)
        logits[:, sum(WIDTHS[:3]) + 1, 5, 5] = 20
        logits[:, -1] = 20
        features = position_features(logits, data["eco"], data["tech"], data["spatial"].float())
        self.assertTrue((features[0, 9:11] > 0.99).all())
        self.assertTrue((features[1, 9:11] == 0).all())
        logits[:, -1] = -100
        logits[1, sum(WIDTHS[:3]) + 2, 5, 5] = 30
        hidden = position_features(logits, data["eco"], data["tech"], data["spatial"].float())
        torch.testing.assert_close(hidden[0], hidden[1])

    def test_forecast_only_reads_root_and_orders(self):
        from latent_search.goals import (
            GoalPredictor,
            batch,
            decode,
            forecast,
            objective,
            proposals,
        )

        raw = np.zeros(PACKED, dtype=np.float32)
        raw[25 * 121 + 3] = 1
        raw[65 * 121 + 3] = 1
        frame = raw, np.zeros(4, np.float32), np.zeros(121, bool)
        encoder = make_model("units256", "own").eval()
        choices = [[(2, 3, 8), (4, 121, 7)], [(2, 3, 4)], []]
        data = proposals(encoder, [frame], [choices])
        self.assertEqual(data["prior"][0, 2:4].flatten(1)[:, 8].tolist(), [2, 1])
        self.assertEqual(data["base"][0, 2].flatten()[3], 2)
        self.assertTrue(data["global"][0, -128 + 7] > 0)
        model = GoalPredictor().eval()

        def predict(index):
            b = batch(data, index, "cpu")
            out = forecast(model, b)
            y = decode(out, b)
            return y, b, out

        y, b, out = predict(torch.arange(3))
        other, _, _ = predict(torch.tensor([2, 0, 1]))
        for field in ("features", "score", "pred"):
            torch.testing.assert_close(y[field], other[field][[1, 2, 0]])
        self.assertTrue(torch.equal(y["pred"][:, 2] == 0, y["pred"][:, 3] == 0))
        b.update(
            target=data["base"],
            end_eco=data["eco"],
            end_tech=data["tech"],
            slot=torch.arange(3),
            result=torch.tensor([0.0, 1.0, -1.0]),
        )
        loss = objective(out, b)[0]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(model.tiles.weight.grad.abs().sum()), 0)

    def test_goal_groups_preserve_the_control_and_count_ties(self):
        from latent_search.goals import check_split, choose_indices, panels, selection

        rows = list(panels(24, 4135087))
        seeds = [row["seed"] for _, _, entries in rows for row in entries]
        self.assertEqual(len(set(seeds)), 24)
        self.assertEqual({split for split, _, _ in rows}, {"train", "val", "test"})
        self.assertEqual({split for split, _, _ in panels(24, 4135090, True)}, {"test"})
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_split(dict(train=[1], validation=[5]), {5, 7})
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_split(dict(train=[1], validation=[5], prior_maps=[7]), {7})
        data = dict(
            slot=torch.tensor([0, 1, 2, 0, 1, 0, 1]),
            result=torch.tensor([-1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0]),
        )
        scores = [0.0, 0.1, 0.4, 0.3, 0.32, 0.0, 0.0]
        result = selection(data, scores, margin=0.05)
        self.assertEqual(result["better_same_worse"], [1, 2, 0])
        self.assertEqual(result["switches"], 1)
        self.assertEqual(result["opportunities"], 2)
        starts, picks = choose_indices([(0, 3), (3, 5), (5, 7)], scores, 0.05)
        self.assertEqual((picks - starts).tolist(), [2, 0, 0])
        self.assertEqual(selection(data, scores)["better_same_worse"], [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "invalid goal scores"):
            selection(data, [float("nan")] * 7)


class Outcomes(torch.nn.Module):
    def forward(self, x, hp):
        return torch.eye(4), torch.tensor([[0.4, 0.3], [0.0, 0.2], [0.7, 0.0], [0.9, 0.0]])


class HourChecks(unittest.TestCase):
    def test_outcome_survivors_and_advance(self):
        old = torch.zeros(4, 2, FIELDS)
        old[:, :, 2] = torch.tensor([3, 10])
        old[:, :, 3] = torch.tensor([1, 2])
        old[:, :, 7] = 1.0
        old[:, 0, 8] = 1.0
        code = torch.tensor([[1, 1, 2, 192]] * 4)
        new = torch.zeros_like(old)
        battle_edits(Outcomes(), old, code, new)
        self.assertEqual(new[:, :, 2].tolist(), [[3, 10], [0, 10], [3, 0], [0, 3]])
        self.assertEqual(new[:, :, 3].tolist(), [[1, 2], [0, 2], [1, 0], [0, 1]])
        torch.testing.assert_close(
            new[:, :, 7], torch.tensor([[0.4, 0.3], [0.0, 0.2], [0.7, 0.0], [0.0, 0.9]])
        )
        self.assertEqual(new[:, :, 8].tolist(), [[1, 0], [0, 0], [1, 0], [0, 1]])

    def test_inferred_step_and_unknown_action(self):
        code = torch.tensor([[2, 1, 2, 192], [2, 4, 7, 192]])
        before = torch.zeros(2, 2, FIELDS)
        before[:, 0, 2] = torch.tensor([2.0, 6.0])
        after = before.flip(1)
        model = Local(fit_rules((code, before, after)))
        root = torch.zeros(1, 121, FIELDS)
        root[0, 3, 2] = 8
        root[0, 4, 2] = 6
        prediction = model(root, torch.tensor([[2, 3, 30, 192]]))
        self.assertEqual(float(prediction[0, 30, 2]), 8)
        self.assertEqual(float(prediction[0, 3, 2]), 0)
        self.assertEqual(float(root[0, 3, 2]), 8)
        self.assertEqual(float(prediction[0, 4, 2]), 6)
        torch.testing.assert_close(model(root, torch.tensor([[8, 121, 121, 80]])), root)
        self.assertEqual(encode(root).shape, (1, 53, 11, 11))

    def test_windows_align_actions_with_predecessor_and_successor(self):
        path = (1, 4, 2, 0, list(range(24)), list(range(23)), list(range(24)))
        parts = list(segments([path]))
        self.assertEqual([len(p[5]) for p in parts], [10, 10, 3])
        for p in parts:
            self.assertEqual(p[4][:-1], p[5])
            self.assertEqual(p[4], p[6])
            self.assertEqual(p[3], p[4][0])

    def test_economy_uses_pre_action_tech_and_preserves_parent(self):
        balances = Balances(
            dict(
                balances=[[8, 123, -5, 0]],
                toggle=[[8, 123, 2]],
                income=[[8, 123, 0, 0, 0]],
                research=[[123, 2, 1, -6, -4]],
            )
        )
        economy = torch.tensor([[0.5, 0.15, 0.2, 0.05]] * 2)
        tech = torch.zeros(2, balances.toggle.shape[-1], dtype=torch.bool)
        tech[1, 1] = True
        board = torch.zeros(2, 121, FIELDS + 1)
        board[:, :2, 4] = 1
        board[:, 0, 3] = 1
        code = torch.tensor([[8, 121, 121, 123]] * 2)
        new, learned = balances.advance(economy, tech, code, board)
        torch.testing.assert_close(new[:, 0] * 30, torch.tensor([9.0, 11.0]))
        torch.testing.assert_close(new[:, 1:], economy[:, 1:])
        self.assertTrue(learned[:, 2].all())
        self.assertFalse(tech[:, 2].any())
        self.assertTrue((economy[:, 0] == 0.5).all())


def unroll(s, h, z, moves):
    hs, zs = [h], [z]
    for code in moves:
        h, z = predict(s.model, s.routes, h, z, code)
        hs.append(h)
        zs.append(z)
    return torch.stack(hs), torch.stack(zs)


class RecursiveChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(720)
        self.s = SimpleNamespace(model=make_model("units256", "own"), routes=SpatialRoutes())
        self.action = torch.tensor([[2, 3, 4, 192]])
        self.frame = (np.zeros(PACKED, dtype=np.float32), np.zeros(4, np.float32), np.zeros(121, bool))

    def test_cut_before_unpredictable(self):
        before = self.frame
        for plane in (VISIBILITY, 16, 25, 31):
            after = tuple(a.copy() for a in before)
            after[0][plane * 121] = -1 if plane in [25, 31] else 1
            self.assertIsNotNone(cutoff(before, after, [2, 0, 1, 192]))
        self.assertIsNone(cutoff(before, before, [2, 0, 1, 192]))
        self.assertIsNotNone(cutoff(before, before, [9, 0, 121, 3]))
        before[0][44 * 121 + 3] = 1
        self.assertEqual(cutoff(before, before, [3, 3, 121, 192]), "ruin")

    def test_one_step_parity_and_gradient_to_root(self):
        s = self.s
        h = torch.randn(1, 32, 11, 11, requires_grad=True)
        z = torch.randn(1, 256, requires_grad=True)
        with torch.no_grad():
            s.routes.message[-1].weight.normal_(std=0.002)
        hs, zs = unroll(s, h, z, [self.action] * 5)
        first_h, first_z = predict(s.model, s.routes, h, z, self.action)
        torch.testing.assert_close(first_h, hs[1])
        torch.testing.assert_close(first_z, zs[1])
        (hs[-1].square().mean() + zs[-1].square().mean()).backward()
        self.assertGreater(h.grad.abs().sum().item(), 0.0)
        self.assertGreater(z.grad.abs().sum().item(), 0.0)

    def test_readouts_propagate_without_updates(self):
        s = self.s
        s.model.requires_grad_(False)
        read = Readout().requires_grad_(False)
        self.frame[0][VISIBILITY * 121 : (VISIBILITY + 1) * 121] = 1
        obs, (h, z) = prepare(s.model, [self.frame], "cpu")
        pred = predict(s.model, s.routes, h, z, self.action)
        ids = torch.tensor([0])
        panel = SimpleNamespace(
            before=obs, after=obs, owners=ids, start=(h, z), end=(h, z), codes=self.action
        )
        loss = training_loss(s.model, read, s.routes, panel, ids, 4.0, True, rolled=pred)
        loss.backward()
        self.assertGreater(s.routes.message[-1].weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for m in (s.model, read) for p in m.parameters()))
