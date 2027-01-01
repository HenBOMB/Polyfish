"""Collector losses, graph inputs and seat-aware PPO targets."""

import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np
import torch
from torch.nn import functional as F

from latent_search.corpus import checked_loss_value, grouped_nll, move_batch
from latent_search.graph import BOARD, NODE, OBS, PACKED, make_model
from latent_search.observations import preserve_unchanged_loss
from latent_search.ppo import (
    HEADS,
    WIDTHS,
    Decision,
    Game,
    actor_loss,
    label_game,
    legal_distribution,
)
from latent_search.smoke import parity_error


class InferenceParity(unittest.TestCase):
    def test_checks_unselected_outputs(self):
        self.assertEqual(parity_error([1.0, 0.0], [1.0, 0.001]), 0.001)
        for error in (np.nan, np.inf, 0.1):
            with self.assertRaises(ValueError):
                parity_error([1.0, error], [1.0, 0.0])


class GroupedNllTests(unittest.TestCase):
    def test_sequence_completions_keep_the_real_action_and_equivalent_codes(self):
        frame = (np.zeros(1), np.zeros(4), np.zeros(1, dtype=bool))
        ply = {"chosen": 0, "legal": [[2, 1, 2, 0], [1, 1, 3, 0], [2, 1, 2, 0]], "completion_starts": [0, 1]}
        row = {"states": [frame, frame], "goal": [0, 3, 0], "plies": [ply]}
        old = {**row, "plies": [{"chosen": 0, "legal": ply["legal"]}]}
        short = {**row, "plies": [{"chosen": 0, "legal": ply["legal"][:1]}]}
        batch = move_batch([(row, 0), (old, 0), (short, 0)], "cpu", completion_targets=True)
        torch.testing.assert_close(batch[-2], torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(
            batch[-1], torch.tensor([[True, True, True], [True, False, True], [True, False, False]])
        )
        compact = move_batch([(row, 0), (old, 0), (short, 0)], "cpu", compact_policy=True)[-1]
        torch.testing.assert_close(compact.owners, torch.tensor([0, 0, 0, 1, 1, 1, 2]))
        torch.testing.assert_close(compact.slots, torch.arange(7))
        torch.testing.assert_close(compact.codes, batch[-4][compact.valid])
        torch.testing.assert_close(compact.actual, batch[-4][:, 0])
        torch.testing.assert_close(compact.targets, batch[-1])
        ply["completion_starts"] = [1]
        with self.assertRaisesRegex(ValueError, "teacher indices"):
            move_batch([(row, 0)], "cpu", completion_targets=True)

    def test_scattered_legal_scores_preserve_the_loss_and_gradients(self):
        frame = (np.zeros(1), np.zeros(4), np.zeros(1, dtype=bool))
        row = {"states": [frame, frame], "goal": [0, 3, 0]}
        forced = {**row, "plies": [{"chosen": 0, "legal": [[2, 1, 2, 0]]}]}
        multiple = {**row, "plies": [{"chosen": 1, "legal": [[2, 1, 2, 0], [1, 0, 3, 0], [1, 0, 3, 0]]}]}
        batch = [(forced, 0), (multiple, 0)]
        _, _, _, _, codes, valid, _, targets = move_batch(batch, "cpu", completion_targets=True)
        dense_weight = torch.tensor([0.1, -0.2, 0.5, 1.0], requires_grad=True)
        dense_logits = codes.float() @ dense_weight
        dense_loss = grouped_nll(dense_logits, valid, targets).mean()
        dense_loss.backward()
        for alignment in (0, 8):
            _, _, _, _, compact = move_batch(batch, "cpu", compact_policy=True, policy_alignment=alignment)
            weight = dense_weight.detach().clone().requires_grad_()
            scores = compact.codes.float() @ weight
            scores.retain_grad()
            size = compact.valid.numel()
            scattered = scores.new_zeros(size + alignment).scatter(0, compact.slots, scores)
            loss = grouped_nll(
                scattered[:size].reshape_as(compact.valid), compact.valid, compact.targets
            ).mean()
            torch.testing.assert_close(loss, dense_loss)
            loss.backward()
            torch.testing.assert_close(weight.grad, dense_weight.grad)
            if alignment:
                torch.testing.assert_close(scores.grad[4:], torch.zeros(4))

    def test_extreme_logits_ignore_padding_and_common_offset(self):
        devices = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                logits = torch.tensor(
                    [[-20000.0, -20001.0, 1e7], [0.0, -1.0, -1e7]], device=device, requires_grad=True
                )
                valid = torch.tensor([[True, True, False]] * 2, device=device)
                chosen = torch.tensor([[True, False, False]] * 2, device=device)
                loss = grouped_nll(logits, valid, chosen)
                want = F.softplus(torch.tensor(-1.0, device=device))
                torch.testing.assert_close(loss, want.expand(2))
                loss.sum().backward()
                self.assertTrue(bool((logits.grad[:, 0] < 0).all()))
                self.assertTrue(bool((logits.grad[:, 1] > 0).all()))
                torch.testing.assert_close(logits.grad[:, 2], torch.zeros(2, device=device))
                torch.testing.assert_close(logits.grad.sum(-1), torch.zeros(2, device=device))

    def test_selected_set_and_forced_move(self):
        logits = torch.tensor([[2.0, 0.0, 1.0], [-1e8, 2.0, 3.0]], requires_grad=True)
        valid = torch.tensor([[True, True, True], [True, False, False]])
        selected = torch.tensor([[True, False, True], [True, False, False]])
        loss = grouped_nll(logits, valid, selected)
        expected = F.softplus(-torch.logsumexp(torch.tensor([2.0, 1.0]), dim=0))
        torch.testing.assert_close(loss, torch.stack((expected, torch.zeros(()))))
        loss.sum().backward()
        torch.testing.assert_close(logits.grad[1], torch.zeros(3))

    def test_invalid_losses_and_empty_target_abort_before_update(self):
        for value in (-1.0, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "at update 17"):
                checked_loss_value(torch.tensor(value), 17)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            checked_loss_value(
                grouped_nll(torch.tensor([1.0]), torch.tensor([True]), torch.tensor([False])), 18
            )
        self.assertEqual(checked_loss_value(torch.tensor(0.0), 19), 0.0)


class GraphCompactionTests(unittest.TestCase):
    @torch.no_grad()
    def test_padding_removal_keeps_links_and_unit_tiles(self):
        frames = torch.zeros(2, PACKED)
        nodes = frames[:, OBS : OBS + 4 * NODE].reshape(-1, 4, NODE)
        nodes[:, :, 0] = torch.tensor([1, 1, 2, 3])
        nodes[:, 2, 2] = 45
        nodes[:, 2, 12] = 1
        nodes[:, 3, 13] = 3
        frames[0, 25 * BOARD + 1] = 1
        frames[0, 25 * BOARD + 119] = -1
        frames[0, 64 * BOARD + 1] = 1
        frames[0, 67 * BOARD + 119] = 1

        model = make_model("units256", "own")
        dense = model.encode_packed(frames)
        model.graph_node_limit, model.unit_node_limit = 4, 3
        for layer in model.graph_layers:
            layer.spread_missing_edges = True
        torch.testing.assert_close(model.encode_packed(frames), dense, atol=1e-6, rtol=1e-5)


class PreservationTests(unittest.TestCase):
    def test_preservation_ignores_fog_and_genuine_changes(self):
        before = torch.zeros((3, 3))
        after = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        known = torch.tensor([[True, True, False], [True, True, False], [False, False, False]])
        for include_changed, expected_loss, grad in (
            (False, 2.0, [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            (True, 2.5, [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]]),
        ):
            with self.subTest(include_changed=include_changed):
                loss = torch.tensor(
                    [[2.0, 1.0, 100.0], [100.0, 3.0, 900.0], [800.0, 500.0, 200.0]], requires_grad=True
                )
                penalty = preserve_unchanged_loss(
                    loss, before, after, known, include_changed_moves=include_changed
                )
                penalty.backward()
                self.assertEqual(penalty.item(), expected_loss)
                torch.testing.assert_close(loss.grad, torch.tensor(grad))


def decision(seat, turn, ply, value):
    return Decision(seat, turn, ply, 0, -1.0, value, np.empty((0, 4)), np.empty(0))


class PpoMath(unittest.TestCase):
    def test_advantages_respect_seat_and_elapsed_turns(self):
        rows = [
            decision(1, 0, 0, 0.2),
            decision(1, 0, 1, 0.5),
            decision(2, 0, 2, -0.1),
            decision(2, 1, 3, -0.4),
            decision(1, 2, 4, 0.4),
        ]
        game = Game(1, rows, 1, False, 5, 4, 0, 0, 0)
        label_game(game, 0.5)
        np.testing.assert_allclose([r.outcome for r in rows], [0.55, 0.55, -0.7, -1, 1])
        label_game(game, 1)
        np.testing.assert_allclose([r.outcome for r in rows], [1, 1, -1, -1, 1])

    def test_distribution_excludes_padding_and_gradient_is_directional(self):
        heads = {name: torch.zeros((1, width), requires_grad=True) for name, width in zip(HEADS, WIDTHS)}
        legal = torch.tensor([[[2, 0, 1, 192], [2, 0, 2, 192], [10, 121, 121, 192]]])
        mask = torch.tensor([[True, True, False]])
        logp = legal_distribution(heads, legal, mask)
        torch.testing.assert_close(logp.exp(), torch.tensor([[0.5, 0.5, 0.0]]))
        old = logp[0, :2].detach()
        target = torch.tensor([1.0, -1.0])
        loss, ratio = actor_loss(old, logp[0, :2], target)
        torch.testing.assert_close(ratio, torch.ones(2))
        loss.backward()
        target_grad = heads["target_spatial"].grad[0]
        self.assertLess(target_grad[1].item(), 0)
        self.assertGreater(target_grad[2].item(), 0)
        self.assertEqual(heads["action_type"].grad[0, 10].item(), 0)

    def test_clipping_blocks_steps_past_the_update_bounds(self):
        update = torch.log(torch.tensor([1.5, 0.65])).requires_grad_()
        objective, _ = actor_loss(torch.zeros(2), update, torch.tensor([1.0, -1.0]))
        objective.backward()
        torch.testing.assert_close(update.grad, torch.zeros(2))
