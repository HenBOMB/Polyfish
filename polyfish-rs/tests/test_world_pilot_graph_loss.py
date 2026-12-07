import unittest
import numpy as np

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("graph loss checks require PyTorch") from error
from torch.nn import functional as F

from world_pilot_fast_experiment import preserve_unchanged_loss
from world_pilot_graph_data import move_batch
from world_pilot_graph_train import checked_loss_value, grouped_nll
from world_pilot_sigreg import SlowObjective


class GroupedNllTests(unittest.TestCase):
    def test_sequence_completions_keep_the_real_action_and_equivalent_codes(self):
        frame = (np.zeros(1), np.zeros(4), np.zeros(1, dtype=bool))
        ply = {"chosen": 0, "legal": [[2, 1, 2, 0], [1, 1, 3, 0], [2, 1, 2, 0]],
               "completion_starts": [0, 1]}
        row = {"states": [frame, frame], "goal": [0, 3, 0], "plies": [ply]}
        old = {**row, "plies": [{"chosen": 0, "legal": ply["legal"]}]}
        short = {**row, "plies": [{"chosen": 0, "legal": ply["legal"][:1]}]}
        batch = move_batch([(row, 0), (old, 0), (short, 0)], "cpu", completion_targets=True)
        torch.testing.assert_close(batch[-2], torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(batch[-1], torch.tensor([
            [True, True, True], [True, False, True], [True, False, False]]))
        ply["completion_starts"] = [1]
        with self.assertRaisesRegex(ValueError, "teacher indices"):
            move_batch([(row, 0)], "cpu", completion_targets=True)

    def test_extreme_logits_ignore_padding_and_common_offset(self):
        devices = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                logits = torch.tensor([[-20000., -20001., 1e7], [0., -1., -1e7]], device=device,
                                      requires_grad=True)
                valid = torch.tensor([[True, True, False]] * 2, device=device)
                chosen = torch.tensor([[True, False, False]] * 2, device=device)
                loss = grouped_nll(logits, valid, chosen)
                want = F.softplus(torch.tensor(-1., device=device))
                torch.testing.assert_close(loss, want.expand(2))
                loss.sum().backward()
                self.assertTrue(bool((logits.grad[:, 0] < 0).all()))
                self.assertTrue(bool((logits.grad[:, 1] > 0).all()))
                torch.testing.assert_close(logits.grad[:, 2], torch.zeros(2, device=device))
                torch.testing.assert_close(logits.grad.sum(-1), torch.zeros(2, device=device))

    def test_selected_set_and_forced_move(self):
        logits = torch.tensor([[2., 0., 1.], [-1e8, 2., 3.]], requires_grad=True)
        valid = torch.tensor([[True, True, True], [True, False, False]])
        selected = torch.tensor([[True, False, True], [True, False, False]])
        loss = grouped_nll(logits, valid, selected)
        expected = F.softplus(-torch.logsumexp(torch.tensor([2., 1.]), dim=0))
        torch.testing.assert_close(loss, torch.stack((expected, torch.zeros(()))))
        loss.sum().backward()
        torch.testing.assert_close(logits.grad[1], torch.zeros(3))

    def test_invalid_losses_and_empty_target_abort_before_update(self):
        for value in (-1.0, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "at update 17"):
                checked_loss_value(torch.tensor(value), 17)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            checked_loss_value(grouped_nll(torch.tensor([1.]), torch.tensor([True]), torch.tensor([False])), 18)
        self.assertEqual(checked_loss_value(torch.tensor(0.0), 19), 0.0)


class SigregTests(unittest.TestCase):
    def test_gaussian_scores_better_than_collapse_and_both_views_receive_gradients(self):
        rng = torch.Generator().manual_seed(11)
        root = torch.randn(128, 32, generator=rng).requires_grad_()
        successor = torch.randn(128, 32, generator=rng).requires_grad_()
        penalty = SlowObjective(False, 1.0, 29, slices=32).penalty(root, successor)
        collapsed = SlowObjective(False, 1.0, 29, slices=32).penalty(
            torch.zeros_like(root), torch.zeros_like(successor))
        self.assertGreater(collapsed.item(), penalty.item())
        penalty.backward()
        for view in (root, successor):
            self.assertTrue(torch.isfinite(view.grad).all())
            self.assertGreater(view.grad.abs().sum().item(), 0)


class PreservationTests(unittest.TestCase):
    def test_preservation_ignores_fog_and_genuine_changes(self):
        before = torch.zeros((3, 3))
        after = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 0., 0.]])
        known = torch.tensor([[True, True, False], [True, True, False], [False, False, False]])
        for include_changed, expected_loss, grad in (
            (False, 2., [[1., 0., 0.], [0., 0., 0.], [0., 0., 0.]]),
            (True, 2.5, [[.5, 0., 0.], [0., .5, 0.], [0., 0., 0.]]),
        ):
            with self.subTest(include_changed=include_changed):
                loss = torch.tensor([[2., 1., 100.], [100., 3., 900.], [800., 500., 200.]], requires_grad=True)
                penalty = preserve_unchanged_loss(loss, before, after, known,
                                                 include_changed_moves=include_changed)
                penalty.backward()
                self.assertEqual(penalty.item(), expected_loss)
                torch.testing.assert_close(loss.grad, torch.tensor(grad))


if __name__ == "__main__":
    unittest.main()
