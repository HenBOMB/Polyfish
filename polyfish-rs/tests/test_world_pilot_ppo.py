import unittest

try:
    import numpy as np
    import torch
except ImportError as error:
    raise unittest.SkipTest("PPO checks require NumPy and PyTorch") from error

from world_pilot_ppo import HEADS, WIDTHS, Decision, Game, actor_loss, label_game, legal_distribution


def decision(seat, turn, ply, value):
    return Decision(seat, turn, ply, 0, -1.0, value, np.empty((0, 4)), np.empty(0))


class PpoMath(unittest.TestCase):
    def test_advantages_respect_seat_and_elapsed_turns(self):
        rows = [decision(1, 0, 0, .2), decision(1, 0, 1, .5), decision(2, 0, 2, -.1),
                decision(2, 1, 3, -.4), decision(1, 2, 4, .4)]
        game = Game(1, rows, 1, False, 5, 4, 0, 0, 0)
        label_game(game, .5)
        np.testing.assert_allclose([r.outcome for r in rows], [.55, .55, -.7, -1, 1])
        label_game(game, 1)
        np.testing.assert_allclose([r.outcome for r in rows], [1, 1, -1, -1, 1])

    def test_distribution_excludes_padding_and_gradient_is_directional(self):
        heads = {name: torch.zeros((1, width), requires_grad=True)
                 for name, width in zip(HEADS, WIDTHS)}
        legal = torch.tensor([[[2, 0, 1, 192], [2, 0, 2, 192], [10, 121, 121, 192]]])
        mask = torch.tensor([[True, True, False]])
        logp = legal_distribution(heads, legal, mask)
        torch.testing.assert_close(logp.exp(), torch.tensor([[.5, .5, 0.]]))
        old = logp[0, :2].detach()
        target = torch.tensor([1., -1.])
        loss, ratio = actor_loss(old, logp[0, :2], target)
        torch.testing.assert_close(ratio, torch.ones(2))
        loss.backward()
        target_grad = heads["target_spatial"].grad[0]
        self.assertLess(target_grad[1].item(), 0)
        self.assertGreater(target_grad[2].item(), 0)
        self.assertEqual(heads["action_type"].grad[0, 10].item(), 0)

    def test_clipping_blocks_steps_past_the_update_bounds(self):
        update = torch.log(torch.tensor([1.5, .65])).requires_grad_()
        objective, _ = actor_loss(torch.zeros(2), update, torch.tensor([1., -1.]))
        objective.backward()
        torch.testing.assert_close(update.grad, torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
