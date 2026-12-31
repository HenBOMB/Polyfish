import unittest

try:
    import torch
except ImportError as err:
    raise unittest.SkipTest("requires PyTorch") from err

from recursive_local import FIELDS, Local, battle_edits, fit_rules
from recursive_feedback import encode, segments
from recursive_balances import Balances


class Outcomes(torch.nn.Module):
    def forward(self, x, hp):
        return torch.eye(4), torch.tensor([[.4, .3], [0., .2], [.7, 0.], [.9, 0.]])


class HourChecks(unittest.TestCase):
    def test_outcome_survivors_and_advance(self):
        old = torch.zeros(4, 2, FIELDS)
        old[:, :, 2] = torch.tensor([3, 10])
        old[:, :, 3] = torch.tensor([1, 2])
        old[:, :, 7] = 1.
        old[:, 0, 8] = 1.
        code = torch.tensor([[1, 1, 2, 192]] * 4)
        new = torch.zeros_like(old)
        battle_edits(Outcomes(), old, code, new)
        self.assertEqual(new[:, :, 2].tolist(), [[3, 10], [0, 10], [3, 0], [0, 3]])
        self.assertEqual(new[:, :, 3].tolist(), [[1, 2], [0, 2], [1, 0], [0, 1]])
        torch.testing.assert_close(new[:, :, 7], torch.tensor([[.4, .3], [0., .2], [.7, 0.], [0., .9]]))
        self.assertEqual(new[:, :, 8].tolist(), [[1, 0], [0, 0], [1, 0], [0, 1]])

    def test_inferred_step_and_unknown_action(self):
        code = torch.tensor([[2, 1, 2, 192], [2, 4, 7, 192]])
        before = torch.zeros(2, 2, FIELDS)
        before[:, 0, 2] = torch.tensor([2., 6.])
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
        balances = Balances(dict(balances=[[8, 123, -5, 0]], toggle=[[8, 123, 2]],
                                 income=[[8, 123, 0, 0, 0]], research=[[123, 2, 1, -6, -4]]))
        economy = torch.tensor([[.5, .15, .2, .05]] * 2)
        tech = torch.zeros(2, balances.toggle.shape[-1], dtype=torch.bool)
        tech[1, 1] = True
        board = torch.zeros(2, 121, FIELDS+1)
        board[:, :2, 4] = 1
        board[:, 0, 3] = 1
        code = torch.tensor([[8, 121, 121, 123]] * 2)
        new, learned = balances.advance(economy, tech, code, board)
        torch.testing.assert_close(new[:, 0] * 30, torch.tensor([9., 11.]))
        torch.testing.assert_close(new[:, 1:], economy[:, 1:])
        self.assertTrue(learned[:, 2].all())
        self.assertFalse(tech[:, 2].any())
        self.assertTrue((economy[:, 0] == .5).all())
