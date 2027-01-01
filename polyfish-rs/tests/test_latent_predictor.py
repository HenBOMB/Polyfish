"""Transitions, rollout alignment and gradients."""

import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import unittest
from importlib.util import find_spec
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
