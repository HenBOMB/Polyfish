import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np
import torch

from recursive_data import cutoff
from recursive_fit import unroll
from recursive_unit_rule_fit import CLEAR, COPY_SOURCE, DECODE, KEEP, ROLES, update
from world_pilot_bottom_up import Readout
from world_pilot_fast_experiment import SpatialRoutes, predict, prepare, training_loss
from world_pilot_graph import PACKED, VISIBILITY
from world_pilot_graph_input import make_model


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

    def test_unit_memory_moves_a_previous_prediction_and_preserves_unrelated_tiles(self):
        def board():
            return SimpleNamespace(
                categories=[torch.zeros(1, 11, 11, dtype=torch.long) for _ in range(4)],
                hp=torch.zeros(1, 11, 11),
                flags=torch.ones(1, 4, 11, 11),
            )

        old, new = board(), board()
        old.categories[2][0, 0, 3] = 8
        old.categories[3][0, 0, 3] = 1
        old.hp[0, 0, 3] = 0.75
        new.categories[2][0, 2, 1] = 12
        rule = torch.full((3, len(ROLES)), DECODE)
        rule[2, :3] = torch.tensor([KEEP, CLEAR, COPY_SOURCE])
        apply = update(rule.flatten())
        apply(old, new, self.action)
        self.assertEqual(int(new.categories[2].sum()), 8)
        self.assertEqual(int(new.categories[2][0, 0, 4]), 8)
        self.assertEqual(int(new.categories[3][0, 0, 4]), 1)
        self.assertEqual(float(new.hp[0, 0, 4]), 0.75)
        self.assertEqual(float(new.hp[0, 0, 3]), 0.0)
        self.assertEqual(float(old.hp[0, 0, 3]), 0.75)

        old.flags[:, 3] = 0
        new.hp[0, 0, 4] = 0.5
        apply(old, new, self.action)
        self.assertEqual(float(new.hp[0, 0, 4]), 0.5)
