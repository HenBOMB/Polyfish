"""Forecast targets keep known effects and defer newly disclosed information."""

import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np
import torch

from world_pilot_fast_experiment import CAPTURE, RESEARCH, RESOURCE_FIELD, RUIN_PLANE, STEP, Observed, Panel
from world_pilot_bottom_up import Root
from world_pilot_city_head import CITY_FIELD
from world_pilot_graph import BOARD, MAP, PACKED, TECH_BEGIN, VISIBILITY
from world_pilot_settlements import SettlementTransition, encode_settlements
from world_pilot_units import ADVANCE, ATTACKER_LOST, DEFENDER_LOST, STAY, encode_units, resolve_units


class ProbeEncoder:
    def encode_packed(self, x):
        h = x[:, :MAP].reshape(-1, 70, 11, 11)
        return h, x[:, :4], None


class SettlementForecastTest(unittest.TestCase):
    def test_ownership_updates_only_have_tokens_at_known_settlements(self):
        categories = tuple(torch.zeros((1, 11, 11), dtype=torch.long) for _ in range(6))
        categories[1][0, 1, 1] = categories[1][0, 1, 2] = 2
        categories[CITY_FIELD][0, 2, 2] = 2
        flags = torch.ones((1, 4, 11, 11))
        flags[0, 3, 1, 2] = 0
        state = encode_settlements(Observed(categories, flags, None, None, None))
        self.assertEqual(state.tile_ids.tolist(), [12, 24])
        transition = SettlementTransition()
        with torch.no_grad():
            transition.update[-1].bias[1] = 10.
        h = torch.zeros((1, 32, 11, 11))
        predicted = transition(state, h, h, torch.tensor([[CAPTURE, 12, BOARD, 192]]))
        owners = predicted.decode().flatten()
        self.assertEqual(owners.nonzero().flatten().tolist(), [12, 24])
        self.assertEqual(owners[12].item(), 1)


class UnitForecastTest(unittest.TestCase):
    def test_combat_preserves_identity_and_moves_health_with_the_unit(self):
        categories = tuple(torch.zeros((4, 11, 11), dtype=torch.long) for _ in range(6))
        categories[2][:, 1, 1:3] = torch.tensor([3, 2])
        categories[3][:, 1, 1:3] = torch.tensor([1, 2])
        flags = torch.ones((4, 4, 11, 11))
        hp = torch.ones((4, 11, 11))
        starting = encode_units(Observed(categories, flags, hp, None, None))
        end = resolve_units(starting, torch.tensor([[12, 13]] * 4),
                            torch.tensor([STAY, ATTACKER_LOST, DEFENDER_LOST, ADVANCE]),
                            torch.tensor([[.3, .6]] * 4))
        kind, owner, health = end.decode()
        self.assertEqual(kind[:, 1, 1:3].tolist(), [[3, 2], [0, 2], [3, 0], [0, 3]])
        self.assertEqual(owner[:, 1, 1:3].tolist(), [[1, 2], [0, 2], [1, 0], [0, 1]])
        torch.testing.assert_close(health[:, 1, 1:3], torch.tensor([[.3, .6], [0, .6], [.3, 0], [0, .3]]))


class RuinForecastTest(unittest.TestCase):
    def test_reward_labels_are_replaced_from_the_starting_observation(self):
        def frame(stars):
            return (np.zeros(PACKED, dtype=np.float16),
                    np.asarray([stars / 30, .25, .2, .15], dtype=np.float32),
                    np.zeros(BOARD, dtype=bool))

        tile, village = 12, 13
        start = frame(3)
        start[0][VISIBILITY * BOARD:(VISIBILITY + 1) * BOARD] = 1
        start[0][RUIN_PLANE * BOARD + tile] = 1
        start[0][58 * BOARD + tile] = start[0][59 * BOARD + tile] = 1
        start[0][59 * BOARD + village] = 1
        start[0][64 * BOARD + tile] = 1

        moves = [(CAPTURE, tile, BOARD, 192), (CAPTURE, village, BOARD, 192), (STEP, tile, village, 192)]
        rewarded = Root(7, start, moves, [frame(13), frame(3), frame(4)])
        no_stars = Root(8, start, moves, [frame(3), frame(3), frame(4)])
        panel = Panel(ProbeEncoder(), [rewarded, no_stars], "cpu", paired=True, cache_ruins=True)
        self.assertEqual(panel.ruin_mask.tolist(), [True, False, False, True, False, False])
        panel.consume_ruins()

        self.assertTrue(torch.equal(panel.after.economy[0], panel.before.economy[0]))
        self.assertTrue(torch.equal(panel.after.economy[0], panel.after.economy[3]))
        expected = panel.start[0][0].clone()
        expected[[RUIN_PLANE, 58, 59, 60, 61, 62, 63], tile // 11, tile % 11] = 0
        self.assertTrue(torch.equal(panel.end[0][0], expected))
        self.assertTrue(torch.equal(panel.end[0][0], panel.end[0][3]))
        self.assertTrue(torch.equal(panel.after.economy[2], torch.tensor(frame(4)[1])))
        self.assertEqual(start[0][RUIN_PLANE * BOARD + tile], 1)

    def test_research_defers_visible_resources_and_keeps_cost_and_tech(self):
        def frame(stars):
            return (np.zeros(PACKED, dtype=np.float16),
                    np.asarray([stars / 30, .25, .2, .15], dtype=np.float32),
                    np.zeros(BOARD, dtype=bool))

        known, hidden = 22, 25
        before, after, other = frame(10), frame(5), frame(10)
        before[0][16 * BOARD + known] = after[0][16 * BOARD + known] = 1
        after[0][17 * BOARD + hidden] = other[0][17 * BOARD + hidden] = 1
        after[0][TECH_BEGIN] = 1
        codes = [(RESEARCH, BOARD, BOARD, 112), (STEP, 0, 1, 192)]
        panel = Panel(ProbeEncoder(), [Root(7, before, codes, [after, other])], "cpu",
                      paired=True, cache_research=True)
        panel.defer_research_resources()

        self.assertTrue(torch.equal(panel.after.categories[RESOURCE_FIELD][0],
                                    panel.before.categories[RESOURCE_FIELD][0]))
        self.assertEqual(panel.after.categories[RESOURCE_FIELD][1].flatten()[hidden].item(), 2)
        self.assertTrue(torch.equal(panel.after.economy[0], torch.tensor(after[1])))
        self.assertEqual(panel.after.tech[0, 0].item(), 1)
        self.assertEqual(panel.end[0][0, 17].flatten()[hidden].item(), 0)
        self.assertEqual(after[0][17 * BOARD + hidden], 1)
