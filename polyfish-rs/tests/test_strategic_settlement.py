import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("the settlement experiment requires PyTorch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_settlement_value import signal_masks
from strategic_settlement import (
    BOARD, FIELDS, MAP, META, NODE, NODES, OBS, TOKEN, TRIBES, SettlementCritic,
    anchors, pool, public_tribes, tokens,
)
from strategic_site_features import features


class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.packed = torch.zeros((1, OBS + NODE * NODES + BOARD))
        self.raw = self.packed[:, :MAP].reshape(1, 70, BOARD)
        self.raw[:, 38] = 1
        self.raw[:, 30:32, 24] = 1
        self.raw[:, 12, 24] = 1
        self.raw[:, 32, 24] = .2
        self.raw[:, 34, 24] = 1
        self.raw[:, 43, 60] = 1
        self.caps = anchors(self.packed)
        self.table = torch.zeros((11, 5))
        self.probe = {"weight": torch.zeros(8), "bias": torch.tensor(0.)}
        self.tribes = torch.tensor([[TRIBES.index("Bardur"), TRIBES.index("XinXi")]])

    def extract(self):
        _, old = features(self.packed, self.table)
        return tokens(self.packed, self.caps, self.tribes, torch.tensor([8]), old, self.probe)[0]

    def village(self, side=0):
        row = self.extract()[1, len(META):].reshape(2, -1)
        return dict(zip(FIELDS, row[side].tolist(), strict=True))

    def test_fog_and_private_enemy_tech_do_not_change_features_or_scores(self):
        self.raw[:, 38, 59] = 0
        original = self.extract()
        self.raw[:, :38, 59] = 1
        self.raw[:, 43:, 59] = 1
        self.packed[0, OBS:OBS+6] = torch.tensor([3, -1, 121, 23, 0, 1])
        changed = self.extract()
        torch.testing.assert_close(original, changed)
        model = SettlementCritic(True)
        torch.nn.init.ones_(model.extra.weight)
        base = torch.ones(1, 42)
        torch.testing.assert_close(model(torch.cat((base, original.reshape(1, -1)), 1)),
                                   model(torch.cat((base, changed.reshape(1, -1)), 1)))

    def test_visible_forest_and_metal_depend_on_eligibility_and_technology(self):
        self.raw[:, 5, [59, 61, 71, 72]] = 1
        self.raw[:, 12, 61] = -1
        self.raw[:, 61, 71] = 1  # Already developed, structure code 8.
        self.raw[:, 4, 49] = 1
        self.raw[:, 20, 49] = 1
        self.assertEqual(self.village()["forest"], 2)
        self.assertEqual(self.village()["ready_forest"], 0)
        self.assertEqual(self.village(1)["mineral_prospect"], 1)
        self.assertEqual(self.village(1)["ready_metal"], 0)
        self.packed[0, OBS:OBS+6] = torch.tensor([3, 1, 121, 16, 0, 1])
        self.assertEqual(self.village()["ready_forest"], 2)
        self.assertEqual(self.village(1)["ready_forest"], 0)
        self.raw[:, 12, 71] = -1
        self.assertEqual(self.village(1)["ready_forest"], 2)
        self.tribes[0, 1] = TRIBES.index("Vengir")
        self.assertEqual(self.village(1)["forge_access"], 1)

    def test_capital_does_not_move_at_capture(self):
        self.assertFalse(self.village()["rival_capital_known"])
        self.raw[:, 31, 24] = -1
        self.raw[:, 12, 24] = -1
        self.assertFalse(self.village()["rival_capital_known"])
        self.assertEqual(self.village()["capital_access"], .25)
        self.raw[:, 30, 96] = 1
        self.raw[:, 31, 96] = -1
        self.raw[:, 34, 96] = 1
        self.assertTrue(self.village()["rival_capital_known"])
        self.assertEqual(self.village(1)["capital_access"], .25)

    def test_denial_mask_only_removes_explicit_rival_exposure(self):
        meta = torch.tensor([[1., 0., 0., .25, .1, .5]])
        values = torch.tensor([[4., 10.]])
        self.assertEqual(pool(meta, values, True).tolist(), [4, 0, 1, 2.5, 0, 0, 5, 0])
        self.assertEqual(pool(meta, values, False).tolist(), [4, 0, 1, 0, 0, 0, 0, 0])
        flip = torch.tensor([[0., 1., 0., 0., .5, .1]])
        self.assertEqual(pool(flip, values.flip(-1), True).tolist(), [0, 4, 0, 0, 0, 0, 0, 5])

    def test_site_padding_and_order_are_ignored(self):
        model = SettlementCritic(True)
        torch.nn.init.ones_(model.extra.weight)
        base = torch.ones(1, 42)
        rows = self.extract()
        padded = torch.cat((rows.flip(0), torch.zeros(3, TOKEN)))
        torch.testing.assert_close(model(torch.cat((base, rows.reshape(1, -1)), 1)),
                                   model(torch.cat((base, padded.reshape(1, -1)), 1)))

    def test_seat_mapping_must_agree_with_observation(self):
        self.packed[:, MAP+5] = 1
        games = {8: {"tribe1": "XinXi", "tribe2": "Bardur"}}
        self.assertEqual(public_tribes([{"seed": 8, "seat": 2}], games, self.packed).tolist(), [[4, 13]])
        with self.assertRaises(ValueError):
            public_tribes([{"seed": 8, "seat": 1}], games, self.packed)

    def test_neutral_swap_requires_the_same_pair_to_be_live_and_differ_in_result(self):
        neutral = torch.tensor([[True, True]]).expand(3, -1)
        ours = torch.tensor([[[True, False], [False, True], [False, False]]]).expand(3, -1, -1)
        outcomes = torch.tensor([[0, 1, 0], [0, 0, 1], [0, 1, 0]])
        live = torch.tensor([[True, True, True], [True, True, True], [False, True, True]])
        masks = signal_masks(neutral, ~neutral, ours, torch.zeros_like(ours), outcomes, live)
        self.assertEqual(masks["different_known_neutrals"].tolist(), [True, False, False])
        self.assertFalse(masks["opposite_control_of_known_neutral"].any())
