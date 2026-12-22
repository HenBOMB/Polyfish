import sys
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    raise unittest.SkipTest("the settlement audit requires PyTorch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_strategic_sites import ARMS, SiteCritic, probe_observations
from strategic_site_features import BOARD, MAP, SITE, features, summarize_sites


class StrategicSiteTests(unittest.TestCase):
    def setUp(self):
        self.table = torch.zeros((11, 5))
        self.table[3] = torch.tensor([3., 2., 1., 10., 3.])
        self.table[6] = torch.tensor([8., 4., 0., 10., 3.])
        self.table[10] = torch.tensor([10., 5., 4., 40., 1.])
        self.raw = torch.zeros((1, 70, BOARD))
        self.raw[:, 38] = 1
        self.raw[:, 30:32, 60] = 1
        self.raw[:, 32, 60] = .3

    def unit(self, tile, kind, side, health=1.):
        self.raw[:, 25, tile] = side
        self.raw[:, 26, tile] = health
        self.raw[:, 64:, tile] = (kind >> torch.arange(6)) & 1

    def read(self):
        return features(self.raw.reshape(1, MAP), self.table)

    def test_fog_cannot_contribute_material_or_a_settlement(self):
        self.raw[:, 38, 61] = 0
        initial = self.read()
        self.unit(61, 10, -1)
        self.raw[:, 30, 61] = 1
        self.raw[:, 31, 61] = -1
        torch.testing.assert_close(self.read(), initial)

    def test_garrison_and_reinforcements_are_separate(self):
        self.unit(60, 10, -1)
        self.unit(57, 6, 1)
        self.unit(62, 3, 1, .5)
        self.unit(64, 6, 1)
        army, sites = self.read()
        self.assertEqual(army.tolist(), [[17.5, 10., 7.5]])
        city = dict(zip(SITE, sites[0, 60].tolist(), strict=True))
        self.assertEqual(city["garrison"], 0)
        self.assertEqual(city["siege"], 1)
        self.assertEqual(city["relief_during_siege"], 5.)
        self.assertEqual(city["besieger_strength"], 16.)
        self.assertEqual(city["level"], 3.)

    def test_neutral_site_has_distinct_perspective_values(self):
        self.raw[:, 43, [62, 63]] = 1.
        _, sites = self.read()
        neutral = dict(zip(SITE, sites[0, 62].tolist(), strict=True))
        self.assertEqual(neutral["value_us"], 1.)
        self.assertGreater(neutral["value_them"], neutral["value_us"])
        self.assertEqual(neutral["value_neutral"], 3.)
        _, _, risk = summarize_sites(sites, {"weight": torch.zeros(8), "bias": torch.tensor(0.)})
        self.assertEqual(float(risk.sum()), 0.5)
        self.assertEqual(float(risk[0, 62]), 0)

    def test_lost_and_recaptured_counts_as_loss_but_siege_alone_does_not(self):
        start = self.raw.reshape(1, MAP).clone()
        self.unit(60, 10, -1)
        siege = self.raw.reshape(1, MAP).clone()
        self.raw[:, 31, 60] = -1
        taken = self.raw.reshape(1, MAP).clone()
        branches = [[{"packed": board} for board in line] for line in ((start, siege, start), (start, taken, start))]
        with patch("audit_strategic_sites.unpack_frames", side_effect=lambda frames, _: torch.cat(frames)):
            x, y = next(probe_observations(branches, self.table))
        self.assertEqual(y.tolist(), [0., 1.])
        torch.testing.assert_close(x[0], x[1])

    def test_hybrid_ignores_padding_and_site_order(self):
        head = SiteCritic("hybrid")
        torch.nn.init.ones_(head.extra.weight)
        base = torch.ones(1, 38 + len(ARMS["hybrid"]))
        tokens = torch.rand(1, 2, len(SITE) + 1)
        padded = torch.cat((tokens.flip(1), torch.zeros_like(tokens)), 1)
        torch.testing.assert_close(head(torch.cat((base, tokens.flatten(1)), -1)),
                                   head(torch.cat((base, padded.flatten(1)), -1)))
