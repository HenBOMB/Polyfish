from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from torch.nn import functional as F

    from world_pilot_latent_proposals import (
        LatentProposalHead, load_proposal_checkpoint, proposal_loss, save_proposal_checkpoint,
    )
    from world_pilot_sequence_ar_control import ARControl
    from world_pilot_sequence_model import END, PAD, VOCAB

    class CountingBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.01))

        def fast_state(self, h, z, moves):
            shift = self.scale * moves[:, 0].float()
            return h + shift[:, None, None, None], z + shift[:, None]


@unittest.skipIf(torch is None, "requires PyTorch")
class ARControlTest(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(803)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.digest = "a" * 64
        self.head = LatentProposalHead().eval()
        self.backbone = CountingBackbone().eval()
        save_proposal_checkpoint(self.head, self.output, self.digest)
        self.control = ARControl(self.backbone, self.output / "proposals.pt", self.digest)
        self.h = torch.randn(2, 32, 11, 11, requires_grad=True)
        self.z = torch.randn(2, 256, requires_grad=True)
        self.goals = torch.tensor([[0, 23, 0], [2, 121, 8]])
        self.roots = torch.tensor([[5, 54, 121, 6], [10, 121, 121, 192]])
        self.targets = torch.tensor([[12, END, PAD, PAD], [PAD] * 4])
        self.legal = torch.full((2, 4, 3), VOCAB)
        self.legal[0, 0] = torch.tensor([12, 3, END])
        self.legal[0, 1] = torch.tensor([END, 53, VOCAB])

    def test_loss_matches_native_proposal_on_teacher_prefixes(self):
        self.control.train()
        self.assertFalse(self.backbone.training)
        self.assertTrue(all(k.startswith("proposal.") for k in self.control.state_dict()))
        joint, availability = self.control(self.h, self.z, self.goals, self.roots,
                                           self.targets, self.legal)
        self.assertEqual(joint.shape, (2, 4, VOCAB))
        self.assertTrue((joint[:, :, PAD] == -1e4).all())
        actual = availability + F.cross_entropy(joint.flatten(0, 1), self.targets.flatten(),
                                                ignore_index=PAD)
        h1, z1 = self.backbone.fast_state(self.h[:1], self.z[:1], self.roots[:1])
        h2, z2 = self.backbone.fast_state(h1, z1, self.head.codes[[12]])
        expected = proposal_loss(self.head, torch.cat((h1, h2)), torch.cat((z1, z2)),
                                 self.goals[:1].repeat(2, 1), self.legal[0, :2].clamp_max(PAD),
                                 self.targets[0, :2, None])
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertIsNone(self.h.grad)
        self.assertIsNone(self.z.grad)
        self.assertIsNone(self.backbone.scale.grad)
        self.assertGreater(self.control.proposal.local.weight.grad.abs().sum().item(), 0)

    def test_rollout_holds_end_turn_and_padding(self):
        h, z = self.control._trajectory(self.h, self.z, self.roots, self.targets)
        for states, initial in ((h, self.h), (z, self.z)):
            torch.testing.assert_close(states[2:4], states[1:2].expand_as(states[2:4]))
            torch.testing.assert_close(states[4:], initial[1:].expand_as(states[4:]))
        _, loss = self.control(self.h, self.z, self.goals, self.roots,
                               self.targets.fill_(PAD), self.legal)
        self.assertEqual(loss.item(), 0)

    def test_control_exports_native_proposal_weights_and_checks_provenance(self):
        with self.assertRaisesRegex(ValueError, "backbone"):
            ARControl(self.backbone, self.output / "proposals.pt", "b" * 64)
        with self.assertRaisesRegex(ValueError, "backbone"):
            self.control.save(self.output / "control", "c" * 64)
        with torch.no_grad():
            self.control.proposal.tile.weight.add_(0.125)
        self.control.save(self.output / "control", self.digest)
        restored = load_proposal_checkpoint(self.output / "control" / "proposals.pt", "cpu")
        self.assertTrue((self.output / "control" / "proposals.safetensors").is_file())
        torch.testing.assert_close(restored.tile.weight, self.control.proposal.tile.weight)
