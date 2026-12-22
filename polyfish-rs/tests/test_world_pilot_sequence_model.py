import hashlib
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from safetensors import safe_open

    from world_pilot_latent_proposals import candidate_table
    from world_pilot_sequence_model import (
        END, FOLLOWUPS, PAD, VOCAB, SequenceGenerator, SequenceRefiner, canonicalize,
        load_sequence_checkpoint, save_sequence_checkpoint,
    )


@unittest.skipIf(torch is None, "requires PyTorch")
class SequenceModelTest(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(701)
        self.h = torch.randn(1, 32, 11, 11, requires_grad=True)
        self.z = torch.randn(1, 256, requires_grad=True)
        self.goal = torch.tensor([[2, 121, 12]])
        self.root = torch.tensor([[5, 80, 121, 4]])
        self.context = self.h, self.z, self.goal, self.root

    def test_padding_is_absorbing_and_end_turn_is_kept(self):
        ids = torch.tensor([[1, END, 2, 3], [1, PAD, END, 3], [1, 2, 3, 4], [1, 2, 3, 4]])
        roots = self.root.repeat(4, 1)
        roots[-1] = torch.tensor([10, 121, 121, 192])
        result = canonicalize(ids, roots)
        self.assertEqual(result.tolist(), [[1, END, PAD, PAD], [1, PAD, PAD, PAD],
                                            [1, 2, 3, 4], [PAD] * 4])
        torch.testing.assert_close(canonicalize(result, roots), result)

    def test_parallel_logits_depend_on_unrestricted_root_and_freeze_latents(self):
        model = SequenceGenerator().eval()
        self.assertEqual(model.codes.tolist(), [list(code) for code in candidate_table()[1]])
        roots = self.root.repeat(2, 1)
        roots[1, 3] += 1
        logits = model(self.h.expand(2, -1, -1, -1), self.z.expand(2, -1),
                       self.goal.expand(2, -1), roots)
        self.assertEqual(logits.shape, (2, FOLLOWUPS, VOCAB))
        self.assertFalse(torch.allclose(logits[0], logits[1]))
        torch.testing.assert_close(model(*self.context)[0], logits[0])
        logits[0, 0, 0].backward()
        self.assertIsNone(self.h.grad)
        self.assertIsNone(self.z.grad)
        self.assertGreater(model.position.grad[-1].abs().sum().item(), 0)
        self.assertGreater(model.tile.weight.grad.abs().sum().item(), 0)

    def test_refiner_uses_later_draft_positions_and_learns_energy(self):
        model = SequenceRefiner().eval()
        draft = torch.tensor([[4, 2, 0, END]])
        logits, energy = model(*self.context, draft)
        self.assertEqual(logits.shape, (1, FOLLOWUPS, VOCAB))
        self.assertEqual(energy.shape, (1,))
        logits[0, 0, 0].backward(retain_graph=True)
        self.assertGreater(model.draft.weight.grad[END].abs().sum().item(), 0)
        energy.sum().backward()
        self.assertGreater(model.energy.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(self.h.grad)
        self.assertIsNone(self.z.grad)

    def test_checkpoints_bind_the_catalog_backbone_and_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            backbone = "a" * 64
            generator = SequenceGenerator().eval()
            save_sequence_checkpoint(generator, output, backbone)
            parent = hashlib.sha256((output / "generator.safetensors").read_bytes()).hexdigest()
            restored = load_sequence_checkpoint(output / "generator.pt", backbone_digest=backbone)
            torch.testing.assert_close(generator(*self.context), restored(*self.context))
            with self.assertRaisesRegex(ValueError, "backbone"):
                load_sequence_checkpoint(output / "generator.pt", backbone_digest="b" * 64)
            refiner = SequenceRefiner().eval()
            save_sequence_checkpoint(refiner, output, backbone, parent)
            with safe_open(output / "refiner.safetensors", framework="pt") as native:
                self.assertEqual(native.metadata()["generator_sha256"], parent)
                torch.testing.assert_close(native.get_tensor("refiner.codes"), refiner.codes.int())
                for key, value in refiner.state_dict().items():
                    torch.testing.assert_close(native.get_tensor(f"refiner.{key}"), value)
            with self.assertRaisesRegex(ValueError, "generator"):
                load_sequence_checkpoint(output / "refiner.pt", generator_digest="c" * 64)
            saved = torch.load(output / "generator.pt", weights_only=True)
            saved["tactical_codes_sha256"] = "d" * 64
            torch.save(saved, output / "changed.pt")
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                load_sequence_checkpoint(output / "changed.pt")
