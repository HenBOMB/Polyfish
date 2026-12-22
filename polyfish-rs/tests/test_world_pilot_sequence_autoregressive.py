from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from safetensors import safe_open

    from world_pilot_sequence_autoregressive import (
        PAD, STOP, AutoregressiveSequence, initialize_autoregressive, load_autoregressive, teacher_tokens,
    )
    from world_pilot_sequence_model import (
        END, FOLLOWUPS, PAD as DATA_PAD, VOCAB, SequenceGenerator, save_sequence_checkpoint,
    )


@unittest.skipIf(torch is None, "requires PyTorch")
class AutoregressiveSequenceTest(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(711)
        self.model = AutoregressiveSequence().eval()
        self.h = torch.randn(2, 32, 11, 11, requires_grad=True)
        self.z = torch.randn(2, 256, requires_grad=True)
        self.goal = torch.tensor([[2, 121, 12], [0, 35, 0]])
        self.root = torch.tensor([[2, 80, 81, 192], [10, 121, 121, 192]])
        self.context = self.h, self.z, self.goal, self.root

    def test_padding_is_distinct_from_the_first_boundary(self):
        target = torch.tensor([[1, END, DATA_PAD, DATA_PAD], [DATA_PAD] * FOLLOWUPS, [DATA_PAD] * FOLLOWUPS])
        roots = self.root[[0, 1, 0]]
        self.assertEqual(teacher_tokens(target, roots).tolist(),
                         [[1, STOP, PAD, PAD], [PAD] * FOLLOWUPS, [STOP, PAD, PAD, PAD]])
        self.assertNotEqual(STOP, PAD)

    def test_each_prediction_depends_only_on_strictly_earlier_tokens(self):
        original = torch.tensor([[2, 4, 5, 6], [PAD] * FOLLOWUPS])
        changed = original.clone()
        changed[0, 1:] = torch.tensor([123, 241, 922])
        logits = self.model(*self.context, original)
        edited = self.model(*self.context, changed)
        self.assertEqual(logits.shape, (2, FOLLOWUPS, VOCAB))
        torch.testing.assert_close(logits[:, :2], edited[:, :2])
        self.assertFalse(torch.allclose(logits[0, 2:], edited[0, 2:]))
        logits[0, 0, 0].backward()
        self.assertIsNone(self.h.grad)
        self.assertIsNone(self.z.grad)
        self.assertGreater(self.model.position.grad[0].abs().sum().item(), 0)
        self.assertEqual(self.model.position.grad[1:].abs().sum().item(), 0)

    def test_rollout_uses_its_own_tokens_and_can_stop_immediately(self):
        with torch.no_grad():
            self.model.stop.bias[0] = 100
            self.model.stop.bias[1] = -100
        decoded, logits = self.model.decode(*self.context)
        self.assertTrue((decoded[0] < END).all())
        self.assertEqual(decoded[1].tolist(), [PAD] * FOLLOWUPS)
        torch.testing.assert_close(logits, self.model(*self.context, decoded), atol=1e-5, rtol=1e-5)
        self.assertEqual(decoded[0].tolist(), logits[0].argmax(dim=-1).tolist())
        with torch.no_grad():
            self.model.stop.bias[1] = 50
        stopped, _ = self.model.decode(*self.context)
        self.assertEqual(stopped.tolist(), [[STOP, PAD, PAD, PAD], [PAD] * FOLLOWUPS])

    def test_warm_start_and_native_export_keep_all_parallel_weights(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            backbone = "a" * 64
            generator = SequenceGenerator()
            save_sequence_checkpoint(generator, output, backbone)
            with self.assertRaisesRegex(ValueError, "backbone"):
                initialize_autoregressive(output / "generator.pt", "b" * 64)
            model = initialize_autoregressive(output / "generator.pt", backbone)
            self.assertEqual(model.state_dict().keys(), generator.state_dict().keys())
            for name, value in generator.state_dict().items():
                torch.testing.assert_close(model.state_dict()[name], value)
            save_sequence_checkpoint(model, output, backbone)
            restored = load_autoregressive(output / "autoregressive.pt", backbone_digest=backbone)
            self.assertEqual(restored.kind, model.kind)
            with safe_open(output / "autoregressive.safetensors", framework="pt") as native:
                self.assertEqual(native.metadata()["kind"], model.kind)
                self.assertEqual(native.metadata()["backbone_sha256"], backbone)
                torch.testing.assert_close(native.get_tensor("autoregressive.codes"), model.codes.int())
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(native.get_tensor(f"autoregressive.{name}"), value)
