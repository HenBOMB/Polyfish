import importlib.util
import unittest
from types import SimpleNamespace

if importlib.util.find_spec("torch") is not None:
    import torch
    from torch.nn import functional as F

    from world_pilot_sequence_data import ACTION_IDS, SENTINEL
    from world_pilot_sequence_model import END, PAD, VOCAB
    from world_pilot_sequence_train import incompatibility_cost, lookup_root_ids


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class SequenceDuplicateStageTests(unittest.TestCase):
    def setUp(self):
        self.root = (2, 1, 2, 192)
        self.root_id = ACTION_IDS[self.root]

    def test_illegal_root_and_followup_repeats_are_ranked_below_verified_actions(self):
        batch = SimpleNamespace(root=torch.tensor([self.root]), target=torch.tensor([[7, 8, PAD, PAD]]),
                                legal=torch.tensor([[[7, SENTINEL], [8, self.root_id],
                                                     [PAD, SENTINEL], [PAD, SENTINEL]]]))
        logits = torch.zeros(1, 4, VOCAB)
        logits[0, 0, self.root_id] = 2
        logits[0, 0, 8] = 30
        logits[0, 1, 7] = 4
        logits[0, 1, 8] = 1
        logits[0, 1, self.root_id] = 20
        logits.requires_grad_()

        loss = incompatibility_cost(logits, batch, torch.tensor([self.root_id]))
        torch.testing.assert_close(loss, F.softplus(torch.tensor([2., 3.])).mean())
        loss.backward()
        self.assertGreater(logits.grad[0, 0, self.root_id], 0)
        self.assertGreater(logits.grad[0, 1, 7], 0)
        self.assertLess(logits.grad[0, 0, 7], 0)
        self.assertLess(logits.grad[0, 1, 8], 0)
        self.assertEqual(logits.grad[0, 0, 8], 0)
        self.assertEqual(logits.grad[0, 1, self.root_id], 0)
        self.assertFalse(logits.grad[..., END:].any())

    def test_legal_repeats_and_actions_after_either_stop_are_exempt(self):
        root_end = (10, 121, 121, 192)
        batch = SimpleNamespace(root=torch.tensor([self.root, self.root, root_end]),
                                target=torch.tensor([[7, 7, END, 9], [7, PAD, 8, 9], [7, 8, 9, PAD]]),
                                legal=torch.tensor([[[7, self.root_id], [7, self.root_id], [END, SENTINEL], [9, SENTINEL]],
                                                    [[7, self.root_id], [PAD, SENTINEL], [8, SENTINEL], [9, SENTINEL]],
                                                    [[7, SENTINEL], [8, SENTINEL], [9, SENTINEL], [PAD, SENTINEL]]]))
        logits = torch.randn(3, 4, VOCAB, requires_grad=True)
        loss = incompatibility_cost(logits, batch, torch.tensor([self.root_id, self.root_id, END]))
        self.assertEqual(loss, 0)
        loss.backward()
        self.assertFalse(logits.grad.any())

    def test_lookup_preserves_full_action_code_and_skips_roots_outside_vocabulary(self):
        codes = torch.tensor(list(ACTION_IDS))
        folded = ((codes[:, 0] * 122 + codes[:, 1]) * 122 + codes[:, 2]) * 193 + codes[:, 3]
        root_end = (10, 121, 121, 192)
        roots = torch.tensor([self.root, (2, 1, 2, 0), (0, 121, 121, 0), root_end])
        self.assertEqual(lookup_root_ids(roots, folded.sort()).tolist(), [self.root_id, PAD, PAD, END])
