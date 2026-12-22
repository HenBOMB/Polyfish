from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("requires torch") from error

from safetensors import safe_open

from world_pilot_sequence_data import SOURCES
from world_pilot_sequence_model import END, VOCAB, save_sequence_checkpoint
from world_pilot_staged_sequence import (
    ACTION_INPUT_PARAMETERS, INACTIVE, MASK, STOP, MaskedSequence, SequenceScorer,
    balanced_natural_batches, canonical, clean_rows, decode_staged, initialize_staged,
    load_staged, masked_loss, natural_failure_strata, preservation_loss, structured_action_table,
)


class DraftModel:
    def __call__(self, _h, _z, _goal, _root, draft):
        logits = torch.full((len(draft), 4, VOCAB), -1e4)
        logits[:, 0, 7] = 1.
        logits[:, 1, 7] = 1.
        logits[:, 1, 9] = 0.9
        logits[:, 1, 10] = 0.8
        logits[:, 2, 8] = 1.
        logits[:, 3, STOP] = 1.
        return logits


class SlotScorer:
    def __init__(self, accept):
        self.accept = accept

    def __call__(self, _h, _z, _goal, _root, draft):
        local = torch.full(draft.shape, -1.)
        local[:, 1] = 1.
        value = (draft[:, 1] != (10 if self.accept else 7)).float()
        return local, value


class TestStagedSequence(unittest.TestCase):
    inputs = (None, None, None, torch.tensor([[2, 8, 9, 192]]))

    def test_distinct_mask_stop_and_padding(self):
        self.assertEqual(len({MASK, STOP, INACTIVE}), 3)
        self.assertEqual(canonical(torch.tensor([[7, STOP, 8, STOP]])).tolist(), [[7, STOP, INACTIVE, INACTIVE]])

    def test_guided_repair_keeps_unmasked_slots_and_tests_alternatives(self):
        draft, value = decode_staged(DraftModel(), *self.inputs, passes=1, scorer=SlotScorer(True))
        self.assertEqual(draft.tolist(), [[7, 10, 8, STOP]])
        self.assertEqual(value.tolist(), [0.])
        unranked, _ = decode_staged(DraftModel(), *self.inputs, passes=1, scorer=SlotScorer(True), unguided=True)
        self.assertEqual(unranked.tolist(), [[7, 7, 8, STOP]])

    def test_energy_tie_keeps_original(self):
        draft, _ = decode_staged(DraftModel(), *self.inputs, passes=2, scorer=SlotScorer(False))
        self.assertEqual(draft.tolist(), [[7, 7, 8, STOP]])


class TestStructuredStagedSequence(unittest.TestCase):
    def test_action_geometry_and_starting_board_gather(self):
        model = MaskedSequence("structured_v1")
        tokens = {tuple(code): n for n, code in enumerate(model.codes.tolist())}
        step = tokens[2, 24, 14, 192]
        capture = tokens[3, 0, 121, 192]
        draft = torch.tensor([[step, capture, STOP, INACTIVE], [step, MASK, END, INACTIVE]])
        h = torch.arange(2 * 32 * 121, dtype=torch.float32).reshape(2, 32, 11, 11).requires_grad_()
        features = model.structured_features(h, draft)

        self.assertEqual(features.shape, (2, 4, 89))
        self.assertFalse(features.requires_grad)
        expected = torch.zeros(89)
        expected[2] = 1
        expected[12:22] = torch.tensor([.2, .2, .3, .1, .1, -.1, 0, 0, 1, 1])
        expected[25:57] = h[0, :, 2, 2].detach()
        expected[57:89] = h[0, :, 1, 3].detach()
        torch.testing.assert_close(features[0, 0], expected)
        torch.testing.assert_close(features[1, 0, 25:57], h[1, :, 2, 2])
        torch.testing.assert_close(features[1, 0, 57:89], h[1, :, 1, 3])

        expected.zero_()
        expected[3] = 1
        expected[20] = 1
        expected[25:57] = h[0, :, 0, 0].detach()
        torch.testing.assert_close(features[0, 1], expected)
        for batch, slot, channel in ((1, 1, 22), (0, 2, 23), (1, 2, 23), (0, 3, 24), (1, 3, 24)):
            expected.zero_()
            expected[channel] = 1
            torch.testing.assert_close(features[batch, slot], expected)

        codes = model.codes.clone()
        codes[step, 3], codes[capture, 3] = 96, 0
        geometry, _ = structured_action_table(codes)
        torch.testing.assert_close(geometry[[step, capture], 18:20], torch.tensor([[.5, 1.], [0., 1.]]))

    def test_warm_starts_match_and_export_both_model_kinds(self):
        with TemporaryDirectory() as output, torch.random.fork_rng(devices=[]):
            output = Path(output)
            warm = output / "warm"
            save_sequence_checkpoint(MaskedSequence(), warm, "backbone")
            warm = warm / "masked.pt"
            self.assertEqual(load_staged(warm, backbone_digest="backbone").action_representation, "id")
            with self.assertRaisesRegex(ValueError, "requires --reset-action-input"):
                initialize_staged(MaskedSequence("structured_v1"), warm, "backbone")

            h = torch.randn(1, 32, 11, 11)
            z = torch.randn(1, 256)
            goal = torch.tensor([[0, 1, 0]])
            root = torch.tensor([[2, 8, 9, 192]])
            draft = torch.tensor([[0, 1, MASK, STOP]])
            inputs = h, z, goal, root, draft
            for model_type in (MaskedSequence, SequenceScorer):
                with self.subTest(model=model_type.kind):
                    torch.manual_seed(23)
                    lookup = model_type("id").eval()
                    initialize_staged(lookup, warm, "backbone", reset_action_input=True)
                    lookup_random = torch.rand(4)
                    torch.manual_seed(23)
                    structured = model_type("structured_v1").eval()
                    initialize_staged(structured, warm, "backbone", reset_action_input=True)
                    torch.testing.assert_close(torch.rand(4), lookup_random, atol=0, rtol=0)

                    lookup_state = lookup.state_dict()
                    for name, value in structured.state_dict().items():
                        if name not in ACTION_INPUT_PARAMETERS["structured_v1"]:
                            torch.testing.assert_close(value, lookup_state[name], atol=0, rtol=0)
                    torch.testing.assert_close(structured(*inputs), lookup(*inputs), atol=0, rtol=0)

                    for model in (lookup, structured):
                        model.action_embedding(h, draft).sum().backward()
                        for name in ACTION_INPUT_PARAMETERS[model.action_representation]:
                            self.assertGreater(torch.count_nonzero(model.get_parameter(name).grad).item(), 0)

                    saved = output / structured.kind
                    save_sequence_checkpoint(structured, saved, "backbone")
                    python = load_staged(saved / f"{structured.kind}.pt", backbone_digest="backbone")
                    torch.testing.assert_close(python(*inputs), structured(*inputs), atol=0, rtol=0)
                    with safe_open(saved / f"{structured.kind}.safetensors", framework="pt") as native:
                        self.assertEqual(native.metadata()["action_representation"], "structured_v1")
                        self.assertEqual(native.get_slice(f"{structured.kind}.action_input.weight").get_shape(),
                                         [128, 89])
                        self.assertNotIn(f"{structured.kind}.draft.weight", native.keys())


class TestCleanPreservation(unittest.TestCase):
    def test_selects_verified_natural_drafts_that_match_replay(self):
        repaired = SOURCES.index("model_repair")
        target = torch.tensor([[2, STOP, STOP, STOP]] * 5 + [[STOP, STOP, STOP, STOP]])
        draft = target.clone()
        draft[2, 0] = 3
        data = {"target": target, "draft": draft, "invalid": torch.tensor([-1, 1, -1, -1, -1, -1]),
                "kind": torch.tensor([repaired] * 4 + [0, repaired]),
                "root": torch.tensor([[2], [2], [2], [10], [2], [2]])}
        self.assertEqual(clean_rows(data, scoring=True).tolist(), [0])
        self.assertEqual(clean_rows(data, scoring=False).tolist(), [0, 5])

    def test_scorer_clean_loss_ignores_inactive_logits_and_stays_finite(self):
        draft = torch.tensor([[3, 5, STOP, STOP], [7, STOP, STOP, STOP]])
        batch = SimpleNamespace(h=None, z=None, goal=None, root=None, draft=draft)

        def good(_h, _z, _goal, _root, received):
            torch.testing.assert_close(received, canonical(draft))
            return torch.where(received < END, -4., 1e4), torch.tensor([-1., -2.])

        def bad(_h, _z, _goal, _root, received):
            return torch.where(received < END, 4., -1e4), torch.tensor([1., 2.])

        loss_good, preserved, count = preservation_loss(good, batch)
        loss_bad, flagged, _ = preservation_loss(bad, batch)
        self.assertTrue(torch.isfinite(loss_good) and torch.isfinite(loss_bad))
        self.assertLess(loss_good, loss_bad)
        self.assertEqual((preserved.item(), flagged.item(), count), (1., 0., 2))

    def test_masked_clean_loss_reconstructs_from_partial_verified_context(self):
        target = torch.tensor([[2, 3, 4, STOP], [4, 3, 2, STOP]])
        batch = SimpleNamespace(h=None, z=None, goal=None, root=torch.zeros((2, 4), dtype=torch.long),
                                target=target, draft=target, legal=target[..., None], invalid=torch.full((2,), -1))

        def exact(_h, _z, _goal, _root, draft):
            masked = draft == MASK
            self.assertTrue(((masked.sum(1) > 0) & (masked.sum(1) <= 2)).all())
            torch.testing.assert_close(draft[~masked], target[~masked])
            logits = torch.full((*draft.shape, VOCAB), -1e4)
            return logits.scatter(-1, target[..., None], 1.)

        loss, accuracy, selected = masked_loss(exact, batch, torch.Generator().manual_seed(7),
                                               True, force_partial=True)
        self.assertEqual((loss.item(), accuracy.item()), (0., 1.))
        self.assertGreater(selected.item(), 0)


class TestBalancedNaturalSampling(unittest.TestCase):
    def fixture(self):
        codes = MaskedSequence().codes
        token = {tuple(code): n for n, code in enumerate(codes.tolist())}

        def step(src, dst):
            return token[2, src, dst, 192]

        def make_row(prefix, failed, *, illegal=True):
            fault = len(prefix)
            # A post-fault departure from tile 11 is unverified.
            draft = (prefix + [failed, step(11, 22)] + [STOP] * 4)[:4]
            target = (prefix + [step(48, 49)] + [STOP] * 4)[:4]
            legal = torch.tensor(target)[:, None]
            if not illegal:
                legal[fault, 0] = failed
            return target, draft, legal, fault + 1

        records = [
            make_row([], step(0, 1)),  # Root duplicate.
            make_row([], step(0, 11)),
            make_row([], step(2, 1)),
            make_row([], step(36, 37)),
            make_row([step(11, 0)], step(0, 11)),  # Source refilled.
            make_row([step(1, 2)], step(11, 1)),  # Destination vacated.
            make_row([step(12, 11), step(1, 2)], step(0, 11)),
            make_row([], step(0, 11), illegal=False),
            make_row([step(11, 0), step(0, 12), step(24, 23)], step(11, 23)),
        ]
        targets, drafts, legal, fault = zip(*records, strict=True)
        data = {"target": torch.tensor(targets), "draft": torch.tensor(drafts),
                "legal": torch.stack(legal), "invalid": torch.tensor(fault),
                "kind": torch.full((len(records),), SOURCES.index("model_repair")),
                "root": torch.tensor([[2, 0, 1, 192]] * len(records))}
        return data, codes

    def test_strata_only_use_verified_prefix_and_exact_replay_legality(self):
        data, codes = self.fixture()
        rows, faults, flags = natural_failure_strata(data, torch.arange(len(data["root"])), codes)
        self.assertEqual(rows.tolist(), [0, 1, 2, 3, 4, 5, 6, 8])
        self.assertEqual(faults.tolist(), [0, 0, 0, 0, 1, 1, 2, 3])
        self.assertEqual(flags.tolist(), [
            [True, False, False, False],
            [False, False, True, False],
            [False, False, False, True],
            [False, True, False, False],
            [False, True, False, False],
            [False, True, False, False],
            [False, False, True, True],
            [False, False, True, True],
        ])

    def test_fixed_batches_balance_depths_and_favor_nonduplicate_conflicts(self):
        data, codes = self.fixture()
        rows = torch.arange(len(data["root"]))
        natural = []
        for _ in range(2):
            iterator, report = balanced_natural_batches(data, rows, codes, 128, 24,
                                                       torch.Generator().manual_seed(7))
            natural.append(torch.stack(list(iterator)))
        torch.testing.assert_close(*natural)
        self.assertEqual(natural[0].shape, (24, 128))
        for batch in natural[0]:
            self.assertEqual(data["invalid"][batch].bincount().tolist(), [0, 32, 32, 32, 32])
        self.assertEqual(report["verified_paths"], 8)
        self.assertEqual(report["scheduled_batches"], 24)
        available = report["by_first_error_slot"]["1"]["available"]
        picked = report["by_first_error_slot"]["1"]["sampled"]
        self.assertEqual(available["total"], 4)
        self.assertLess(picked["duplicate"], picked["total"] // 10)
        self.assertGreater(picked["other_nonduplicate"], picked["duplicate"])
        self.assertGreater(picked["vacated_source_hint"] + picked["destination_conflict_hint"],
                           picked["other_nonduplicate"])
