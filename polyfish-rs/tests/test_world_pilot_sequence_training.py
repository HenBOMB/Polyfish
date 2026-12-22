import copy
import gzip
import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

if importlib.util.find_spec("torch") is not None:
    import numpy as np
    import torch

    from world_pilot_sequence_data import (
        ACTION_IDS, CORPUS_SCHEMA, SOURCES, SequenceBatch, Sequences, decision_paths, prepare_split,
    )
    from world_pilot_sequence_model import END, PAD
    from world_pilot_sequence_train import (
        budgeted_teacher_rows, coherent_rows, correction_cost, sequence_stop_targets, shuffled, slot_mask,
    )


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class SequenceTrainingTests(unittest.TestCase):
    def guided_decision(self):
        root = [2, 1, 2, 192]
        first = [2, 2, 3, 192]
        second = [2, 3, 4, 192]
        bad_first = [2, 2, 13, 192]
        return {"schema": CORPUS_SCHEMA, "type": "decision", "teacher": "guided", "seed": 42,
                "turn": 2, "seat": 1, "branch": 0, "ply": 3,
                "goal": {"kind": 0, "tile": 4, "reserve": 0},
                "before": {"observation": [0.] * 8547, "nodes": [], "village": [0.] * 121},
                "states": [{"legal": [root], "progress": -3}, {"legal": [first], "progress": -2},
                           {"legal": [second, bad_first], "progress": -1}, {"legal": [], "progress": 0}],
                "paths": [{"source": "strategist", "moves": [root, first, second], "states": [0, 1, 2, 3]}],
                "corrections": [{"slot": 1, "preferred": bad_first, "committed": first},
                                {"slot": 2, "preferred": first, "committed": second}]}

    def test_guided_corrections_keep_the_exact_prefix_and_local_legality(self):
        row = self.guided_decision()
        first, second = [ACTION_IDS[tuple(code)] for code in row["paths"][0]["moves"][1:]]
        bad_first = ACTION_IDS[tuple(row["corrections"][0]["preferred"])]
        with TemporaryDirectory() as directory:
            corpus = Path(directory)
            with gzip.open(corpus / "42.jsonl.gz", "wt") as stream:
                for record in (row, {"schema": CORPUS_SCHEMA, "type": "counts", "seed": 42, "teacher": "guided"}):
                    stream.write(json.dumps(record) + "\n")
            backbone = SimpleNamespace(encode_packed=lambda frames: (frames[:, :2], frames[:, :3], None))
            features = corpus / "features"
            manifest = prepare_split(corpus, [42], features, backbone, "digest", "cpu", 16)
            batch = Sequences(features, "digest", [42]).batch(torch.arange(3), "cpu")
        target = [first, second, PAD, PAD]
        self.assertEqual(manifest["shards"]["42"]["sources"], {"strategist": 1, "model_repair": 2})
        self.assertEqual(batch.target.tolist(), [target] * 3)
        self.assertEqual(batch.draft.tolist(), [target, [bad_first, PAD, PAD, PAD], [first, first, PAD, PAD]])
        self.assertEqual(batch.invalid.tolist(), [-1, 1, 2])
        self.assertEqual(batch.kind.tolist(), [SOURCES.index("strategist")] + [SOURCES.index("model_repair")] * 2)
        self.assertNotIn(bad_first, batch.legal[1, 0].tolist())
        self.assertIn(bad_first, batch.legal[1, 1].tolist())
        self.assertIn(first, batch.legal[2, 0].tolist())
        self.assertNotIn(first, batch.legal[2, 1].tolist())

    def test_guided_corrections_reject_invalid_prefix_evidence(self):
        row = self.guided_decision()
        first, second = row["corrections"]
        for corrections in ([dict(first, slot=0)], [dict(first, slot=3)], [first, first],
                            [dict(second, preferred=first["preferred"])], [dict(second, committed=first["committed"])],
                            [dict(first, preferred=None)], [dict(first, preferred=[0, 121, 121, 3])]):
            with self.subTest(corrections=corrections), self.assertRaisesRegex(ValueError, "invalid guided correction"):
                list(decision_paths(dict(row, corrections=corrections)))
        wrong_prefix = copy.deepcopy(row)
        wrong_prefix["paths"][0]["states"][1] = -3
        with self.assertRaisesRegex(ValueError, "invalid verified sequence"):
            list(decision_paths(wrong_prefix))

    def test_correction_loss_changes_only_the_verified_pair(self):
        # Move 1 is illegal at the first corrected slot and legal at the second.
        data = SimpleNamespace(
            target=torch.tensor([[2, 1], [2, 1], [2, 1]]),
            draft=torch.tensor([[1, 1], [1, 2], [1, 1]]),
            legal=torch.tensor([[[2, 3], [1, 3]], [[2, 3], [1, 2]], [[2, 3], [1, 3]]]),
            invalid=torch.tensor([1, 2, -1]),
            kind=torch.tensor([SOURCES.index("model_repair")] * 3),
        )
        logits = torch.zeros(3, 2, 4, requires_grad=True)
        correction_cost(logits, data).backward()
        expected = torch.zeros_like(logits)
        expected[0, 0, 1] = 0.5
        expected[0, 0, 2] = -0.5
        torch.testing.assert_close(logits.grad, expected)

    def test_end_turn_stops_supervision_after_the_explicit_move(self):
        targets = torch.tensor([[4, END, PAD, PAD], [PAD, PAD, PAD, PAD], [4, PAD, PAD, PAD]])
        roots = torch.tensor([[2, 44, 45, 192], [10, 121, 121, 192], [2, 44, 45, 192]])
        self.assertEqual(slot_mask(targets, roots, False).tolist(),
                         [[True, True, False, False], [False] * 4, [True, True, False, False]])

    def test_coherent_teachers_choose_goal_progress_before_length(self):
        dataset = SimpleNamespace(data={
            "decision": torch.tensor([0, 0, 0, 1]),
            "root": torch.tensor([[2, 44, 45, 192]] * 4),
            "target": torch.tensor([[1, 4, 5, 7], [1, END, PAD, PAD], [1, 4, END, PAD],
                                    [1, 2, 3, 4]]),
            "end": torch.tensor([-1, 0, 0, -1]),
            "kind": torch.tensor([0, 0, 1, 1]),
        })
        self.assertEqual(coherent_rows(dataset).tolist(), [2, 3])

    def test_teacher_budget_matches_unique_rows_and_shuffled_batches_per_map(self):
        with TemporaryDirectory() as directory:
            budget = Path(directory) / "budget.json"
            budget.write_text(json.dumps({"counts": {"45": 2, "3": 1, "7": 0}}))
            schedules, digests = [], []
            for lengths in ((10, 3, 1), (5, 1, 4)):
                seeds = [45, 7, 3]
                seed_by_row = np.repeat(seeds, lengths)
                dataset = SimpleNamespace(manifest={"seeds": seeds}, seed_by_path=seed_by_row)
                rows, digest = budgeted_teacher_rows(dataset, budget, 123)
                self.assertTrue(torch.equal(rows, budgeted_teacher_rows(dataset, budget, 123)[0]))
                self.assertEqual(len(set(rows.tolist())), 3)
                self.assertEqual([seed_by_row[row] for row in rows.tolist()], [45, 45, 3])
                batches = shuffled(rows, torch.Generator().manual_seed(125), 2)
                schedules.append([[seed_by_row[row] for row in batch.tolist()] for batch in batches])
                digests.append(digest)
            self.assertEqual(schedules[0], schedules[1])
            self.assertEqual(digests[0], digests[1])

    def test_teacher_budget_rejects_noncanonical_seeds_and_invalid_counts(self):
        dataset = SimpleNamespace(manifest={"seeds": [3]}, seed_by_path=np.array([3, 3]))
        with TemporaryDirectory() as directory:
            budget = Path(directory) / "budget.json"
            for counts in ({}, {"03": 1}, {"3": 1, "4": 1}, {"3": True}, {"3": 1.0},
                           {"3": -1}, {"3": 3}):
                with self.subTest(counts=counts):
                    budget.write_text(json.dumps({"counts": counts}))
                    with self.assertRaisesRegex(ValueError, "teacher map budget"):
                        budgeted_teacher_rows(dataset, budget, 123)

    def test_sequence_stop_replaces_followup_end_turn_and_keeps_root_end_turn(self):
        root = torch.tensor([[2, 44, 45, 192], [10, 121, 121, 192]])
        target = torch.tensor([[4, END, PAD, PAD], [PAD, PAD, PAD, PAD]])
        legal = target[..., None]
        batch = SequenceBatch(h=None, z=None, goal=None, root=root, target=target, legal=legal,
                              start=None, end=None, kind=None, draft=target, invalid=None)
        stopped = sequence_stop_targets(batch)
        self.assertTrue(torch.equal(stopped.root, root))
        self.assertEqual(stopped.target.tolist(), [[4, PAD, PAD, PAD], [PAD] * 4])
        self.assertFalse((stopped.legal == END).any())
        self.assertFalse((stopped.draft == END).any())
        self.assertEqual(slot_mask(stopped.target, stopped.root, False).tolist(),
                         [[True, True, False, False], [False] * 4])
