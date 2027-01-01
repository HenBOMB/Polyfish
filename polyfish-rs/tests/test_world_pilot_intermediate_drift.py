import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import numpy as np
import torch

from world_pilot_graph import BOARD, OBS, VISIBILITY
from world_pilot_intermediate_data import Rows, encode
from world_pilot_intermediate_drift import Scores, oracle_pair_edits, score_queries
from world_pilot_sequence_data import ACTION_IDS
from world_pilot_sequence_model import VOCAB


ROOT = [2, 1, 2, 192]
PREFIX = [2, 4, 5, 192]
ILLEGAL = [2, 6, 7, 192]
REPAIR = [2, 8, 9, 192]


def recorded_draft():
    before = {"observation": [0.] * OBS, "village": [0.] * BOARD, "nodes": [], "strategic": [0.] * 4}
    states = [{"legal": [ROOT]}]
    for step, legal in enumerate(([PREFIX], [REPAIR], []), 1):
        delta = {"observation": [(0, step)], "village": [], "strategic": [0.] * 4}
        states.append({"legal": legal, "delta": delta})
    return {
        "turn": 0, "seat": 1, "branch": 0, "ply": 0, "goal": {"kind": 0, "tile": 1, "reserve": 0},
        "before": before, "states": states,
        "drafts": [{"moves": [ROOT, PREFIX, ILLEGAL, REPAIR], "states": [0, 1, 2],
                    "first_invalid": 2, "repair": 0}],
        "paths": [{"moves": [ROOT, PREFIX, REPAIR], "states": [0, 1, 2, 3]}],
    }


class FrozenToy:
    def encode_packed(self, board):
        value = board[:, :1]
        return value, value * 10, None

    def fast_state(self, h, z, moves):
        source = moves[:, 1:2]
        return h + source, z + source * 10


class TestIntermediateBoards(unittest.TestCase):
    def test_exact_and_rolled_boards_stop_before_the_scored_action(self):
        rows = Rows()
        rows.add(recorded_draft())
        tensors = rows.tensors()
        self.assertEqual(tensors["depth"].tolist(), [1, 2])
        self.assertEqual(tensors["illegal"].tolist(), [False, True])
        self.assertEqual(tensors["replacement"].tolist(), [-1, ACTION_IDS[tuple(REPAIR)]])
        self.assertEqual(tensors["draft"][0].tolist(), [ACTION_IDS[tuple(PREFIX)]] + [VOCAB] * 3)
        self.assertEqual(tensors["draft"][1, 2:].tolist(), [VOCAB] * 2)
        boards = encode(FrozenToy(), rows, "cpu", 2)
        self.assertEqual(boards["h"].flatten().tolist(), [0., 1., 2.])
        self.assertEqual(boards["fast_h"].flatten().tolist(), [0., 1., 5.])
        self.assertEqual(boards["fast_z"].flatten().tolist(), [0., 10., 50.])

    def test_censor_newly_observed_terrain_resources_and_enemies(self):
        cases = ((VISIBILITY, 1., "terrain"), (18, 1., "resource"), (25, -1., "enemy"))
        for plane, value, kind in cases:
            with self.subTest(reveal=kind):
                row = recorded_draft()
                row["states"][2]["delta"]["observation"].append((plane * BOARD + 5, value))
                rows = Rows()
                rows.add(row)
                self.assertEqual(rows.tensors()["fault"].tolist(), [0])
                self.assertEqual(rows.tensors()["illegal"].tolist(), [False])
                self.assertEqual(rows.counts[f"censored_{kind}_depth_2"], 1)

    def test_repair_must_start_at_identical_rust_pre_action_node(self):
        row = recorded_draft()
        row["paths"][0]["states"][2] = 3
        with self.assertRaisesRegex(ValueError, "diverges"):
            Rows().add(row)

    def test_score_legal_repair_uses_the_same_context_and_active_slots(self):
        class ChecksInput:
            def __call__(inner, h, z, goal, root, draft):
                for value in (h, z, goal, root):
                    torch.testing.assert_close(value[1], value[2])
                torch.testing.assert_close(draft[1, [0, 2, 3]], draft[2, [0, 2, 3]])
                return draft.float(), draft.float().sum(1)

        h = torch.arange(2)[:, None]
        draft = torch.tensor([[2, VOCAB, VOCAB, VOCAB], [3, 5, VOCAB, VOCAB]])
        local, illegal, matched, repaired, margin = score_queries(
            ChecksInput(), (h, h, h, h, draft, torch.tensor([1, 2]),
                            torch.tensor([0, 1]), torch.tensor([-1, 1])))
        self.assertEqual(local.tolist(), [2., 5.])
        self.assertEqual(illegal.tolist(), [0, 1])
        self.assertEqual(matched.tolist(), [1])
        self.assertEqual(repaired.tolist(), [1.])
        self.assertEqual(margin.tolist(), [4.])

    def test_oracle_flip_reports_one_slot_fixes_and_breaks_with_earlier_alarm_exclusion(self):
        data = SimpleNamespace(episodes=torch.tensor([[0, 1, -1, -1], [2, 3, -1, -1], [4, 5, -1, -1]]),
                               fault=torch.tensor([2, 2, 2]), ends_on_fault=torch.tensor([True, False, False]))
        scores = Scores(np.array([-1., 2., -1., 1., 1., 2.]),
                        np.array([np.nan, 8., np.nan, -4., np.nan, 2.]),
                        np.array([np.nan, -1., np.nan, 1., np.nan, 1.]))
        report = oracle_pair_edits(data, scores, threshold=0.)
        self.assertEqual(report["same_position_oracle_alternative_available"], 3)
        self.assertEqual(report["earlier_alarm_without_a_logged_alternative"], 1)
        self.assertEqual(report["selected_exact_legal_alternative"], 1)
        self.assertEqual(report["selected_exact_illegal_alternative"], 1)
        self.assertEqual(report["verified_whole_draft_fixes_at_last_move"], 1)
        self.assertEqual(report["labeled_slots_after_first_error"], 0)
