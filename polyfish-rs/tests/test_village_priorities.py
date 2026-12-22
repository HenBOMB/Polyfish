import base64
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:
    raise unittest.SkipTest("village priorities require the training environment")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from collect_village_priorities import Intervention, priority_move
from scan_village_openings import candidate, fingerprint
from train_village_priorities import check_branch, check_splits, summarize
from village_priority_panel import choose_pair


def packed(raw):
    return base64.b64encode(raw.astype("<f4").tobytes()).decode()


class StubActor:
    model = None

    def commands(self, rows, plans, counts):
        return [{"plan": plans.get(i), "action": len(row["legal"]) - 1} for i, row in enumerate(rows)]


class VillagePriorities(unittest.TestCase):
    def setUp(self):
        self.raw = np.zeros((70, 121), dtype="float32")
        self.raw[38] = 1
        self.raw[43, [58, 62]] = 1
        self.raw[25, 60] = 1
        self.legal = [[2, 60, 59, 192], [2, 60, 61, 192], [10, 121, 121, 192]]
        self.row = {"packed": packed(self.raw), "root": "r", "legal": self.legal,
                    "commitment_exchange": 0, "candidates": [[2, 60, 59], [1, 20, 21], [4, 121, 3]]}

    def test_requires_distinct_legal_steps_from_one_free_unit(self):
        self.assertEqual(choose_pair(self.raw, self.legal)[3:], (60, 58, 62, 59, 61))
        self.assertIsNone(choose_pair(self.raw, [self.legal[0], [2, 50, 61, 192]]))
        self.assertIsNone(choose_pair(self.raw, [*self.legal, [3, 60, 121, 192]]))
        self.raw[25, 62] = -1
        self.assertIsNone(choose_pair(self.raw, self.legal))

    def test_opening_support_and_replay_identity(self):
        row = dict(self.row, id="7:4:1", seat=1, turn=4)
        game = {"seed": 7}
        case = candidate(row, game, 3, 9)
        self.assertEqual(case["steps"], [59, 61])
        self.assertNotEqual(case["fingerprint"], fingerprint(dict(row, legal=row["legal"][:-1])))
        self.raw[25, 56] = 1
        self.assertIsNone(candidate(dict(row, packed=packed(self.raw)), game, 3, 9))
        self.raw[25, 56] = 0
        self.raw[25, 55] = 1
        self.assertEqual(candidate(dict(row, packed=packed(self.raw)), game, 3, 9)["support_distance"], 3)

    def test_keep_fresh_maps_separate_and_preserve_archived_splits(self):
        fresh = dict(archive="strategist-opening-v1", game={"seed": 7}, split="train")
        archive = dict(fresh, archive="archive")
        prior = {"train": {7}, "validation": {10}}
        check_splits({"selected": [archive]}, prior, {7})
        check_splits({"selected": [fresh]}, {}, {10})
        for cases in ([fresh], [dict(archive, split="validation")],
                      [dict(fresh, game={"seed": 42}, split="test")]):
            with self.assertRaises(ValueError):
                check_splits({"selected": cases}, prior, {42})
        with self.assertRaises(ValueError):
            check_splits({"selected": [fresh, dict(fresh, split="test")]}, {}, set())
        self.raw[25, 62] = 0
        self.raw[38, 58] = 0
        self.assertIsNone(choose_pair(self.raw, self.legal))

    def test_only_first_move_intervenes_and_preserves_unrelated_orders(self):
        cases = {"r": {"source": 60, "sites": [58, 62], "steps": [59, 61]}}
        plans = {0: [0, 1, 2]}
        for side in (0, 1):
            actor = Intervention(StubActor(), cases, side)
            command, = actor.commands([self.row], plans, [])
            self.assertEqual(command["action"], side)
            self.assertEqual(command["plan"], [1, 2, 0] if side == 0 else [1, 2])
            self.assertEqual(actor.commands([self.row], {}, [])[0]["action"], 2)
        self.assertEqual(plans, {0: [0, 1, 2]})

    def test_capture_entered_village_and_stop_on_change_of_owner(self):
        self.raw[25, 58] = 1
        row = dict(self.row, packed=packed(self.raw), legal=[[3, 58, 121, 192]])
        self.assertEqual(priority_move(row, 58, 58, False), 0)
        self.raw[30, 58] = 1
        self.raw[12, 58] = 1
        row["packed"] = packed(self.raw)
        self.assertIsNone(priority_move(row, 58, 58, False))

    def test_reject_mislabeled_intervention(self):
        row = {"id": "r", "sites": [58, 62], "source": 60, "seed": 7, "seat": 1}
        branch = {"root": "r", "seed": 7, "seat": 1, "branch": 0, "priority": 58,
                  "terminal": True, "outcome": {"ending": "capital"}, "value": 1,
                  "events": [{"exchange": 0, "legal_choice": self.legal[0]}],
                  "rounds": [{"actions": [{"moveType": 1, "src": 60, "target": 59}], "result": 1}]}
        check_branch(row, branch, 0)
        branch["rounds"][0]["actions"][0]["target"] = 61
        with self.assertRaises(ValueError):
            check_branch(row, branch, 0)

    def test_swaps_use_actual_holdings_and_keep_failures(self):
        def branch(value, sites):
            raw = self.raw.copy()
            raw[31, sites] = 1
            return {"rounds": [{"packed": packed(raw), "facts": {"cities": len(sites)}, "result": None}],
                    "events": [], "value": value}
        def row(a, b):
            return {"sites": [58, 62], "hierarchy": False, "branches": [a, b, branch(0, [])]}
        stats = summarize([row(branch(1, [58]), branch(0, [62])),
                           row(branch(1, [58, 62]), branch(0, [])),
                           row(branch(0, []), branch(0, []))])
        self.assertEqual((stats["starts"], stats["ab_disagree"], stats["decisive_swap"]), (3, 2, 1))
