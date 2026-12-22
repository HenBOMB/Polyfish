import base64
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import numpy as np

    from world_pilot_portfolio_credit import END_TURN, VISIBLE_CHANNEL, annotate_self_play_credit
    from world_pilot_graph import BOARD


def frame(*visible):
    features = np.zeros((VISIBLE_CHANNEL + 1, BOARD), dtype="<f4")
    features[VISIBLE_CHANNEL, list(visible)] = 1
    return base64.b64encode(features.tobytes()).decode()


def move(code, served, *, before=None, active=(), alternative=True):
    legal = [code, [5, 0, 0, 0]] if alternative else [code]
    return {"before": before, "legal": legal, "chosen": 0, "served": served, "active": list(active)}


@unittest.skipIf(torch is None, "requires PyTorch")
class PortfolioCreditTest(unittest.TestCase):
    def test_only_new_witnessed_selected_success_enters_training(self):
        row = {
            "seat": 1, "turn": 1,
            "candidates": [[0, 5, 5], [0, 6, 6], [3, 7, 7], [1, 0, 1], [1, 1, 2]],
            "selected": [0, 1, 2, 3], "initially_met": [False, False, True, False],
            "completed": [True, False, True, True],
            "moves": [move([3, 5, 121, 192], 0), move([3, 6, 121, 192], 1),
                      move([2, 7, 8, 192], 2), move([END_TURN, 121, 121, 192], None)],
        }
        annotate_self_play_credit([row])
        self.assertEqual(row["selected"], [0, 1, 2, 3])
        self.assertEqual(row["self_play_goal_credit"], [0])
        self.assertEqual([m["self_play_credit"] for m in row["moves"]], [True, False, False, False])

    def test_exploration_requires_fog_reveal_after_its_own_step(self):
        row = {
            "seat": 1, "turn": 1, "candidates": [[2, 0, 1], [2, 6, 7]], "selected": [0, 1],
            "initially_met": [False, False], "completed": [True, True], "end": frame(2, 8),
            "moves": [move([2, 0, 1, 192], 0, before=frame()),
                      move([2, 6, 7, 192], 1, before=frame(2)),
                      move([END_TURN, 121, 121, 192], None, before=frame(2))],
        }
        annotate_self_play_credit([row])
        self.assertEqual(row["self_play_goal_credit"], [0])
        self.assertEqual([m["self_play_credit"] for m in row["moves"]], [True, False, False])

    def test_saving_requires_the_same_purchase_and_a_real_pass_choice(self):
        budget = {"stars": 5, "remaining_steps": 1, "gap": 2}
        first = {
            "seat": 1, "turn": 1, "candidates": [[4, 121, 3]], "selected": [0],
            "initially_met": [False], "completed": [False],
            "funding": {"target": 3, "before": budget, "after": budget.copy()},
            "moves": [move([END_TURN, 121, 121, 192], None, active=[True])],
        }
        following = {
            "seat": 1, "turn": 2, "candidates": [[4, 121, 3]], "selected": [0],
            "initially_met": [False], "completed": [True],
            "funding": {"target": 3, "before": {"stars": 9, "remaining_steps": 1, "gap": 0},
                        "after": {"stars": 2, "remaining_steps": 0, "gap": 0}},
            "moves": [move([8, 121, 121, 112], 0, active=[True])],
        }
        annotate_self_play_credit([following, first])
        self.assertEqual(first["self_play_goal_credit"], [0])
        self.assertTrue(first["moves"][0]["self_play_credit"])
        self.assertTrue(following["moves"][0]["self_play_credit"])
        first["moves"][0]["legal"].pop()
        annotate_self_play_credit([first, following])
        self.assertFalse(first["moves"][0]["self_play_credit"])
        following["funding"]["target"] = 2
        annotate_self_play_credit([first, following])
        self.assertEqual(first["self_play_goal_credit"], [])
