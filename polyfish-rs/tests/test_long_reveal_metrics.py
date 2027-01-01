import copy
import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_reveal_metrics import _peelable, game_stats


def game():
    return {
        "terminal": True,
        "seat": 1,
        "board_size": 11,
        "results": [1, -1],
        "traces": [
            {"turn": 0, "used": 2, "plan": [[1, 1, 2, 0], [2, 3, 4, 192]]},
            {"turn": 0, "used": 1, "plan": [[10, 0, 0, 0]]},
            {"turn": 1, "used": 1, "plan": [[1, 5, 6, 0]]},
        ],
        "turn_details": [
            {
                "turn": 0,
                "seat": 1,
                "orders": [[2, 3, 4], [2, 7, 8], [0, 1, 2]],
                "initially_met": [False, False, True],
                "completed": [True, False, True],
                "fog": {
                    "targets": [[10, 11], [11, 10], []],
                    "original_targets": [[10, 11], [11, 10], []],
                    "revealed": [10, 12],
                    "victory": False,
                },
            },
            {
                "turn": 1,
                "seat": 1,
                "orders": [[2, 5, 6]],
                "initially_met": [False],
                "completed": [False],
                "fog": {
                    "targets": [[13]],
                    "original_targets": [[13], [14]],
                    "revealed": [13, 14],
                    "victory": True,
                },
            },
        ],
        "metrics": {
            "actions": 4,
            "turns": 2,
            "orders": [1, 0, 3, 0, 0, 0],
            "met": [1, 0, 1, 0, 0, 0],
            "required_by_count": [0, 1, 1],
            "all_required_met_by_count": [0, 0, 0],
        },
    }


def test_counts_entire_turns_and_fog_unions():
    s = game_stats(game())
    assert s["games"] == 1
    assert s["inclusive_actions"] == 4
    assert s["inclusive_attacks"] == 2
    assert s["ordinary_explore_direct_steps"] == 1
    assert s["ordinary_explore_orders"] == 2
    assert s["ordinary_explore_duplicate_orders"] == 2
    assert s["ordinary_unschedulable_turns"] == 1
    assert s["ordinary_explore_target_tiles"] == 2
    assert s["ordinary_explore_revealed_target_tiles"] == 1
    assert s["ordinary_fog_revealed_tiles"] == 2
    assert s["victory_original_explore_orders"] == 2
    assert s["victory_original_target_tiles"] == 2
    assert s["victory_original_revealed_target_tiles"] == 2
    assert s["inclusive_assigned_completed_turns"] == 0
    assert all(
        s["inclusive_" + k]
        == sum(s[p + "_" + k] for p in ("ordinary", "victory", "terminal_other"))
        for k in ("turns", "actions", "fog_revealed_tiles")
    )


def test_peelability_is_stricter_than_matching():
    assert not _peelable([{1, 2}, {1, 2}])
    assert _peelable([{1}, {1, 2}, {2, 3}])
    assert not _peelable([{1, 2}, {2, 3}, {1, 3}])


MUTATIONS = [
    lambda g: g["metrics"].update(actions=5),
    lambda g: g["metrics"].update(met=[0] * 6),
    lambda g: g["turn_details"][0]["fog"].update(revealed=[10, 10]),
    lambda g: g["turn_details"][1]["fog"].update(revealed=[10]),
    lambda g: g["turn_details"][0]["fog"].update(targets=[[10], [11], [12]]),
    lambda g: g["turn_details"][1]["fog"].update(victory=False),
    lambda g: g["traces"][0].update(used=3),
]


class TestInconsistent(unittest.TestCase):
    def test_inconsistent_games(self):
        for mutate in MUTATIONS:
            with self.subTest(mutate=mutate):
                g = copy.deepcopy(game())
                mutate(g)
                with self.assertRaises(ValueError):
                    game_stats(g)


class TestCounts(unittest.TestCase):
    def test_counts(self):
        test_counts_entire_turns_and_fog_unions()

    def test_peel(self):
        test_peelability_is_stricter_than_matching()
