import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from latent_search import arena
from latent_search.metrics import _peelable, game_stats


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
                    "original_orders": [[2, 5, 6], [2, 6, 9]],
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


class TestCounts(unittest.TestCase):
    def test_counts_entire_turns_and_fog_unions(self):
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
            s["inclusive_" + k] == sum(s[p + "_" + k] for p in ("ordinary", "victory", "terminal_other"))
            for k in ("turns", "actions", "fog_revealed_tiles")
        )

    def test_peelability_is_stricter_than_matching(self):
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
                g = game()
                mutate(g)
                with self.assertRaises(ValueError):
                    game_stats(g)


class TestArena(unittest.TestCase):
    def test_manifest_rejects_duplicate_boards(self):
        pair = arena.manifest()[0]
        rows = [dict(pair, seed=s) for s in (7, 7 + 2**32)]
        with patch("latent_search.arena.json.loads", return_value={"seeds": rows}):
            with self.assertRaisesRegex(ValueError, "unique"):
                arena.manifest()

    def test_live_goal_choices_match_the_graded_turns(self):
        g = game()
        order = g["turn_details"][1]["orders"]
        row = dict(turn=1, options=2, pick=1, control=[], orders=order)
        forced = g["turn_details"][0]["orders"]
        g["goal_decisions"] = [dict(turn=0, options=1, pick=0, control=forced, orders=forced), row]
        data = dict(games=[g], usage=dict(roots=1, switches=1, branches=2))
        arena.verify_decisions(data)
        skipped = g["goal_decisions"].pop(0)
        with self.assertRaisesRegex(ValueError, "unaccounted"):
            arena.verify_decisions(data)
        g["goal_decisions"].insert(0, skipped)
        row["pick"] = 0
        with self.assertRaisesRegex(ValueError, "executed orders"):
            arena.verify_decisions(data)
        row["pick"] = 1
        g["goal_decisions"].append(row)
        with self.assertRaisesRegex(ValueError, "executed orders"):
            arena.verify_decisions(data)

    def test_goal_fork_control_matches_the_entire_turn_and_seat_result(self):
        g = game()
        g["seat"] = 2
        detail = g["turn_details"][0]
        control = dict(
            orders=detail["orders"],
            completed=detail["completed"],
            result=-1,
            moves=[move for row in g["traces"][:2] for move in row["plan"]],
        )
        other = dict(control, orders=control["orders"][:1], moves=[[10, 0, 0, 0]], result=1)
        g["goal_fork"] = dict(turn=0, available=1, branches=[control, other])
        self.assertEqual(
            arena.goal_fork_stats([g, game()], 3),
            dict(roots=1, roots_with_better_result=1, different_turns=1, better_same_worse=[1, 0, 0]),
        )
        control["moves"].pop()
        with self.assertRaisesRegex(ValueError, "diverged"):
            arena.goal_fork_stats([g], 3)

    def test_goal_forks_reject_evaluation_seeds_and_other_actors(self):
        fixed = arena.manifest()[0]["seed"]
        for seed in [fixed, -fixed, fixed + 2**32]:
            with self.subTest(seed=seed), patch.object(arena, "fixtures", return_value=[{"seed": seed}]):
                with self.assertRaisesRegex(ValueError, "evaluation panel"):
                    arena.run(["strategist"], "might", None, goal_forks=1)
        with self.assertRaisesRegex(ValueError, "strategist arm"):
            arena.run(["both"], "might", None, smoke=True, goal_forks=2)

    def test_only_learned_arms_require_weights(self):
        for arm in arena.ARMS:
            with self.subTest(arm=arm):
                cfg = arena.config(arm, "might")
                if arm == "goals":
                    with self.assertRaisesRegex(ValueError, "selector"):
                        arena.inputs(arena.SUITE, cfg)
                    self.assertTrue(cfg["select_goals"])
                    self.assertIn(arena.CHECKPOINT, arena.inputs(arena.SUITE, cfg, arena.SUITE))
                    continue
                files = arena.inputs(arena.SUITE, cfg)
                if arm == "strategist":
                    self.assertEqual(files, [arena.SUITE, arena.PILOT])
                else:
                    self.assertIn("actor.f32", {path.name for path in files})

    def test_smoke(self):
        rows = arena.fixtures(smoke=True)
        self.assertEqual(len(rows), 12)
        self.assertEqual([r["seed"] for r in rows], list(range(99100900, 99100912)))
        self.assertEqual(rows[0]["tribe1"], "XinXi")
        self.assertEqual(rows[-1]["tribe2"], "Bardur")
        self.assertEqual(arena.EDGE_CAP, 20)
        for arm, unique, budget in (
            ("control", False, 0),
            ("assign", True, 0),
            ("protect", False, 2),
            ("both", True, 2),
        ):
            cfg = arena.config(arm, "might")
            self.assertEqual(cfg["unique_exploration"], unique)
            self.assertEqual(cfg["reveal_budget"], budget)
            self.assertTrue(cfg["fog_audit"])
            self.assertEqual(cfg["directory"], str(arena.RUN / "dual/budget/fan4/policy"))
            self.assertEqual(cfg["pruning"]["beam"], 24)
            self.assertEqual((cfg["depth"], cfg["width"], cfg["burst"]), (10, 12, 3))

    def test_fixed_arms(self):
        self.assertEqual(arena.config("mcts", "might")["simulations"], 100)
        self.assertEqual(arena.config("strategist", "might")["kind"], "bound")
        self.assertEqual(arena.config("root", "might")["width"], 1)
        self.assertFalse(arena.config("latent", "domination")["might"])

    def test_paired_results(self):
        entries = [{"seed": 7}]
        first = dict(game(), seed=7)
        second = dict(game(), seed=7, seat=2, results=[-1, 1])
        for turn in second["turn_details"]:
            turn["seat"] = 2
        summary = arena.summarize([first, second], entries, [1, -1])
        self.assertEqual(summary["wdl"], [2, 0, 0])
        self.assertEqual(summary["paired_wdl"], [1, 1, 0])
        self.assertEqual(summary["map_wdl"], [1, 0, 0])
        self.assertEqual(summary["counts"]["ordinary_explore_orders"], 4)
        with self.assertRaises(ValueError):
            arena.summarize([second, first], entries, [1, -1])
        with self.assertRaises(ValueError):
            arena.summarize([first], entries, [1])
