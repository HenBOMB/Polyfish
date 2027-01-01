import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from goal_executor import seed_args
from long_seed_arena import ARMS, SUITE, config, manifest
from long_seed_report import changes
from long_seed_view import labels


class SeedArenaTests(unittest.TestCase):
    def test_seed_selection_does_not_replace_manifest_with_range(self):
        rows = manifest()
        self.assertEqual(len(rows), 100)
        self.assertEqual(seed_args(None, 100, SUITE), (None, 100, ["--seed-file", str(SUITE)]))
        with self.assertRaises(ValueError):
            seed_args("test", 100, SUITE)
        self.assertEqual(seed_args("test", 3, None), (98231000, 3, ["--base-seed", "98231000"]))

    def test_matched_opponent_and_four_executors(self):
        configs = [config(arm, "might") for arm in ARMS]
        self.assertEqual([x["kind"] for x in configs], ["bound", "mcts", "policy", "metal"])
        self.assertTrue(all(x["full_strategist"] and x["might"] for x in configs))
        self.assertEqual(configs[1]["simulations"], 100)
        self.assertEqual(configs[2]["depth"], 1)
        self.assertTrue(configs[3]["pruning"]["after_goals"] and configs[3]["rerank"])
        self.assertFalse(config("latent", "domination")["might"])

    def test_draw_weighting_separate_from_wins(self):
        win, draw, loss = [{"result": k, "points": v} for k, v in zip("WDL", [1, 0.5, 0], strict=True)]
        result = changes([win, loss, win, draw], [draw, draw, win, loss])
        self.assertEqual(result["points_up_equal_down"], [2, 1, 1])
        self.assertEqual(result["paired_win_rate"]["delta"], [0.25])

    def test_action_and_goal_decoding_use_different_tech_indices(self):
        options, tech = labels()
        self.assertEqual((options[112], tech[1]), ("Riding", "Riding"))
        self.assertEqual(options[48], "Warrior")
        self.assertEqual(options[183], "Workshop")
