import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.strategist_study import read_games, summarize


class StudyTests(unittest.TestCase):
    def test_incomplete_or_unpaired_games_fail(self):
        for rows in ([], [{"status": "failure"}], [game(False)], [game(True), game(True)]):
            with self.assertRaises(ValueError):
                summarize(rows)

    def test_read_games_verifies_requested_seed_and_policy(self):
        policies = ("strategist", "greedy")
        tribes = ("a", "b")
        rows = [dict(game(swap), policies=policies) for swap in (False, True)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "study.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(len(read_games(path, policies, tribes, 42, 1)), 2)
            with self.assertRaisesRegex(ValueError, "seed/seat"):
                read_games(path, policies, tribes, 43, 1)
            with self.assertRaisesRegex(ValueError, "requested matchup"):
                read_games(path, policies[::-1], tribes, 42, 1)

    def test_development_counts_research_and_confirmed_giants_per_policy(self):
        rows = [game(False), game(True)]
        for row in rows:
            row.update(tech_turns=[{"Riding": 1, "Forestry": 9}, {"Fishing": 10}],
                       giant_turns=[[7, 12], []], super_rewards=[2, 1])
        report = summarize(rows)
        first, second = report["technology_purchases"]
        self.assertEqual(first["total"], 4)
        self.assertEqual(first["other_than_riding_by_ten"], 2)
        self.assertEqual(second["other_than_riding_by_ten"], 0)
        self.assertEqual(report["giants"][0]["total"], 4)
        self.assertEqual(report["giants"][0]["games"], 2)
        self.assertEqual(report["giants"][1]["total"], 0)

    def test_matchups_require_completed_turns_and_actions_after_purchase(self):
        rows = [game(False), game(True)]
        rows[0]["matchups"] = [[
            [1, "Archer", 0, 0, 0, 0, 0, 0],
            [1, "Archery", 1, 0, 0, 0, 0, None], [1, "EndTurn"],
            [2, "Mathematics", 2, 2, 0, 0, 0, None],
            [2, "Warrior", 4, 2, 4, 2, 1, 0],
            [2, "Catapult", 4, 2, 3, 1, 0, 14], [2, "EndTurn"],
            [3, "Sawmill"], [3, "EndTurn"],
            [4, "Archer", 3, 2, 2, 2, 2, 17],
        ], []]
        rows[1]["matchups"] = [[], []]
        first, second = summarize(rows)["matchups"]
        self.assertEqual(first["recruits_near_rider_groups"], {"Warrior": 1})
        self.assertEqual(first["follow_through"]["Mathematics"]["by_next_turn"], 1)
        self.assertEqual(first["follow_through"]["Archery"]["used"], 0)
        self.assertEqual(second["recruits_near_rider_groups"], {})

    def test_multiple_unlocks_credit_first_use_once_per_purchase(self):
        rows = [game(False), game(True)]
        for row in rows:
            row["matchups"] = [[
                [1, "Smithery", 3, 2, 0, 0, 0, None],
                [1, "Swordsman", 3, 2, 3, 2, 0, 60], [1, "EndTurn"],
                [2, "Forge"], [2, "EndTurn"]], []]
        report = summarize(rows)["matchups"][0]
        self.assertEqual(report["follow_through"]["Smithery"]["used"], 2)
        self.assertEqual(report["first_use"], {"Swordsman": 2})

    def test_knights_are_attributed_to_the_right_policy(self):
        rows = [game(False), game(True)]
        for row in rows:
            seat = 2 if row["swap"] else 1
            row["recruit_mix"][0]["Knight"] = 1
            row["knights"] = {
                "seats": [{"recruited": int(i == seat)} for i in [1, 2]],
                "lifetimes": [{"id": 0, "seat": seat, "recruited": True, "first_useful_turn": 5,
                               "kills": 3, "enemy_value_killed": 9}],
                "chains": [{"seat": seat, "complete_turn": True, "kills": 3, "knight_id": 0}],
                "forecasts": [{"seat": seat, "complete_turn": True, "predicted": 2,
                               "realized_remaining": 3}]}
        a, b = summarize(rows)["knights"]
        self.assertEqual(a["recruited_only"]["three_or_more"], 2)
        self.assertEqual(a["recruited_only"]["eliminated_stars"], 18)
        self.assertEqual(a["multi_kill_forecasts"], {"2->3": 2})
        self.assertFalse(b["complete_chains"])

    def test_bootstrap_keeps_seats_together_and_counts_censored_games(self):
        results = summarize([game(False), game(True)])
        self.assertEqual(results["ci95"], [0.5, 0.5])
        self.assertEqual(results["snapshots"], 0)
        self.assertEqual(results["milestones"]["first_reward"][0]["mean_turn_capped"], 46)
        self.assertEqual(results["recruit_mix"][0], {"Rider": 2})


def game(swap):
    return dict(status="complete", seed=42, tribe_seats=["a", "b"], swap=swap,
                winner_config=2 if swap else 1, draw=False, decisive=True,
                snapshot_censored=True, max_turns=45, actions=15,
                first_reward=[None, None], first_village=[None, None],
                recruit_mix=[{"Rider": 1}, {}], city_rewards=[0, 0])
