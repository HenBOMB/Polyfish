import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from scripts.run_action_sequence_experiment import select_balanced
    from world_pilot_latent_arena import SHAPE_KEYS, end_turn_summary, metal_delta, play_saved_turns
    from world_pilot_sequence_metrics import paired_rate, paired_routine_arena, repair_transitions, replay_metrics


@unittest.skipIf(torch is None, "requires PyTorch")
class SequenceMetricsTest(unittest.TestCase):
    def test_paired_interval_resamples_the_same_maps(self):
        left = {10: (1, 2), 20: (2, 4)}
        right = {10: (2, 2), 20: (4, 4)}
        measured = paired_rate(left, right)
        self.assertEqual(measured["delta"], 0.5)
        self.assertEqual(measured["interval_95"], [0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "map sets differ"):
            paired_rate(left, {10: (2, 2)})

    def test_routine_arena_pairs_the_first_pass_even_if_warmed_outcomes_changed(self):
        actor = {"actions": 6, "turns": 2, "immediate_passes": 1, "goals_achieved": 1, "goal_turns_finished": 2}
        games = [{"seed": 10, "seat": seat, "outcome": -1., "score_result": -1., "actor": actor, "replans": 2}
                 for seat in (1, 2)]
        cold = {"maps": 1, "game_results": games, "outcomes": {"-1.0": 2}}
        warmed = {**cold, "game_results": [{**game, "outcome": 1.} for game in games], "outcomes": {"1.0": 2}}
        control = {**warmed, "warmup_runs": [cold], "timed_runs": [warmed]}
        contender = {**cold, "rows": games, "arena_execution": {"source": "cached"}}
        measured = paired_routine_arena(control, contender)
        self.assertEqual(measured["execution"]["control"]["pass"], "first_warmup")
        self.assertEqual(measured["execution"]["contender"]["source"], "cached")
        self.assertEqual(measured["paired_map_intervals"]["win_rate"]["delta"], 0.)
        self.assertEqual(measured["paired_map_intervals"]["goal_completion_rate"]["contender"], .5)
        self.assertNotIn("rates", measured)
        with self.assertRaisesRegex(ValueError, "both seats"):
            paired_routine_arena(control, {**contender, "rows": [games[0]]})

    def test_balanced_selection_prioritizes_unsatisfied_distinct_starts(self):
        kinds = [(0, -1), (1, 1), (1, 2), (2, 0)]
        fixtures = [{"id": i, "seed": i, "goal": {"kind": kind[0]}, "start_progress": kind[1]}
                    for i, kind in enumerate(kinds)]
        balanced = select_balanced(fixtures, 1)
        self.assertEqual([row["id"] for row in balanced], [0, 1, 3])

    def test_repairs_follow_root_actions_across_changes_in_ranking(self):
        root = {"id": 0, "seed": 1, "turn": 2, "seat": 1, "goal": {"kind": 0, "tile": 2, "reserve": 0}}
        draft = {"root_index": 0, "moves": [(2, 0, 1, 192), (2, 0, 1, 192)], "length": 2,
                 "legal_prefix": 1, "fulfilled": False}
        unchanged = {"root_index": 1, "moves": [(2, 0, 2, 192)], "length": 1,
                     "legal_prefix": 1, "fulfilled": True}
        repaired = {**draft, "moves": [(2, 0, 1, 192), (2, 1, 2, 192)],
                    "legal_prefix": 2, "fulfilled": True, "draft_energy": 1.}
        after_unchanged = {**unchanged, "draft_energy": -1.}
        before = [{**root, "paths": [draft, unchanged]}]
        after = [{**root, "paths": [after_unchanged, repaired]}]
        measured = repair_transitions(before, after, draft_energy=True)
        self.assertEqual(measured["became_legal"], 1)
        self.assertEqual(measured["became_completing"], 1)
        self.assertEqual(measured["selected_first_action_changed"], 1)
        self.assertEqual(measured["energy_invalid_vs_legal_auc"], 1.)

    def test_failure_and_unreached_actions_are_counted_separately(self):
        step = [2, 0, 1, 192]
        end = [10, 121, 121, 192]
        chosen = {"moves": [step, step, end], "length": 3, "legal_prefix": 1,
                  "position_status": ["legal", "illegal", "unreached"], "stop_reason": "illegal_move",
                  "fulfilled": False, "progress": 0, "start_progress": -1, "end_progress": -1,
                  "reply_progress": -2}
        passed = {"moves": [step, end], "length": 2, "legal_prefix": 2,
                  "position_status": ["legal", "legal"], "stop_reason": "end_turn",
                  "fulfilled": False, "progress": -1, "start_progress": -1, "end_progress": -1}
        short = replay_metrics([{"seed": 1, "goal": {"kind": 0}, "paths": [chosen, passed]}])
        reach = short["reach"]["all"]
        self.assertEqual(reach["positions"][1], {
            "position": 2, "proposed": 2, "legal": 1, "illegal": 1, "unreached": 0,
        })
        self.assertEqual(reach["positions"][2]["unreached"], 1)
        self.assertEqual(reach["illegal_action_repeats_prior_code"], 1)
        self.assertEqual(reach["non_endturn_attempted"], 3)
        self.assertEqual(reach["early_endturn_paths"], 2)
        self.assertEqual(reach["early_endturn_before_goal"], 1)
        self.assertEqual(reach["end_turn_proposed"], [0, 1, 1, 0, 0])
        self.assertEqual(short["reach"]["chosen"]["fully_legal"], 0)

    def test_own_turn_replan_must_apply_a_move(self):
        def stalled(_operation, **_kwargs):
            return [{"id": 4, "turn_done": False, "applied": 0}]

        with self.assertRaisesRegex(RuntimeError, "made no real progress"):
            play_saved_turns(stalled, [4])

    def test_end_turn_deferral_preserves_the_three_counting_stages(self):
        actor = {"actions": 4, "turns": 1, "non_end_actions": 3, "mid_turn_replans": 2,
                 "root_end_turn_on_replan": 1, "end_turn_deferred": 2, "end_turn_after_defer": 1,
                 "goal_turns_finished": 1, "goals_achieved": 1}
        row = {"end_turn_proposed": [1, 5, 0, 0, 0], "end_turn_selected": [1, 2, 0, 0, 0],
               "end_turn_executed": [1, 0, 0, 0, 0]}
        rates = end_turn_summary([row], actor)
        self.assertEqual(rates["end_turn_proposed"], row["end_turn_proposed"])
        self.assertEqual(rates["end_turn_executed"], row["end_turn_executed"])
        self.assertEqual(rates["non_end_actions_per_turn"], 3.)
        self.assertEqual(rates["root_end_turn_on_replan_rate"], .5)
        self.assertEqual(rates["end_turn_after_defer_rate"], .5)

    def test_warmed_metal_counters_exclude_prior_runs(self):
        shape = dict.fromkeys(SHAPE_KEYS, 1)
        previous = {"compiles": 3, "compile_seconds": 1., "prep_seconds": 1., "submit_seconds": 1.,
                    "wait_seconds": 1., "readback_seconds": 1., "shape_profiles": [
                        {**shape, "dispatches": 15, "prep_seconds": 2.0},
                    ]}
        current = {**previous, "submit_seconds": 4., "shape_profiles": [
            {**shape, "dispatches": 30, "prep_seconds": 4.0},
        ]}
        delta = metal_delta(current, previous)
        self.assertEqual(delta["compiles"], 0)
        self.assertEqual(delta["submit_seconds"], 3.)
        self.assertEqual(delta["sequence_dispatches"], 15)
        self.assertEqual(delta["shape_profiles"][0]["prep_seconds"], 2.)

    def test_warmed_metal_gpu_counters_preserve_timing_configuration(self):
        shape = dict.fromkeys(SHAPE_KEYS, 1)
        timing = {"enabled": True, "stride": 16, "method": "command_buffer", "timed_dispatches": 1,
                  "timeline_seconds": 0.125}
        previous = {"compiles": 1, "compile_seconds": 1., "prep_seconds": 1., "submit_seconds": 1.,
                    "wait_seconds": 1., "readback_seconds": 1., "gpu_timing": timing, "shape_profiles": [
                        {**shape, "dispatches": 16, "gpu_timing": timing},
                    ]}
        cumulative = {**timing, "timed_dispatches": 3, "timeline_seconds": 0.625}
        current = {**previous, "gpu_timing": cumulative, "shape_profiles": [
            {**shape, "dispatches": 48, "gpu_timing": cumulative},
        ]}
        delta = metal_delta(current, previous)
        expected = {**timing, "timed_dispatches": 2, "timeline_seconds": 0.5}
        self.assertEqual(delta["gpu_timing"], expected)
        self.assertEqual(delta["shape_profiles"][0]["gpu_timing"], expected)
        self.assertEqual(delta["sequence_dispatches"], 32)
