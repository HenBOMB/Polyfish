import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_adaptive_arena import (
    CONFIRM,
    actor_check,
    confirmation,
    matched_orders,
    replay_check,
    report,
    settings,
)


def game(actions, completed):
    traces = []
    turns = []
    for i, (action, met) in enumerate(zip(actions, completed, strict=True)):
        traces.append(
            {"turn": i, "plan": [[action, 0, 0, 0], [10, 0, 0, 0]], "used": 2}
        )
        turns.append(
            {
                "turn": i,
                "seat": 1,
                "orders": [[2, 0, 1]],
                "initially_met": [False],
                "completed": [met],
            }
        )
    return {"seat": 1, "traces": traces, "turn_details": turns}


class ArenaTests(unittest.TestCase):
    def test_comparison_stops_after_first_changed_turn(self):
        a = game([1, 2, 3], [True, False, True])
        b = game([1, 3, 1], [True, True, False])
        self.assertEqual(
            matched_orders([a], [b]), {"eligible": 1, "gained": 1, "lost": 0}
        )
        self.assertEqual(
            matched_orders([b], [a]), {"eligible": 1, "gained": 0, "lost": 1}
        )
        self.assertEqual(
            matched_orders([a], [a]), {"eligible": 0, "gained": 0, "lost": 0}
        )
        b["turn_details"][1]["initially_met"] = [True]
        with self.assertRaises(ValueError):
            matched_orders([a], [b])

    def test_ignores_only_unexecuted_suffix_on_replay(self):
        def sample(suffix):
            g = game([1], [True])
            g.update(seed=7, outcome={}, results=[1, -1])
            g["traces"][0].update(plan=[[1, 0, 0, 0], [suffix, 0, 0, 0]], used=1)
            g["traces"].append({"turn": 0, "plan": [[10, 0, 0, 0]], "used": 1})
            return {"games": [g], "usage": {"steps": {"1": 10}}, "elapsed": 0.1}

        a, b = sample(2), sample(3)
        check = replay_check(a, b)
        self.assertEqual((check["same_play"], check["same_records"]), (1, 0))
        b["games"][0]["traces"][0]["used"] = 2
        self.assertEqual(replay_check(a, b)["same_play"], 0)

    def test_actor_identity(self):
        actors = {}
        base = {"actor.f32": "base", "active_actor": "base"}
        student = dict(base, active_actor="student")
        actor_check("energy", base, actors)
        actor_check("student", student, actors)
        actor_check("student", student, actors)
        for arm, bad in [
            ("base", student),
            ("student", base),
            ("student", dict(base, active_actor="different")),
        ]:
            with self.assertRaises(ValueError):
                actor_check(arm, bad, actors)

    def test_new_map_cohorts_keep_ordered_pairings(self):
        same_tribes = [{"seed": i, "tribe1": str(i), "tribe2": "y"} for i in range(100)]
        with patch("long_adaptive_arena.manifest", return_value=same_tribes):
            panels = [confirmation(panel) for panel in CONFIRM]
            seeds = {row["seed"] for panel in panels for row in panel}
            self.assertEqual(len(seeds), 300)
            self.assertTrue(seeds.isdisjoint(range(100)))
            for panel in panels:
                self.assertEqual(
                    [r["tribe1"] for r in panel], [str(i) for i in range(100)]
                )
        with (
            patch("long_adaptive_arena.manifest", return_value=same_tribes[:-1]),
            self.assertRaises(ValueError),
        ):
            confirmation("confirm1")
        self.assertEqual(settings("energy", "might"), settings("energy", "confirm2"))

    def test_invalid_cohorts(self):
        for panels, arms in [
            (["might", "guard1"], ["base"]),
            (["might", "confirm1"], ["base"]),
            (["guard2", "confirm1"], ["base"]),
            (["guard2", "guard2"], ["base"]),
            (["might"], ["base", "base"]),
            (["might"], ["student"]),
        ]:
            with self.assertRaises(ValueError):
                report(panels, arms)

    def test_original_search_unchanged(self):
        base = settings("base", "might")
        self.assertEqual(settings("single", "might"), dict(base, burst=1))
        self.assertEqual(
            settings("energy", "might"),
            dict(base, burst=5, adaptive="energy", energy_margin=0.05),
        )
        self.assertEqual(
            settings("consensus", "might"), dict(base, burst=5, adaptive="consensus")
        )
        student = settings("student", "might")
        self.assertNotEqual(base["directory"], student["directory"])
        self.assertEqual(dict(student, directory=base["directory"]), base)
        self.assertFalse(settings("energy", "guard1")["full_strategist"])
