import unittest
from importlib.util import find_spec

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_branch_report import move_types, root, root_summary


class BranchTests(unittest.TestCase):
    def setUp(self):
        a, b, c = [2, 3, 14, 192], [2, 3, 4, 192], [1, 14, 25, 192]
        self.a, self.b, self.c = a, b, c
        self.trace = {"plan": [b], "used": 1}
        self.row = {
            "id": [1, 1, 7, 0],
            "probe": {
                "path": [a, c],
                "loss": {"stage": "generator", "depth": 2},
                "index": 0,
                "support": [1, 1],
                "options": [
                    {"action": a, "visits": 55, "goal": 20, "mean": 0.1},
                    {"action": b, "visits": 45, "goal": 20, "mean": 0.05},
                ],
            },
            "lines": [{"path": [b]}, {"path": [a]}],
            "tie": 2,
            "rerank_eligible": True,
            "engine": {"path": [a]},
        }

    def test_opening_can_survive_with_the_visited_continuation_missing(self):
        entry = root(self.row, self.trace)
        self.assertEqual((entry["stage"], entry["teacher"]), ("selection", "visits"))
        summary = root_summary([entry])
        self.assertEqual(summary["visited_line_in_finalists"], 0)
        self.assertEqual(summary["pv2"]["first_loss"], {"generator": 1})

    def test_distinguish_abandoned_opening_from_lost_goal_tie(self):
        self.row["tie"] = 1
        self.assertEqual(root(self.row, self.trace)["stage"], "goal")
        self.row["lines"].pop()
        self.row["probe"]["support"][-1] = 0
        self.assertEqual(root(self.row, self.trace)["stage"], "pruned")

    def test_no_rerank_and_equal_visit_tie(self):
        self.row["rerank_eligible"] = False
        for opt in self.row["probe"]["options"]:
            opt.update(mean=0.1, visits=50)
        entry = root(self.row, self.trace)
        self.assertEqual((entry["stage"], entry["teacher"]), ("bypassed", "tie"))

    def test_complete_turn_comparison(self):
        a, b, c = self.a, self.b, self.c
        self.assertEqual(move_types([a, b, c], [b, a, c]), "reorder")
        self.assertEqual(move_types([a, c], [b, c]), "same_attacks")
        self.assertEqual(move_types([a, c], [b]), "different_attacks")
