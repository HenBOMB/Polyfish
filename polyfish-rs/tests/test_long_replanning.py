import unittest

from long_replanning import cheapest_cover, continuation, shared_prefix, stability

A, B, C = [2, 1, 2, 192], [2, 3, 4, 192], [2, 3, 5, 192]
END = [10, 121, 121, 192]


def match(turns):
    return {
        "seed": 1,
        "seat": 1,
        "metrics": {"actions": sum(used for plans in turns for _, used in plans)},
        "traces": [
            {"turn": i, "plan": path, "used": used}
            for i, plans in enumerate(turns)
            for path, used in plans
        ],
        "turn_details": [
            {"turn": i, "seat": 1, "orders": [], "initially_met": []}
            for i in range(len(turns))
        ],
        "outcome": {},
    }


class ReplanTests(unittest.TestCase):
    def test_only_shared_prefix_alternatives_can_change_margin(self):
        plan = [A, B, END]
        tier = [{"path": plan, "score": 1}, {"path": [B, A, END], "score": 10}]
        self.assertEqual(continuation(tier, plan, 1), ("only_one", None))
        tier.append({"path": [A, B, C, END], "score": 2})
        self.assertEqual(continuation(tier, plan, 1), ("consensus", None))
        tier.append({"path": [A, C, END], "score": 3})
        self.assertEqual(continuation(tier, plan, 1), ("split", -1))

    def test_stop_pair_at_first_different_action(self):
        old = match([[([A, B, END], 3)], [([C, END], 2)]])
        new = match(
            [[([A, B, END], 1), ([C, END], 1), ([END], 1)], [([C, END], 1), ([END], 1)]]
        )
        slots, stats = shared_prefix([old], [new])
        self.assertEqual(stats["shared_turn_starts"], 1)
        self.assertEqual(stats["attempted"], 1)
        self.assertEqual(stats["diverge_action_2"], 1)
        self.assertEqual(slots[(1, 1, 0, 0)], [(1, [A, B, END], False)])

    def test_no_cross_turn_reordering_credit(self):
        g = match([[([A, B, END], 1), ([END], 1)], [([B, END], 1), ([END], 1)]])
        stats = stability([g])["agreement"]
        self.assertEqual(stats["old_next_later_in_turn"], 0)
        self.assertEqual(stats["proposed_next"], 2)
        self.assertEqual(stats["same_next"], 1)
        self.assertEqual(stats["same_non_end"], 0)

    def test_hindsight_can_choose_a_shorter_first_commitment(self):
        self.assertEqual(cheapest_cover([2, 4, 1, 1, 1], 5), 2)
        self.assertEqual(cheapest_cover([2, 4, 1, 1, 1], 1), 5)
