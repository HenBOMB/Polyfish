import unittest

from long_halving import Value, interleave, search
from long_halving_report import Trie, paired_intervals, replay


def action(index):
    return 2, index, 11, 192


class SequentialElimination(unittest.TestCase):
    def test_equal_quotas_then_reallocate_and_account_once(self):
        def children(path):
            return list(map(action, range(6))) if len(path) < 3 else []

        for method, n, slots in [("half", 3, 2), ("third", 4, 1)]:
            visited = []

            def evaluate(p, visited=visited):
                self.assertNotIn(p, visited)
                self.assertTrue(len(p) == 1 or p[:-1] in visited)
                visited.append(p)
                return Value(p[0][1] + p[-1][1], 0 if len(p) == 3 else None)

            result = search(children, evaluate, 18, method, width=6)
            self.assertEqual(len(result.evaluated), 18)
            self.assertEqual(result.evaluated, tuple(visited))
            self.assertEqual(result.allocations[0], (1,) * 6)
            shares = [a for a in result.allocations[1] if a]
            self.assertEqual(len(shares), n)
            self.assertEqual(min(shares), slots)
            self.assertLessEqual(max(shares) - min(shares), 1)
            self.assertEqual(result.plan[0], action(5))

    def test_twelve_to_six_or_eight_after_equal_round(self):
        def children(path):
            if not path:
                return list(map(action, range(12)))
            return [action(41)] if len(path) < 3 else []

        def forecast(p):
            return Value(p[0][1], 0 if len(p) == 3 else None)

        for arm, left in [("half", 6), ("third", 8)]:
            result = search(children, forecast, 36, arm)
            self.assertEqual(result.allocations[0], (1,) * 12)
            self.assertEqual(sum(result.allocations[1]), left)

    def test_ragged_queues_recycle_unused_slots(self):
        self.assertEqual(interleave([[1], [2, 4], [3, 5, 6]], 6), [1, 2, 3, 4, 5, 6])
        self.assertEqual(interleave([[1], [2], [3]], 2), [1, 2])

    def test_exact_cost_replay_can_leave_a_partial_turn(self):
        x, y, z = map(action, range(3))
        tree = Trie(
            [((x, z), 0), ((y, z, z), 0)],
            {(x,): 1, (x, z): 2, (y,): 3, (y, z): 4, (y, z, z): 5},
        )
        schedules = ("beam", "half", "third")
        initial = [
            search(tree.children, tree.evaluate, 5, arm, width=1) for arm in schedules
        ]
        self.assertEqual([len(s.evaluated) for s in initial], [4, 5, 5])
        cap = min(len(s.evaluated) for s in initial)
        replayed = [
            search(tree.children, tree.evaluate, cap, arm, width=1) for arm in schedules
        ]
        for before, after in zip(initial, replayed, strict=True):
            self.assertEqual(before.evaluated[:cap], after.evaluated)
        self.assertEqual(replayed[0].plan, (y, z, z))
        self.assertEqual(replayed[1].plan, (x, z))
        self.assertIsNone(search(tree.children, tree.evaluate, 3, "beam", width=1).plan)

    def test_goal_before_strength_and_budget_before_future_scores(self):
        a, b, c = map(action, range(3))
        lines = [((a,), 3), ((b,), 2), ((c, b), 400)]
        tree = Trie(lines, {(a,): -30, (b,): 80, (c,): 90, (c, b): 2})
        for method in ("beam", "half", "third"):
            short = search(tree.children, tree.evaluate, 3, method)
            self.assertEqual(short.plan, (a,))
            self.assertEqual(
                search(tree.children, tree.evaluate, 4, method).plan, (c, b)
            )
            self.assertEqual(
                search(tree.children, tree.evaluate, 3, method, stop=Value(0, 9)).plan,
                (),
            )
            with self.assertRaises(ValueError):
                search(tree.children, tree.evaluate, 2, method)

    def test_future_labels_archive_rank_and_unvisited_keys_cannot_select(self):
        lines = []
        for i in range(6):
            path = [action(i), action(1), action(0), (10, 121, 121, 192)]
            lines.append(
                {
                    "path": path,
                    "n": 3,
                    "key": 1,
                    "score": i,
                    "real": {"used": 4, "key": 1, "value": i},
                }
            )
        row = {"id": [1, 2, 3, 0], "lines": lines}
        scalar = list(range(18))
        baseline = replay(row, scalar, 4)
        for line in lines:
            line.update(real={"used": 0, "key": 0, "value": 1000}, score=-1000)
        lines[0]["key"] = 1000000
        lines.reverse()
        altered = replay(row, scalar, 4)
        self.assertNotEqual(altered["full"], baseline["full"])
        for method in ("beam", "half", "third"):
            self.assertEqual(altered[method]["plan"], baseline[method]["plan"])

    def test_map_clusters_remain_paired(self):
        rows = [
            {
                "id": [seed],
                "beam": {"same": False, "optimal": True},
                "half": {"same": True, "optimal": False},
            }
            for seed in [11, 11, 11, 24]
        ]
        self.assertEqual(
            paired_intervals(rows, "half", 100), [[1.0, 1.0], [-1.0, -1.0]]
        )


if __name__ == "__main__":
    unittest.main()
