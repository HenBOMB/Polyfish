import json
import tempfile
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import torch

from long_fork_backup import Backup, backup, ranking, reply_comparison
from long_halving_panel import prefixes


def panel():
    row = {"id": [16, 1, 0, 0], "tie": 4, "lines": [], "downstream": {"branches": []}}
    for i, plan in enumerate([(1, 4, 5), (1, 4, 7), (2, 5, 6), (3, 5)]):
        path = [[2, a, 11, 0] for a in plan] + [[10, 121, 121, 192]]
        row["lines"].append(
            {
                "path": path,
                "n": len(plan),
                "key": 3,
                "real": {"used": len(path), "key": 3, "prefix": 0.1},
            }
        )
        row["downstream"]["branches"].append(
            {
                "line": i,
                "legal": True,
                "terminal": False,
                "used": len(path),
                "own": path,
                "key": 4,
                "value": [0.2, 0.6, 0.4, -0.5][i],
            }
        )
    return row


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.row = panel()
        self.index = {p: i for i, p in enumerate(prefixes(self.row))}
        self.stats = Counter()

    def test_shared_prefix_gets_best_observed_completion(self):
        groups = backup(self.row, self.index, self.stats)
        self.assertEqual(self.stats["repeated_openings"], 1)
        self.assertEqual([d for _, d, _, _ in groups], [1, 2])
        self.assertEqual(groups[0][3], [0.6, 0.4, -0.5])
        self.assertEqual(groups[1][3], [0.6, 0.4])
        self.assertEqual(len(set(groups[0][2])), 3)

    def test_incomplete_hidden_terminal_or_different_goals_excluded(self):
        forks = self.row["downstream"]["branches"]
        for field, value in [("legal", False), ("terminal", True), ("key", 2)]:
            row = panel()
            row["downstream"]["branches"][2][field] = value
            self.assertEqual(len(backup(row, self.index, Counter())), 1)
        self.row["lines"][2]["real"]["prefix"] = None
        forks[3]["terminal"] = True
        self.assertEqual(backup(self.row, self.index, self.stats), [])

    def test_rank_penalizes_a_reversed_decisive_fork_and_skips_ties(self):
        labels = torch.tensor([[0.5, 0.1, 0.1], [0.2, 0.2, 0.7], [0.11, 0.1, 0.0]])
        pred = torch.tensor([[0.1, 0.5, 0.9]] * 3, requires_grad=True)
        mask = torch.tensor([[True, True, False]] * 3)
        loss = ranking(pred, labels, mask)
        self.assertGreater(float(loss[0].detach()), float(loss[2].detach()))
        self.assertGreater(float(loss[0].detach()), float(ranking(-pred, labels, mask)[0].detach()))
        self.assertEqual(float(loss[1].detach()), 0)
        loss.sum().backward()
        self.assertEqual(float(pred.grad[:, 2].abs().sum()), 0)
        self.assertEqual(float(pred.grad[1].abs().sum()), 0)

    def test_matched_comparison_excludes_missing_forecasts(self):
        trials = []
        for i in range(2):
            trial = {
                "id": self.row["id"][:2] + [i, 0],
                "arms": {
                    "parent": {"half": {"plan": self.row["lines"][2]["path"][:-1]}},
                    "candidate": {
                        "half": {"plan": self.row["lines"][1]["path"][:-1] if i else None}
                    },
                },
            }
            trials.append(trial)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, log = folder / "raw.jsonl", folder / "arms.jsonl"
            source.write_text(
                "".join(json.dumps(dict(self.row, id=t["id"])) + "\n" for t in trials)
            )
            log.write_text("".join(json.dumps(t) + "\n" for t in trials))
            report = reply_comparison(source, log, folder / "opening.json")
        self.assertEqual(report["shared"], 1)
        self.assertAlmostEqual(report["arms"]["parent"]["half"]["paired_regret"], 0.2)
        self.assertEqual(report["arms"]["candidate"]["half"]["paired_hits"], 1)

    def test_common_shift_and_ragged_padding_have_no_gradient(self):
        data = Backup.__new__(Backup)
        data.mask = torch.tensor([[True, True, True], [True, True, False]])
        data.labels = torch.tensor([[0.1, 0.5, 0.3], [0.9, 0.3, 0.0]])
        pred = torch.tensor([[0.5, 0.7, 0.1], [1.0, 0.1, 5.0]], requires_grad=True)
        rows = torch.arange(2)
        gaps = data.loss(pred, rows)
        data.labels[0] += 3
        torch.testing.assert_close(gaps, data.loss(pred, rows))
        gaps.mean().backward()
        self.assertEqual(float(pred.grad[1, 2]), 0.0)
        torch.testing.assert_close(pred.grad.sum(1), torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
