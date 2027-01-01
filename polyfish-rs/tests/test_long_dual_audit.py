import copy
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import long_dual_audit as audit


def game(seat, move=1, result=1):
    grade = {
        "seat": seat,
        "turn": 1,
        "orders": [[1, 2, 3]],
        "initially_met": [False],
        "completed": [True],
    }
    return {
        "seed": 42,
        "seat": seat,
        "terminal": True,
        "results": [result, -result],
        "metrics": {"actions": 2, "turns": 1},
        "traces": [{"turn": 1, "plan": [[move, 2, 3], [10, 0, 0]], "used": 2}],
        "turn_details": [grade],
    }


def sample(cap=None):
    usage = {"roots": 2, "steps": {"1": 12}}
    if cap is not None:
        usage["budget"] = {"cap": cap, "eligible": 3, "bypassed": 1}
    return {
        "maps": 1,
        "games": [game(1), game(2)],
        "performance": {"roots": 2},
        "usage": usage,
        "sha256": {"cap": cap},
    }


class DualAuditTests(unittest.TestCase):
    def test_validate_and_cap(self):
        data = sample(10)
        audit.validate(data, [(42, 1), (42, 2)])
        broken = copy.deepcopy(data)
        broken["usage"]["budget"]["eligible"] = 4
        with self.assertRaisesRegex(ValueError, "accounting"):
            audit.validate(broken, [(42, 1), (42, 2)])
        broken = copy.deepcopy(data)
        broken["usage"]["steps"] = {"1": 21}
        with self.assertRaisesRegex(ValueError, "cap exceeded"):
            audit.validate(broken, [(42, 1), (42, 2)])
        with self.assertRaisesRegex(ValueError, "seat sequence"):
            audit.validate(data, [(42, 2), (42, 1)])

    def test_whole_turn_and_order_validation(self):
        a, b = game(1), game(1, move=2)
        first = audit.divergence(audit.complete_turns(a), audit.complete_turns(b))
        self.assertEqual(first["base_moves"], [[1, 2, 3], [10, 0, 0]])
        b["turn_details"][0]["orders"] = [[3, 4, 5]]
        with self.assertRaisesRegex(ValueError, "different starting orders"):
            audit.divergence(audit.complete_turns(a), audit.complete_turns(b))
        a["metrics"]["actions"] = 3
        with self.assertRaisesRegex(ValueError, "action count"):
            audit.complete_turns(a)

    def test_transitions_and_paired_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dev1").mkdir()
            base, arm = sample(), sample()
            arm["games"][0] = game(1, move=2, result=-1)
            (root / "dev1/base.json").write_text(json.dumps(base))
            (root / "dev1/other.json").write_text(json.dumps(arm))
            with patch.object(audit, "expected", return_value=[(42, 1), (42, 2)]):
                result = audit.audit(["dev1"], ["base", "other"], root)
            comparison = result["comparisons"]["other"]
            self.assertEqual(comparison["transitions"], {"L->L": 1, "W->L": 1})
            self.assertEqual(len(comparison["divergences"]), 1)
            self.assertEqual(comparison["paired_work"]["actions"]["mean_delta"], 0)


if __name__ == "__main__":
    unittest.main()
