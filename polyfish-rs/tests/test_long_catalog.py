import gzip
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_catalog import turnover


class CatalogAudit(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "split.json").write_text(json.dumps({"test": [42]}))
        (self.root / "frames").mkdir()
        self.step = [2, 7, 8, 192]
        self.attack = [1, 8, 9, 192]
        self.end = [10, 121, 121, 192]

    def count(self, turns):
        with gzip.open(self.root / "frames" / "42.jsonl.gz", "wt") as stream:
            for steps in turns:
                plies = [{"legal": moves, "chosen": 0} for moves in steps]
                row = {"type": "turn", "factual": True, "seed": 42, "turn": {"plies": plies}}
                print(json.dumps(row), file=stream)
        return turnover(self.root)

    def test_tracks_newly_available_and_chosen_actions_separately(self):
        step, attack, end = self.step, self.attack, self.end
        audit = self.count(
            [
                [[step, end], [attack, end], [end]],
                [[step, end], [end, attack]],
                [[step, attack, end], [attack, end], [end]],
                [[end]],
                [[step], [attack]],
            ]
        )
        self.assertEqual(
            audit["counts"],
            {
                "terminal_or_partial": 1,
                "turns": 4,
                "actions": 5,
                "new_actions": 1,
                "turns_playing_new": 1,
                "turns_adding_options": 2,
            },
        )
        self.assertEqual(audit["played_new"], {"attack": 1})
        self.assertEqual(audit["new_options_after"], {"step": 2})

    def test_prevents_looking_across_turns(self):
        with self.assertRaises(AssertionError):
            self.count([[[self.end], [self.attack], [self.end]]])
