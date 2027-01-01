import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_fork_arena import PLAY, paths, seeds
from long_fork_data import SHARDS, STUDY
from long_school import DATA, RUN


class Arena(unittest.TestCase):
    def test_checkpoint_assignments(self):
        actor, head = paths("base")
        self.assertEqual(paths("prior"), (DATA / "student", head))
        self.assertEqual(paths("c2_policy"), (STUDY / "c2/policy", head))
        self.assertEqual(paths("c2_own"), (actor, STUDY / "c2/own/readout.pt"))
        self.assertEqual(
            paths("c1_policy+c2_reply"),
            (STUDY / "c1/policy", STUDY / "c2/reply/readout.pt"),
        )
        self.assertEqual(head, RUN / "readout.pt")
        with self.assertRaises(ValueError):
            paths("c1_ready")

    def test_disjoint_reproducible_manifests(self):
        with TemporaryDirectory() as work, patch("long_fork_arena.ARENA", Path(work)):
            seen = {i for base, n in SHARDS.values() for i in range(base, base + n)}
            for panel, (_, n) in PLAY.items():
                p = seeds(panel)
                self.assertEqual(p, seeds(panel))
                fresh = json.loads(p.read_bytes())["seeds"]
                self.assertEqual(len(fresh), n)
                self.assertTrue(all(r["tribe1"] and r["tribe2"] for r in fresh))
                self.assertTrue(seen.isdisjoint(r["seed"] for r in fresh))
                seen.update(r["seed"] for r in fresh)
                fresh[0]["seed"] = -1
                p.write_text(json.dumps({"seeds": fresh}))
                with self.assertRaises(ValueError):
                    seeds(panel)
