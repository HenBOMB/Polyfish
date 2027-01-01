import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

import long_dual_arena as dual


class DualArenaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patch_root = patch.object(dual, "ROOT", self.root)
        self.patch_root.start()
        self.addCleanup(self.patch_root.stop)

    def test_arm_validation(self):
        file = self.root / "arms.json"
        file.write_text(json.dumps({"new": {"actor": "/tmp/model", "cap": 42}}))
        self.assertEqual(dual.arms_config()["new"]["cap"], 42)
        for spec in ({"cap": True}, {"cap": 9}, {"actor": "relative"}, {"bad": 1}):
            file.write_text(json.dumps({"new": spec}))
            with self.assertRaises(ValueError):
                dual.arms_config()
        file.write_text('{"base": {}}')
        with self.assertRaises(ValueError):
            dual.arms_config()

    def test_fresh_seeds_disjoint(self):
        blocks = [set(range(base, base + n)) for base, n in dual.FRESH.values()]
        for i, block in enumerate(blocks):
            for other in blocks[i + 1 :]:
                self.assertTrue(block.isdisjoint(other))
        dual.reserve_seeds()

    def test_manifest_rotation_and_tamper(self):
        old = [{"seed": i, "tribe1": "a", "tribe2": str(i)} for i in range(100)]
        with patch.object(
            dual,
            "manifest",
            side_effect=lambda path=None: (
                old if path is None else json.loads(path.read_text())["seeds"]
            ),
        ):
            path = dual.seeds("match2")
            self.assertEqual(json.loads(path.read_text())["seeds"][0]["tribe2"], "20")
            repeat = dual.seeds("match5")
            first = json.loads(path.read_text())["seeds"]
            second = json.loads(repeat.read_text())["seeds"]
            self.assertEqual(
                [(x["tribe1"], x["tribe2"]) for x in first],
                [(x["tribe1"], x["tribe2"]) for x in second],
            )
            path.write_text('{"seeds": []}')
            with self.assertRaises(ValueError):
                dual.seeds("match2")

    def test_stream_cap_and_immutable_resume(self):
        spec = {"cap": 7}
        with (
            patch.object(dual, "identity", return_value={"id": 1}),
            patch.object(dual, "configuration", return_value={}),
            patch.object(dual, "validate", return_value=({"ok": 1}, [])),
            patch.object(dual, "stream", return_value={}) as stream,
        ):
            dual.run("speeddev", "cap", spec)
            self.assertEqual(stream.call_args.kwargs["edge_cap"], 7)
            self.assertEqual(stream.call_args.kwargs["binary"], dual.BINARY)
            raw = (self.root / "speeddev/cap.json").read_bytes()
            dual.run("speeddev", "cap", spec)
            self.assertEqual(stream.call_count, 1)
            self.assertEqual(raw, (self.root / "speeddev/cap.json").read_bytes())
            dual.run("speeddev", "base", {})
            self.assertNotIn("edge_cap", stream.call_args.kwargs)

    def test_cap_validation(self):
        with (
            patch.object(dual, "identity", return_value={}),
            patch.object(dual, "configuration", return_value={}),
            self.assertRaisesRegex(ValueError, "edge budget"),
        ):
            dual.validate(
                {"sha256": {}, "config": {}, "games": [], "usage": {}},
                "speeddev",
                {"cap": 10},
                None,
            )

    def test_report_rejects_bad_requests_before_running(self):
        for panels, arms in [
            (["dev1", "dev1"], ["base"]),
            (["dev1", "match1"], ["base"]),
            (["dev1"], ["base", "base"]),
            (["dev1"], ["unknown"]),
        ]:
            with self.assertRaises(ValueError):
                dual.report(panels, arms, dual.BUILTINS, True)

    def test_mismatch_rejected(self):
        with (
            patch.object(dual, "identity", return_value={"id": 2}),
            patch.object(dual, "configuration", return_value={}),
            self.assertRaisesRegex(ValueError, "wrong weights"),
        ):
            dual.validate({"sha256": {"id": 1}, "config": {}}, "speeddev", {}, None)


if __name__ == "__main__":
    unittest.main()
