"""Full-turn continuity, provenance and held-out seed barriers."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from latent_search.targets import prepare, roots, run

A = [2, 1, 2, 192]
B = [2, 1, 3, 192]
E = [10, 121, 121, 192]


def game(seed, seat, result=1):
    return {
        "seed": seed,
        "seat": seat,
        "terminal": True,
        "results": [result, -result],
        "metrics": {"actions": 2},
        "turn_details": [{"turn": 0, "seat": seat}],
        "traces": [
            {"turn": 0, "plan": [A, E], "used": 1},
            {"turn": 0, "plan": [E], "used": 1},
        ],
    }


def line(path, score=1):
    return {
        "path": path,
        "key": 1,
        "n": sum(a[0] != 10 for a in path),
        "real": {"used": len(path), "key": 1, "prefix": score},
    }


def row(seed=1, seat=1, ply=0):
    plans = [[A, E], [B, E]] if ply == 0 else [[E]]
    return {
        "id": [seed, seat, 0, ply],
        "tie": len(plans),
        "lines": [line(p) for p in plans],
        "rerank_eligible": ply == 0,
        "long_scores": [0.1, 0.3] if ply == 0 else None,
        "training": {
            "state": [0.0] * 12,
            "ready": [0.0] * 16,
            "legal": [A, B, E],
            "features": [[0.0] * 48 for _ in range(3)],
        },
    }


def source(path, seed):
    path.mkdir()
    (path / "teacher.json").write_text(
        json.dumps(
            {
                "games": [game(seed, 1), game(seed, 2)],
                "config": {
                    "kind": "metal",
                    "burst": 1,
                    "full_strategist": True,
                    "might": True,
                    "rerank": True,
                },
                "usage": {"source": "long1", "device": "mps"},
                "sha256": {},
                "binary_sha256": "x",
            }
        )
    )
    (path / "follow.jsonl").write_text(
        "".join(json.dumps(row(seed, seat, ply)) + "\n" for seat in (1, 2) for ply in (0, 1))
    )


class Tests(unittest.TestCase):
    def test_seat_and_whole_turn(self):
        r, seeds = roots([game(1, 1), game(1, 2)])
        assert seeds == {1}
        assert r[1, 1, 0, 0][1] == 1
        assert r[1, 2, 0, 0][1] == -1
        bad = game(1, 1)
        bad["traces"][1]["plan"] = [A]
        bad["terminal"] = False
        with self.assertRaisesRegex(ValueError, "incomplete turn"):
            roots([bad, game(1, 2)])

    def test_preferences_mask_ties_and_bad_replay(self):
        x = row()
        result = prepare(x, [A, E], 1, Counter())
        policy = result["targets"]["policy"]
        assert policy["indices"] == [0, 1]
        assert policy["probabilities"][1] > policy["probabilities"][0]
        self.assertAlmostEqual(sum(policy["probabilities"]), 1)
        x["long_scores"] = [0.1, 0.1]
        assert prepare(x, [A, E], 1, Counter())["targets"]["policy"] is None
        x["long_scores"] = [0.1, 0.3]
        x["lines"][1]["real"]["used"] = 1
        assert prepare(x, [A, E], 1, Counter())["targets"]["policy"] is None

    def test_full_converter_and_seed_barriers(self):
        tmp_path = Path(tempfile.mkdtemp())
        train, valid = tmp_path / "train", tmp_path / "valid"
        source(train, 1)
        source(valid, 2)
        reserved = tmp_path / "reserved.json"
        reserved.write_text(json.dumps({"seeds": [{"seed": 3}]}))
        manifest = run(train, valid, tmp_path / "out", [reserved])
        assert manifest["splits"]["train"]["counts"]["policy_rows"] == 2
        rows = [json.loads(x) for x in (tmp_path / "out/train.jsonl").read_text().splitlines()]
        assert rows[2]["targets"]["value"] == -1
        with self.assertRaisesRegex(ValueError, "overlap"):
            run(train, train, tmp_path / "bad", [reserved])
        reserved.write_text(json.dumps({"seeds": [{"seed": 1}]}))
        with self.assertRaisesRegex(ValueError, "reserved"):
            run(train, valid, tmp_path / "bad2", [reserved])

    def test_teacher_provenance_mismatch(self):
        tmp_path = Path(tempfile.mkdtemp())
        train, valid = tmp_path / "train", tmp_path / "valid"
        source(train, 1)
        source(valid, 2)
        p = valid / "teacher.json"
        d = json.loads(p.read_text())
        d["binary_sha256"] = "other"
        p.write_text(json.dumps(d))
        reserved = tmp_path / "reserved.json"
        reserved.write_text('{"seeds": []}')
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            run(train, valid, tmp_path / "out", [reserved])

    def test_no_unmatched_or_duplicate_panel(self):
        tmp_path = Path(tempfile.mkdtemp())
        train, valid = tmp_path / "train", tmp_path / "valid"
        source(train, 1)
        source(valid, 2)
        p = train / "follow.jsonl"
        p.write_text(p.read_text() + json.dumps(row()) + "\n")
        reserved = tmp_path / "reserved.json"
        reserved.write_text('{"seeds": []}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run(train, valid, tmp_path / "out", [reserved])
        assert not (tmp_path / "out/train.jsonl").exists()


if __name__ == "__main__":
    unittest.main()
