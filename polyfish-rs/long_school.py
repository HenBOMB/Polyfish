"""Collect verified, single-action GPU decisions on dedicated development maps."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from goal_executor import OUT, ROOT, SPLITS, request
from long_executor import RUN, stream
from long_regret import trace_index
from long_seed_arena import CHECKPOINT, GENERATOR, config, digest, manifest
from long_spatial import Reranker

DATA = RUN / "continuation_targets"
SETS = {"train": (98701000, 72), "valid": (98702000, 24)}
BINARY = ROOT / "target/release/world_pilot"


def setup(split):
    name = "school_" + split
    base, n = SETS[split]
    seeds = set(range(base, base + n))
    assert seeds.isdisjoint(row["seed"] for row in manifest())
    for key, (other, count) in SPLITS.items():
        if key != name:
            assert seeds.isdisjoint(range(other, other + count))
    SPLITS[name] = SETS[split]
    folder = DATA / split
    folder.mkdir(exist_ok=True, parents=True)
    return name, folder, n


def weights():
    return {
        p.name: digest(p)
        for p in (GENERATOR, OUT / "actor.f32", RUN / "readout.pt", CHECKPOINT)
    }


def collect(split):
    name, folder, n = setup(split)
    target = folder / "teacher.json"
    if target.exists():
        raise FileExistsError(target)
    cfg = dict(config("latent", "might"), burst=1)
    actor = digest(BINARY)
    data = stream(name, cfg, n, "full")
    assert (
        len(data["games"]) == 2 * n
        and len(trace_index(data["games"])) == data["performance"]["roots"]
    )
    data.update(sha256=weights(), binary_sha256=actor)
    with target.open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
    print(split, n, data["performance"]["roots"], data["elapsed"], flush=True)


def rescore(source, target, roots):
    rank = Reranker("full", OUT)
    stats = {"rows": 0, "ranked": 0, "ties": 0}
    with source.open() as f, target.open("x") as out:
        while lines := [json.loads(line) for _, line in zip(range(128), f)]:
            active = [
                {
                    "packed": r["packed"],
                    "lines": r["lines"][: r["tie"]],
                    "tie": r["tie"],
                }
                for r in lines
                if r["rerank_eligible"]
            ]
            scored = iter(rank.choose(active, with_scores=True) if active else [])
            for r in lines:
                trace, orders = roots.pop(tuple(r["id"]))
                assert orders == r["orders"] and trace["used"] == 1
                paths = [line["path"] for line in r["lines"][: r["tie"]]]
                played = paths.index(trace["plan"])
                r.pop("packed", None)
                r["long_scores"] = None
                if r["rerank_eligible"]:
                    chosen, values = next(scored)
                    r["long_scores"] = [float(s) for s in values]
                    if paths[chosen] != trace["plan"]:
                        if values[chosen] - values[played] > 1e-5:
                            raise ValueError(f"rescoring mismatch at {r['id']}")
                        stats["ties"] += 1
                    stats["ranked"] += 1
                else:
                    assert played == 0
                print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=out)
                stats["rows"] += 1
            assert next(scored, None) is None
    assert not roots
    return stats


def replay(split):
    name, folder, n = setup(split)
    source = folder / "teacher.json"
    data = json.loads(source.read_bytes())
    if data["sha256"] != weights() or data["config"] != dict(
        config("latent", "might"), burst=1
    ):
        raise ValueError("wrong teacher or model")
    target = folder / "follow.jsonl"
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=folder) as temp:
        raw = Path(temp) / "raw.jsonl"
        cfg = dict(
            data["config"],
            follow=str(source),
            panel=str(raw),
            rerank=False,
            overlap=False,
            binary=False,
            training_rows=True,
        )
        check = request(name, cfg, games=n)
        if check["games"] != data["games"]:
            raise ValueError("teacher trajectory mismatch")
        labeled = Path(temp) / "scored.jsonl"
        stats = rescore(raw, labeled, trace_index(data["games"]))
        assert (
            stats["rows"] == data["performance"]["roots"]
            and stats["ranked"] == data["usage"]["roots"]
        )
        stats.update(
            source_sha256=digest(source),
            panel_sha256=digest(labeled),
            binary_sha256=digest(BINARY),
        )
        labeled.rename(target)
    (folder / "replay.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(split, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["collect", "replay"])
    p.add_argument("splits", nargs="+", choices=SETS)
    args = p.parse_args()
    for part in args.splits:
        (collect if args.op == "collect" else replay)(part)
