"""Audit disjoint training histories and selected checkpoints without scoring new games."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from long_fork_data import SHARDS, STUDY, reserve
from long_school import digest


def read(path):
    return json.loads(path.read_bytes())


def metrics(path):
    with path.open() as f:
        return list(map(json.loads, f))


def forecast(block, tag):
    folder = STUDY / block / tag
    result = read(folder / "summary.json")
    rows = metrics(folder / "metrics.jsonl")
    winner = result["selected"]
    if (
        winner != rows[winner["epoch"]]
        or winner["objective"] > min(r["objective"] for r in rows) + 1e-6
    ):
        raise ValueError(f"{folder} selection mismatch")
    if result["sha256"] != digest(folder / "readout.pt") or result[
        "parent_sha256"
    ] != digest(Path(result["parent"])):
        raise ValueError("unexpected readout identity")
    return {
        "maps": len(result["fit_maps"]),
        "epoch": winner["epoch"],
        "last": result["last_epoch"],
        "reason": result["reason"],
        "train_loss": winner["train"]["loss"],
        "valid_loss": winner["valid"]["loss"],
        "objective": winner["objective"],
        "validation": {k: winner["valid"][k] for k in ("own", "reply")},
        "elapsed_s": rows[-1]["elapsed_s"],
        "sha256": result["sha256"],
    }


def policy(folder):
    manifest = read(folder / "manifest.json")
    logs = metrics(folder / "metrics.jsonl")
    selected = manifest["selected_epoch"]
    row = logs[selected]
    return {
        "selected": selected,
        "last": logs[-1]["epoch"],
        "sha256": digest(folder / "actor.f32"),
        **{
            split: {k: v for k, v in row[split].items() if k != "by_map"}
            for split in ("train", "valid")
        },
    }


def ledger(blocks, cycles):
    reserve()
    counts = Counter()
    records = {}
    ids = set()
    for name in [f"train{i:02d}" for i in range(1, blocks + 1)] + ["valid", "test"]:
        folder = STUDY / name
        info = read(folder / "replay.json")
        teacher = read(folder / "teacher.json")
        if info["source_sha256"] != digest(folder / "teacher.json"):
            raise ValueError("changed trajectory")
        ids.add(
            (
                info["binary_sha256"],
                teacher["binary_sha256"],
                tuple(sorted(teacher["sha256"].items())),
            )
        )
        base, n = SHARDS[name]
        expected = [(seed, side) for seed in range(base, base + n) for side in (1, 2)]
        if [(g["seed"], g["seat"]) for g in teacher["games"]] != expected:
            raise ValueError("invalid study panel")
        record = {k: v for k, v in info.items() if not k.endswith("sha256")}
        policy_data = torch.load(
            folder / "policy.pt", map_location="cpu", weights_only=True
        )
        if policy_data["source"]["panel_sha256"] != info["panel_sha256"] or policy_data[
            "seeds"
        ] != list(range(base, base + n)):
            raise ValueError("unmatched policy cache")
        record.update(
            policy_rows=len(policy_data["length"]),
            maps=n,
            games=len(expected),
            turns=sum(len(g["turn_details"]) for g in teacher["games"]),
            collection_s=teacher["elapsed"],
        )
        if info["rows"] != sum(g["metrics"]["actions"] for g in teacher["games"]):
            raise ValueError("incomplete actor history")
        records[name] = record
        if name.startswith("train"):
            counts.update(record)
    if len(ids) != 1:
        raise ValueError("mixed teacher or labeling builds")
    result = {
        "training": dict(counts),
        "shards": records,
        "readouts": {},
        "policies": {},
        "readiness": {},
    }
    for c in cycles:
        result["readouts"][c] = {
            tag: forecast(c, tag)
            for tag in ("own", "reply")
            if (STUDY / c / tag).exists()
        }
        if (STUDY / c / "ready").exists():
            manifest = read(STUDY / c / "ready/manifest.json")
            result["readiness"][c] = {
                k: v["selected"] for k, v in manifest["arms"].items()
            }
    for c in ("c1", "anchored", "extended"):
        if (STUDY / c / "policy" / "manifest.json").exists():
            result["policies"][c] = policy(STUDY / c / "policy")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", type=int, required=True)
    p.add_argument("cycles", nargs="+")
    args = p.parse_args()
    data = ledger(args.blocks, args.cycles)
    (STUDY / "ledger.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    print(data["training"])
