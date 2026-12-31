"""Rebuild finalists on archived long1 games, or replace only the eligible tie-break with engine replay."""

import argparse
import hashlib
import json
from pathlib import Path

from goal_executor import SPLITS, request
from long_executor import FROZEN_GENERATOR, RUN


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(split, label):
    path = RUN / split / f"{label}.json"
    original = json.loads(path.read_bytes())
    cfg = original["config"]
    if (
        (original["base"], original["maps"]) != SPLITS[split]
        or original["rank"] != "full"
        or not (cfg["audit"] and cfg["rerank"] and cfg["binary"])
        or original["generator_sha256"] != FROZEN_GENERATOR
        or sha(Path(cfg["generator"])) != FROZEN_GENERATOR
    ):
        raise ValueError(f"{path} must be a complete frozen-generator long1 match")
    return path, original


def run(split, label, reference):
    path, original = source(split, label)
    variant = "reference" if reference else "follow"
    target = path.with_stem(f"{label}_{variant}")
    if target.exists():
        raise FileExistsError(target)
    cfg = dict(original["config"], rerank=False, overlap=False, binary=False, reference=reference)
    if not reference:
        cfg.update(follow=str(path), panel=str(target.with_suffix(".jsonl")))
    result = request(split, cfg, workers=original["workers"])
    if not reference:
        if result["games"] != original["games"]:
            raise ValueError(f"{split} diverged from recorded histories")
        for key in ("roots", "actions", "plans", "accepted", "attempts", "revealed", "rows", "fights"):
            if result["performance"][key] != original["performance"][key]:
                raise ValueError(f"mismatched {key}")
        result.pop("games")
    result.update(source_sha256=sha(path), generator_sha256=FROZEN_GENERATOR)
    with target.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
    print(split, variant, result["performance"]["roots"], "roots", round(result["elapsed"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=list(SPLITS))
    p.add_argument("--label", default="bmguard")
    p.add_argument(
        "--reference", action="store_true", help="play fresh games using the existing engine tiebreak"
    )
    args = p.parse_args()
    for name in args.splits:
        run(name, args.label, args.reference)
