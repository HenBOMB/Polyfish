"""Disjoint map blocks shared by continuation, distillation and regret experiments."""

import argparse
import json
from time import perf_counter

from goal_executor import SPLITS
from long_adaptive_arena import CONFIRM
from long_executor import RUN, stream
from long_regret import trace_index
from long_school import SETS, weights
from long_seed_arena import config, digest, manifest

STUDY = RUN / "fork_study"
PILOT = STUDY / "teacher_pilot"
SHARDS = {
    "valid": (98801000, 72),
    "test": (98802000, 96),
    "smoke": (98803000, 4),
    **{f"train{i:02d}": (98810000 + 1000 * i, 72) for i in range(1, 25)},
}
PLAY = {
    "tune": (98901000, 72),
    "match1": (98902000, 120),
    "match2": (98903000, 120),
    "match3": (98904000, 120),
    "match4": (98905000, 120),
    "match6": (98907000, 120),
    "match7": (98908000, 120),
    "match8": (98909000, 120),
}


def reserve():
    used = {e["seed"] for e in manifest()}
    for base, n in (
        *SETS.values(),
        *SPLITS.values(),
        *((s, 100) for s in CONFIRM.values()),
    ):
        used.update(range(base, base + n))
    for key, block in (SHARDS | PLAY).items():
        base, n = block
        if not used.isdisjoint(range(base, base + n)):
            raise ValueError(f"overlapping seeds for {key}")
        used.update(range(base, base + n))
    SPLITS.update({"fork_" + key: block for key, block in (SHARDS | PLAY).items()})


def collect(split):
    folder = STUDY / split
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "teacher.json"
    if file.exists():
        raise FileExistsError(file)
    base, n = SHARDS[split]
    cfg = dict(config("latent", "might"), burst=1)
    start = perf_counter()
    data = stream("fork_" + split, cfg, n, "full", binary=PILOT)
    if [(g["seed"], g["seat"]) for g in data["games"]] != [
        (seed, i) for seed in range(base, base + n) for i in (1, 2)
    ]:
        raise ValueError("unexpected seed or seat")
    if len(trace_index(data["games"])) != data["performance"]["roots"]:
        raise ValueError("missing decisions")
    if not all(
        g["goal_bound_opponent"] and g["terminal"] and g["game_mode"] == 4
        for g in data["games"]
    ):
        raise ValueError("incomplete or wrong opponent")
    data.update(sha256=weights(), binary_sha256=digest(PILOT))
    with file.open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
    print(
        split,
        n,
        data["performance"]["roots"],
        data["elapsed"],
        perf_counter() - start,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=SHARDS)
    reserve()
    for part in p.parse_args().splits:
        collect(part)
