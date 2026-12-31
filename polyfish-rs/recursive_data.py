"""Observed deterministic action chains from complete replay-verified games."""

import gzip
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from world_pilot_common import parse_json
from world_pilot_fast_experiment import ruin_capture_tile
from world_pilot_graph import MAP, VISIBILITY
from world_pilot_graph_data import compact

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostics/recursive_physics"
SPLIT = {"train": 120, "validation": 36, "test": 72}
SEED = 97861000


def collect(out=OUT, split_sizes=SPLIT, base_seed=SEED):
    out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, DYLD_LIBRARY_PATH=str(Path(torch.__file__).resolve().parent / "lib"))
    binary = ROOT / "target/release/world_pilot"
    games = sum(split_sizes.values())
    for name, mode, extra in [
        ("replays", "strategist-replay", ["--base-seed", str(base_seed), "--games", str(games)]),
        ("frames", "graph-replay", ["--replay-input", str(out / "replays")]),
    ]:
        dest = out / name
        if not dest.exists():
            subprocess.run(
                [binary, mode, "--output", dest, "--max-turns", "30", "--native-workers", "8", *extra],
                check=True,
                env=env,
            )
        assert len(list(dest.glob("*.json*"))) == games
    order = np.random.default_rng(5504).permutation(np.arange(base_seed, base_seed + games)).tolist()
    split = {part: [order.pop() for _ in range(n)] for part, n in split_sizes.items()}
    (out / "split.json").write_text(json.dumps(split))


def cutoff(before, after, code):
    if code[0] in (9, 10, 11):
        return "reward_or_terminal"
    if ruin_capture_tile(before, code) is not None:
        return "ruin"
    a, b = [x[0][:MAP].reshape(-1, 121) for x in (before, after)]
    if (a[VISIBILITY] != b[VISIBILITY]).any():
        return "visibility"
    if (b[16:25] > a[16:25]).any():
        return "resource"
    if ((a[[25, 31]] >= 0) & (b[[25, 31]] < 0)).any():
        return "enemy"
    return None


def load(part, out=OUT):
    paths, stats = [], Counter()
    seeds = json.loads((out / "split.json").read_text())[part]
    index = out / f"{part}_paths.json"
    if index.exists():
        records = json.loads(index.read_bytes())
        assert records["seeds"] == seeds
        arrays = [np.load(out / f"{part}_{i}.npy", mmap_mode="r") for i in range(3)]
        for seed, turn, seat, ply, start, moves, legal in records["paths"]:
            states = list(zip(*(x[start : start + len(moves) + 1] for x in arrays)))
            paths.append(
                (seed, turn, seat, ply, states, list(map(tuple, moves)), [list(map(tuple, l)) for l in legal])
            )
        return paths
    for seed in seeds:
        with gzip.open(out / "frames" / f"{seed}.jsonl.gz", "rb") as source:
            ended = False
            for line in source:
                record = parse_json(line)
                if record["type"] == "result":
                    ended = True
                    continue
                assert record["seed"] == seed and record["factual"]
                turn = record["turn"]
                stop = min(turn["pre_end"], len(turn["plies"]) - 1)
                if stop < 1:
                    continue
                states = [compact({**frame, "enemy": []}) for frame in turn["states"][: stop + 1]]
                plies = turn["plies"]
                legal = [[tuple(x) for x in p["legal"]] for p in plies[: stop + 1]]
                moves = [legal[i][plies[i]["chosen"]] for i in range(stop)]
                left = 0
                for i in range(stop + 1):
                    reason = "end" if i == stop else cutoff(states[i], states[i + 1], moves[i])
                    if reason is None:
                        continue
                    stats[reason] += 1
                    if i > left:
                        paths.append(
                            (
                                seed,
                                record["root"],
                                record["seat"],
                                left,
                                states[left : i + 1],
                                moves[left:i],
                                legal[left : i + 1],
                            )
                        )
                    left = i + 1
            assert ended
    counts = {
        "maps": len(seeds),
        "segments": len(paths),
        "exclusions": dict(stats),
        "actions": dict(Counter(m[0] for p in paths for m in p[5])),
        "depth": {d: sum(len(p[5]) >= d for p in paths) for d in range(1, 11)},
    }
    print(part, counts, flush=True)
    (out / f"{part}_counts.json").write_text(json.dumps(counts, indent=2))
    frames, meta = [], []
    for seed, turn, seat, ply, states, moves, legal in paths:
        meta.append([seed, turn, seat, ply, len(frames), moves, legal])
        frames.extend(states)
    for i, field in enumerate(zip(*frames)):
        np.save(out / f"{part}_{i}.npy", np.stack(field))
    index.write_text(json.dumps({"seeds": seeds, "paths": meta}))
    return paths


if __name__ == "__main__":
    collect()
    for part in SPLIT:
        load(part)
