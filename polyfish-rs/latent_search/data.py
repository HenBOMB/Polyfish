"""Collect replay-verified self-play and cache deterministic same-turn action chains."""

import argparse
import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import DIAGNOSTICS as OUT
from . import PILOT, SUITE, native_env
from .corpus import compact
from .graph import MAP, VISIBILITY, parse_json
from .observations import prepare, ruin_capture_tile

SPLIT = {"train": 120, "validation": 36, "test": 72}


def collect(out, split_sizes, base_seed):
    out.mkdir(parents=True)
    env = native_env()
    games = sum(split_sizes.values())
    for name, mode, extra in [
        ("replays", "strategist-replay", ["--base-seed", str(base_seed), "--games", str(games)]),
        ("frames", "graph-replay", ["--replay-input", str(out / "replays")]),
    ]:
        dest = out / name
        subprocess.run(
            [PILOT, mode, "--output", dest, "--max-turns", "30", "--native-workers", "8", *extra],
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


class Dataset:
    def __init__(self, sys, paths):
        dev = sys.dev
        self.paths = paths
        self.frames = [f for p in paths for f in p[4]]
        self.start_indices = np.cumsum([0] + [len(p[4]) for p in paths[:-1]])
        self.obs, (self.h, self.z) = prepare(sys.model, self.frames, dev)
        self.id = np.concatenate(
            [np.arange(start, start + len(p[5])) for start, p in zip(self.start_indices, paths)]
        )
        self.moves = torch.tensor([m for p in paths for m in p[5]], device=dev)
        self.idx = torch.tensor(self.id, device=dev)
        self.windows = {}
        for d in range(1, 11):
            self.windows[d] = np.asarray([i for i, p in enumerate(paths) if len(p[5]) >= d])
        self.by_frame = torch.zeros(len(self.frames), 4, device=dev, dtype=torch.long)
        self.by_frame[self.idx] = self.moves
        if not (torch.isfinite(self.h).all() and torch.isfinite(self.z).all()):
            raise ValueError("invalid encoder cache")

    def panel(self, rows):
        start = self.idx[rows]
        target = start + 1
        return SimpleNamespace(
            before=self.obs.at(start),
            after=self.obs.at(target),
            start=(self.h[start], self.z[start]),
            end=(self.h[target], self.z[target]),
            codes=self.moves[rows],
            owners=torch.arange(len(rows), device=self.h.device),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    for part, count in SPLIT.items():
        parser.add_argument("--" + part, type=int, default=count)
    args = parser.parse_args()
    counts = {part: getattr(args, part) for part in SPLIT}
    if args.seed < 0 or min(counts.values()) < 1:
        parser.error("Choose a nonnegative seed and positive split sizes")
    reserved = json.loads(SUITE.read_text())["seeds"]
    if set(range(args.seed, args.seed + sum(counts.values()))).intersection(r["seed"] for r in reserved):
        parser.error("The selected seed range overlaps the evaluation suite")
    collect(args.output, counts, args.seed)
    for part in counts:
        load(part, args.output)


if __name__ == "__main__":
    main()
