"""Matched tactical searches in complete games against the frozen Strategist."""

import argparse
import base64
import gzip
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from recursive_data import OUT, ROOT
from recursive_local import view
from recursive_predictor import Forecast, Predictor
from world_pilot_graph import BOARD, OBS, PACKED

SEARCH = OUT / "search"
CHECKPOINT = OUT / "hour/release/predictor.pt"
WEIGHT = (10000, 9000, 8100, 7290, 6561)
ARMS = ("panel", "engine", "greedy", "local", "local1", "raw", "raw1")


def unpack(row):
    x = np.frombuffer(base64.b64decode(row["packed"]), dtype="<f4")
    packed = np.zeros(PACKED, np.float16)
    packed[: len(x) - BOARD] = x[:-BOARD]
    packed[-BOARD:] = x[-BOARD:]
    return packed, x[OBS + 4 : OBS + 8].copy(), np.zeros(BOARD, bool)


def select(f, ids):
    return Forecast(f.h[ids], f.z[ids], f.memory[ids], f.root.at(ids), f.raw.at(ids), f.board.at(ids))


def read(state, raw):
    if raw:
        return state.raw.categories[3].flatten(1), state.raw.hp.flatten(1)
    return state[:, :, 3].long(), state[:, :, 7]


def material(owner, health, tiles):
    side = owner.gather(1, tiles)
    hp = health.gather(1, tiles).clamp(0, 1)
    sign = (side == 1).long() - (side == 2).long()
    return (sign * (20 + torch.floor(hp * 20 + 0.5).long())).sum(1)


def choose(scores, depth=5):
    best = None
    for i, deltas in enumerate(scores):
        total = 0
        for t, change in enumerate(deltas[:depth]):
            total += WEIGHT[t] * change
            if best is None or total > best[0]:
                best = (total, [i, t + 1])
    if not best:
        raise ValueError("no predicted legal root move")
    return best[1]


def levels(rows, depth):
    parents = {(r, ()): r for r in range(len(rows))}
    for t in range(depth):
        children, edges = {}, []
        for r, row in enumerate(rows):
            for j, path in enumerate(row["plans"]):
                if len(path) <= t:
                    continue
                key = (r, tuple(path[: t + 1]))
                if key not in children:
                    children[key] = len(edges)
                    edges.append((parents[r, key[1][:-1]], row["codes"][path[t]], []))
                edges[children[key]][2].append((r, j))
        if not edges:
            break
        yield edges
        parents = children


@torch.inference_mode()
def search(model, rows, raw, depth):
    frames = list(map(unpack, rows))
    state = model.start(frames) if raw else view(frames)
    values = [[[] for _ in row["plans"]] for row in rows]
    count = 0
    remap = torch.arange(len(rows))
    for t, edges in enumerate(levels(rows, depth)):
        parents, moves, links = zip(*edges)
        ix = remap[torch.tensor(parents)]
        code = torch.tensor(moves)
        own, _ = read(state, raw)
        valid = (ix >= 0) & (own[ix, code[:, 1]] == 1) & (own[ix, code[:, 2]] == 2)
        if not t and not valid.all():
            raise ValueError("root attack doesn't match observation")
        active = torch.where(valid)[0]
        if not len(active):
            break
        remap = torch.full((len(edges),), -1, dtype=torch.long)
        remap[active] = torch.arange(len(active))
        ix, code = ix[active], code[active]
        state = select(state, ix) if raw else state[ix]
        before = material(*read(state, raw), code[:, 1:3])
        state = model.step(state, code) if raw else model.s.local(state, code)
        delta = material(*read(state, raw), code[:, 1:3]) - before
        count += len(active)
        for k, change in zip(active.tolist(), delta.tolist(), strict=True):
            for r, j in links[k]:
                values[r][j].append(change)
    return values, count


def play(arm, model, base, n, workers, folder, *, sweep=False):
    cmd = [
        ROOT / "target/release/world_pilot",
        "graph-attack-arena",
        "--games",
        str(n),
        "--base-seed",
        str(base),
        "--native-workers",
        str(workers),
        "--max-turns",
        "30",
    ]
    env = dict(os.environ, DYLD_LIBRARY_PATH=str(Path(torch.__file__).resolve().parent / "lib"))
    stats = []
    start = perf_counter()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as process:
        try:
            print(arm.rstrip("1"), file=process.stdin, flush=True)
            while True:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError(f"arena exited {process.wait()}")
                message = json.loads(line)
                if "games" in message:
                    break
                rows = message["batch"]
                picks = [{} for _ in rows]
                for kind in ("local", "raw") if arm == "panel" else (arm.rstrip("1"),):
                    depth = 1 if arm.endswith("1") else 5
                    for i in range(0, len(rows), 32):
                        batch = rows[i : i + 32]
                        begin = perf_counter()
                        values, count = search(model, batch, kind == "raw", depth)
                        for j, scores in enumerate(values):
                            picks[i + j][kind] = choose(scores)
                            if arm == "panel":
                                picks[i + j][kind + "1"] = choose(scores, 1)
                                if sweep:
                                    for horizon in (2, 3, 4):
                                        picks[i + j][kind + str(horizon)] = choose(scores, horizon)
                        stats.append(
                            {"kind": kind, "n": len(batch), "steps": count, "s": perf_counter() - begin}
                        )
                print(json.dumps(picks, separators=(",", ":")), file=process.stdin, flush=True)
        finally:
            process.stdin.close()
    if process.returncode:
        raise RuntimeError(process.returncode)
    elapsed = perf_counter() - start
    games = message["games"]
    assert {(g["seed"], g["seat"]) for g in games} == {(s, p) for s in range(base, base + n) for p in (1, 2)}
    cases = [q for g in games for q in g["searches"]]
    record = {
        "arm": arm,
        "model": model.name,
        "base": base,
        "n": n,
        "workers": workers,
        "threads": torch.get_num_threads(),
        "elapsed": elapsed,
        "timing": stats,
        "games": games,
    }
    file = folder / f"{arm}.json.gz"
    with gzip.open(file.with_suffix(".tmp"), "wt", compresslevel=2) as stream:
        json.dump(record, stream, separators=(",", ":"))
    file.with_suffix(".tmp").replace(file)
    points = sum((g["outcome"] + 1) / 2 for g in games)
    print(
        f"{arm} {points:g}/{len(games)} points, {len(cases)} searches, "
        f"{sum(bool(q['first']) for q in cases)} overrides, {elapsed:.2f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    if args.n <= 0 or args.n % 12 or args.base < 98100000:
        parser.error("Use a fresh seed block with complete 12-tribe rotations")
    folder = SEARCH / f"{args.base}_{args.n}"
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    model = Predictor(CHECKPOINT)
    if model.name != "long1":
        raise RuntimeError(f"unexpected checkpoint {model.name}")
    for arm in args.arms:
        play(arm, model, args.base, args.n, args.workers, folder)


if __name__ == "__main__":
    main()
