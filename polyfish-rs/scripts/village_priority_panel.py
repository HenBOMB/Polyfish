"""Select competing visible village goals before observing any continuation."""

import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np


BOARD = 121
HORIZON = 5
STEP, CAPTURE = 2, 3


def distance(a, b):
    return max(abs(a % 11 - b % 11), abs(a // 11 - b // 11))


def board(frame):
    return np.frombuffer(base64.b64decode(frame), dtype="<f4", count=70 * BOARD).reshape(70, BOARD)


def neutrals(raw):
    return (raw[38] > .5) & (raw[43] > .5) & (raw[30] < .5) & (raw[12] == 0)


def advance_steps(legal, site):
    """For each available scout, choose the closest legal landing toward this site."""
    result = {}
    for kind, source, dest, _ in legal:
        if kind != STEP or source >= BOARD or dest >= BOARD or distance(dest, site) >= distance(source, site):
            continue
        delta = (dest % 11 - site % 11)**2 + (dest // 11 - site // 11)**2
        rank = (distance(dest, site), delta, dest)
        if source not in result or rank < result[source]:
            result[source] = rank
    return {src: rank[-1] for src, rank in result.items()}


def choose_pair(raw, legal):
    sites = np.flatnonzero(neutrals(raw) & (raw[25] == 0)).tolist()
    if len(sites) < 2:
        return None
    steps = {site: advance_steps(legal, site) for site in sites}
    occupied = {src for kind, src, _, _ in legal if kind == CAPTURE}
    options = []
    for a, b in combinations(sites, 2):
        for src in (steps[a].keys() & steps[b].keys()) - occupied:
            da, db = steps[a][src], steps[b][src]
            far = max(distance(da, a), distance(db, b))
            # Reserve a later turn for capture. Avoid indistinguishable first actions.
            if far > HORIZON - 2 or da == db or da == b or db == a:
                continue
            ambiguous = int(distance(da, b) <= distance(db, b)) + int(distance(db, a) <= distance(da, a))
            options.append((ambiguous, far, distance(da, a) + distance(db, b), src, a, b, da, db))
    return min(options) if options else None


def scan_game(item):
    path, game, split = item
    counts = Counter()
    candidates = []
    with gzip.open(path, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["seed"] != game["seed"]:
                raise ValueError("archive seed mismatch")
            if row["type"] != "turn":
                continue
            counts["starts"] += 1
            if row["turn"] > 25:
                continue
            raw = board(row["start"])
            if neutrals(raw).sum() < 2:
                continue
            counts["two_visible"] += 1
            result = choose_pair(raw, row["moves"][0]["legal"])
            if result is not None:
                counts["eligible"] += 1
                candidates.append((*result[:3], row["turn"], row["seat"], *result[3:]))
    if not candidates:
        return counts, None
    ambiguity, far, _, turn, seat, source, a, b, da, db = min(candidates)
    return counts, dict(game=game, split=split, archive=str(path.parent), turn=turn, seat=seat,
                        id=f"{game['seed']}:{turn}:{seat}", source=source, sites=[a, b],
                        steps=[da, db], ambiguity=ambiguity, remaining_distance=far)


def archives(original, cycles):
    seen = set()
    for folder in (original, cycles):
        parts = ([original / "split_plan.json"] if folder == original else
                 sorted(cycles.glob("cycle_*/*/split_plan.json")))
        folds = {game["seed"]: split for path in parts for split, games in json.loads(path.read_text()).items()
                 for game in games}
        for index in (1, 2):
            games = json.loads((folder / f"batch{index}_seeds.json").read_text())["seeds"]
            for game in games:
                seed = game["seed"]
                if seed in seen:
                    raise ValueError("repeated source map")
                seen.add(seed)
                path = folder / f"batch{index}_archive/{seed}.jsonl.gz"
                yield path, game, folds[seed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "cycles", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    items = list(archives(args.original.resolve(), args.cycles.resolve()))
    counts, selected = Counter(), []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (stats, sample) in enumerate(pool.map(scan_game, items, chunksize=4), 1):
            counts.update(stats)
            if sample:
                selected.append(sample)
            if i % 256 == 0:
                print(i, counts, len(selected), flush=True)
    result = {"maps": len(items), "counts": counts, "seconds": time.monotonic() - start,
              "splits": Counter(row["split"] for row in selected), "selected": selected}
    (args.output / "panel.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["splits"], result["seconds"])


if __name__ == "__main__":
    main()
