"""Select disjoint fresh village forks from deterministic, fogged Strategist openings."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from prepare_portfolio_self_play import TRIBES
from run_portfolio_planner import PROJECT, checkpoint_identity, engine, log_json, read_json
from village_priority_panel import board, choose_pair, distance


def fingerprint(row):
    content = json.dumps([row["id"], row["packed"], row["legal"]], separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def candidate(row, game, support, through):
    raw = board(row["packed"])
    pair = choose_pair(raw, row["legal"])
    if pair is None:
        return None
    ambiguity, far, _, src, a, b, da, db = pair
    others = [t for t in range(121) if t != src and raw[38, t] > .5 and raw[25, t] > 0]
    nearest = min((distance(t, v) for t in others for v in (a, b)), default=11)
    if nearest < support:
        return None
    return dict(game=game, turn=row["turn"], seat=row["seat"], id=row["id"], source=src,
                sites=[a, b], steps=[da, db], ambiguity=ambiguity, remaining_distance=far,
                support_distance=nearest, through_turn=through, min_support_distance=support,
                fingerprint=fingerprint(row), archive="strategist-opening-v1")


def game_for_seed(seed):
    # Same twelve matchups as the archived corpus. Split assignments never use outcomes.
    return {"seed": seed, "tribe1": TRIBES[seed % len(TRIBES)], "tribe2": TRIBES[(seed + 3) % len(TRIBES)]}


def scan(args):
    args.output.mkdir(exist_ok=True, parents=True)
    protected = {x["seed"] for x in read_json(PROJECT / "tests/fixtures/eval_seeds.json")["seeds"]}
    for root in (args.original, args.cycles):
        for batch in (1, 2):
            protected.update(x["seed"] for x in read_json(root / f"batch{batch}_seeds.json")["seeds"])
    cfg = dict(first=args.first, block=args.block, through=args.through, support=args.support,
               selector=checkpoint_identity(Path(__file__)), engine=checkpoint_identity(args.engine))
    config = args.output / "screen.json"
    if config.exists() and read_json(config) != cfg:
        raise ValueError("opening screening protocol changed")
    log_json(config, cfg)
    selected = []
    requested = {"train": args.train, "validation": args.validation, "test": args.test}
    counts = Counter()
    elapsed = 0.
    for block in range(args.blocks):
        path = args.output / f"screen_{block:04}.json"
        start = args.first + args.block * block
        games = {seed: game_for_seed(seed) for seed in range(start, start + args.block)}
        if protected.intersection(games):
            raise ValueError("opening overlaps the old corpus or arena")
        if not path.exists():
            t = time.monotonic()
            with TemporaryDirectory(dir=args.output) as folder:
                seeds = Path(folder, "games.json")
                log_json(seeds, {"seeds": list(games.values())})
                native = argparse.Namespace(engine=args.engine, games=len(games), seed=start,
                                            turns=30, workers=args.workers, opponent="strategist",
                                            seed_file=seeds, data=None)
                with engine(native) as call:
                    roots = call("village_roots", through_turn=args.through, min_support_distance=args.support)
            cases = [candidate(r, games[r["seed"]], args.support, args.through) for r in roots]
            cases = [row for row in cases if row is not None]
            if len({r["game"]["seed"] for r in cases}) != len(cases):
                raise ValueError("duplicate opening")
            log_json(path, dict(start=start, candidates=len(roots), cases=cases, seconds=time.monotonic() - t))
        report = read_json(path)
        elapsed += report["seconds"]
        for case in report["cases"]:
            seed = case["game"]["seed"]
            if seed not in games or game_for_seed(seed) != case["game"]:
                raise ValueError("cached opening is inconsistent")
            bucket = int.from_bytes(hashlib.sha256(f"village-v1/{seed}".encode()).digest()[:4], "big") % 10
            split = ("validation" if bucket == 0 else "test" if bucket == 1 else "train")
            if counts[split] < requested[split]:
                selected.append(dict(case, split=split))
                counts[split] += 1
        if block % 5 == 0 or counts == requested:
            print(block + 1, (block+1)*args.block, counts, round(elapsed, 2), flush=True)
        if counts == requested:
            break
    print(counts, round(elapsed, 2), flush=True)
    if selected and not args.screen_only:
        if counts != requested:
            raise ValueError("extend --blocks to finish the planned panel")
        target = args.output / "panel.json"
        panel = dict(maps=(block+1)*args.block, seconds=elapsed, config=cfg, splits=counts, selected=selected)
        if target.exists() and read_json(target) != panel:
            raise ValueError("use a separate output folder for a new panel")
        log_json(target, panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original", type=Path, default=PROJECT / "diagnostics/strategic_self_play_1024_20261210")
    parser.add_argument("--cycles", type=Path, default=PROJECT / "diagnostics/strategic_fresh_cycles_20261211")
    parser.add_argument("--engine", type=Path, default=PROJECT / "target/profiling/world_pilot")
    parser.add_argument("--first", type=int, default=98100000)
    parser.add_argument("--block", type=int, default=1024)
    parser.add_argument("--blocks", type=int, default=200)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--through", type=int, default=9)
    parser.add_argument("--support", type=int, default=3)
    parser.add_argument("--train", type=int, default=2400)
    parser.add_argument("--validation", type=int, default=300)
    parser.add_argument("--test", type=int, default=300)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    if min(args.block, args.blocks, args.workers, args.train, args.validation, args.test) <= 0:
        parser.error("counts must be positive")
    scan(args)


if __name__ == "__main__":
    main()
