"""Replay archived starts and compare turn-local and persistent funding plans."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

import torch

from run_portfolio_planner import (
    FrozenActor, MAX_ORDERS, PROJECT, apply_promotion, choose_plans,
    engine, load_arena_ranker, log_json, read_json,
)
from world_pilot_portfolio_model import SAVE_FOR_TECH


KEEP = (1, 3, 5)


def build_panel(roots, limit, seed):
    rng = random.Random(seed)
    eligible = [row for row in roots if row["commitments"] and 3 <= row["turn"] <= 18]
    rng.shuffle(eligible)
    selected = []
    map_counts = Counter()
    while eligible and len(selected) < limit:
        breadth = min(map_counts[row["seed"]] for row in eligible)
        i = next(i for i, row in enumerate(eligible) if map_counts[row["seed"]] == breadth)
        row = eligible.pop(i)
        map_counts[row["seed"]] += 1
        # A fixed target variety keeps the panel from overrepresenting the cheapest route.
        options = rng.sample(row["commitments"], min(2, len(row["commitments"])))
        selected.append((row, options))
    if len(selected) != limit:
        raise ValueError(f"only {len(selected)} roots met the delayed-affordability filter")
    return selected


def fresh_plans(actor, ranker, rows):
    ids = [i for i, row in enumerate(rows) if not row["terminal"] and row["fresh"]]
    if not ids:
        return {}
    examples = []
    for i in ids:
        row = rows[i]
        order = row["commitment_order"]
        if order is not None and order[1]:
            if order[0] != len(row["candidates"]) - 1:
                raise ValueError("the experimental order must follow the unchanged catalog")
            row = {**row, "candidates": row["candidates"][:-1]}
        examples.append(row)
    baseline = choose_plans("learned", ranker, actor.model, examples)
    plans = {}
    for i, plan in zip(ids, baseline, strict=True):
        order = rows[i]["commitment_order"]
        if order is not None:
            plan = [j for j in plan if rows[i]["candidates"][j][0] != SAVE_FOR_TECH]
            plan = [*plan[:MAX_ORDERS - 1], order[0]]
        plans[i] = plan
    return plans


def rollouts(call, actor, ranker, roots, specifications):
    expected = [(row["id"], i) for row, specs in zip(roots, specifications, strict=True)
                for i in range(len(specs))]
    start = {row["id"]: row for row in roots}
    rows = call("commitment_fork", branches=specifications)
    if [(row["root"], row["branch"]) for row in rows] != expected:
        raise ValueError("Rust did not fork the requested commitments in order")
    for row in rows:
        original = start[row["root"]]
        if not row["fresh"] or row["packed"] != original["packed"] or row["legal"] != original["legal"]:
            raise ValueError("a commitment changed the archived starting position or legal list")
    counts = [Counter() for _ in rows]
    for _ in range(5 * 256):
        if all(row["terminal"] for row in rows):
            break
        plans = fresh_plans(actor, ranker, rows)
        rows = call("step", commands=actor.commands(rows, plans, counts))
    if not all(row["terminal"] for row in rows):
        raise ValueError("a commitment exceeded the rollout action guard")
    finishes = call("planner_results")
    if [(branch["root"], branch["branch"]) for branch in finishes] != expected:
        raise ValueError("completed commitments do not match the starting panel")
    by_root = {}
    for branch, count in zip(finishes, counts, strict=True):
        by_root.setdefault(branch["root"], []).append({**branch, "actor_counts": count})
    return by_root


def validate_matched_prefix(branches):
    for immediate, medium, long in zip(branches[1::3], branches[2::3], branches[3::3], strict=True):
        if not immediate["rounds"][0] == medium["rounds"][0] == long["rounds"][0]:
            raise ValueError("the three funding durations did not share the first exchange")
        if medium["rounds"][:3] != long["rounds"][:3]:
            raise ValueError("the three- and five-turn commitments differ before expiration")


def collect(args, actor, split):
    started = time.monotonic()
    archive = args.archive_root / f"{split}_archive"
    metadata = read_json(args.archive_root / f"{split}_archive.json")
    seeds = [row["seed"] for row in metadata["rows"]]
    if seeds != list(range(seeds[0], seeds[0] + len(seeds))) or metadata["game_mode"] != "might":
        raise ValueError("expected a sequential Might archive with original tribe rotation")
    native = argparse.Namespace(**(vars(args) | {
        "seed": seeds[0], "games": min(len(seeds), args.scan_games), "seed_file": None,
        "turns": metadata["max_turns"], "data": None,
    }))
    with TemporaryDirectory(dir=args.output) as temp, engine(native) as call:
        roots = call("planner_roots", archive=str(archive), per_game=args.roots_per_map,
                     limit=native.games * args.roots_per_map, game_mode="might", commitments=True)
        panel = build_panel(roots, getattr(args, f"{split}_roots"), args.panel_seed)
        selected = {row["id"]: options for row, options in panel}
        panel_seeds = {row["seed"] for row, _ in panel}
        actor.check_seeds(panel_seeds)
        ranker = load_arena_ranker("learned", args.ranker, actor.model, panel_seeds)
        counts = Counter()
        staging = Path(temp, f"{split}.jsonl.gz")
        with gzip.open(staging, "wt", compresslevel=2) as stream:
            for start in range(0, len(panel), args.batch_roots):
                group = {row["id"] for row, _ in panel[start:start + args.batch_roots]}
                specs = [[{"target": None, "keep": 0}, *(
                    {"target": option["target"], "keep": duration, "paced": args.reserve == "paced"}
                    for option in selected[row["id"]] for duration in KEEP
                )] if row["id"] in group else [] for row in roots]
                by_root = rollouts(call, actor, ranker, roots, specs)
                for row, options in panel[start:start + args.batch_roots]:
                    branches = by_root[row["id"]]
                    validate_matched_prefix(branches)
                    for branch in branches:
                        counts.update(branch["actor_counts"])
                    record = {key: row[key] for key in ("id", "seed", "seat", "turn", "packed")}
                    record.update(options=options, branches=branches)
                    stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                print(f"{split} {min(start + args.batch_roots, len(panel))}/{len(panel)} roots",
                      flush=True)
        staging.replace(args.output / f"{split}.jsonl.gz")
    return {"roots": len(panel), "scanned": len(roots), "seeds": sorted(panel_seeds),
            "actor_counts": counts, "seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--output", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--engine", type=lambda p: Path(p).resolve(), default=PROJECT / "target/profiling/world_pilot")
    parser.add_argument("--opponent", choices=("strategist", "greedy"), default="strategist")
    parser.add_argument("--reserve", choices=("full", "paced"), default="full")
    parser.add_argument("--splits", nargs="+", choices=("train", "validation", "test"),
                        default=("train", "validation", "test"))
    parser.add_argument("--train-roots", type=int, default=64)
    parser.add_argument("--validation-roots", type=int, default=24)
    parser.add_argument("--test-roots", type=int, default=64)
    parser.add_argument("--scan-games", type=int, default=64)
    parser.add_argument("--roots-per-map", type=int, default=8)
    parser.add_argument("--batch-roots", type=int, default=12)
    parser.add_argument("--panel-seed", type=int, default=65149)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.train_roots, args.validation_roots, args.test_roots, args.scan_games,
           args.roots_per_map, args.batch_roots, args.workers) <= 0 or len(set(args.splits)) != len(args.splits):
        parser.error("limits must be positive and each split must be requested once")
    promoted = vars(args) | dict(command="arena", checkpoint=None, parent=None, focused=None,
                                 parent_only=False, ranker=None, seed_file=None, versus=None)
    args = argparse.Namespace(**promoted)
    apply_promotion(args, parser)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    actor = FrozenActor(args)
    reports = {split: collect(args, actor, split) for split in args.splits}
    seed_sets = [set(report["seeds"]) for report in reports.values()]
    if any(left & right for i, left in enumerate(seed_sets) for right in seed_sets[:i]):
        raise ValueError("commitment splits overlap by map")
    log_json(args.output / "collection.json", {"opponent": args.opponent, "reserve": args.reserve, "actor": actor.identity,
                                                "ranker": str(args.ranker), "splits": reports})


if __name__ == "__main__":
    main()
