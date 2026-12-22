"""Recollect exact high-goal and conditional turn forks for one hierarchy cycle."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from portfolio_hierarchy import (
    HORIZON, conditional_slate, goal_catalog, goal_key, goal_tensor, load_hierarchy,
    planner_board_inputs, portfolio_features,
)
from run_portfolio_commitments import build_panel
from run_portfolio_planner import (
    FrozenActor, PROJECT, apply_promotion, engine, load_arena_ranker, log_json, read_json,
)


def collect_probes(call, actor, rows, prepared, picked, scores, records):
    probes = [[] for _ in rows]
    descriptors = []
    for row_id, slate in prepared.items():
        if rows[row_id]["commitment_exchange"] not in (0, 2) or len(slate["portfolios"]) < 2:
            continue
        # Compare our choice, the strongest other candidate, and a distinct alternative.
        selected = picked[row_id]
        rest = [i for i in scores[row_id].argsort(descending=True).tolist()
                if i < len(slate["portfolios"]) and i != selected]
        options = [selected, rest[0]]
        if len(rest) > 1:
            base = set(slate["portfolios"][selected])
            options.append(max(rest[1:], key=lambda j: len(base.symmetric_difference(slate["portfolios"][j]))))
        plans = [slate["portfolios"][j] for j in options]
        probes[row_id] = plans
        descriptors.append((row_id, {**{k: slate[k] for k in (
            "packed", "candidates", "commitment_exchange", "commitment_spec")}, "portfolios": plans}))
    if not descriptors:
        return
    states = call("commitment_probes", alternatives=probes)
    if len(states) != sum(map(len, probes)) or any(row["fresh"] for row in states):
        raise ValueError("the engine did not assign every one-turn probe")
    counts = [Counter() for _ in states]
    for _ in range(256):
        if all(row["terminal"] for row in states):
            break
        states = call("step_commitment_probes", commands=actor.commands(states, {}, counts))
    if not all(row["terminal"] and len(row["rounds"]) == 1 for row in states):
        raise ValueError("a portfolio probe did not finish one exchange")
    offset = 0
    for row_id, descriptor in descriptors:
        count = len(probes[row_id])
        block = states[offset:offset + count]
        if [r["branch"] for r in block] != list(range(offset, offset + count)):
            raise ValueError("the engine returned probe outcomes out of order")
        records[row_id].append({
            **descriptor,
            "alternatives": [{"reply": branch["rounds"][0], "value": branch["value"]} for branch in block],
        })
        offset += count


@torch.no_grad()
def rollouts(call, actor, ranker, roots, specifications, lookup, network, branch_targets, probes):
    expected = [(row["id"], i) for row, specs in zip(roots, specifications, strict=True)
                for i in range(len(specs))]
    rows = call("commitment_fork", branches=specifications)
    if [(row["root"], row["branch"]) for row in rows] != expected:
        raise ValueError("the engine returned the wrong set of commitments")
    targets = []
    for row in rows:
        original = lookup[row["root"]]
        if not row["fresh"] or row["packed"] != original["packed"] or row["legal"] != original["legal"]:
            raise ValueError("a commitment changed the archived board or legal list")
        key = (row["root"], goal_key(row["commitment_spec"]))
        targets.append(branch_targets[key] if network is not None else None)
    counts = [Counter() for _ in rows]
    records = [[] for _ in rows]
    for _ in range(HORIZON * 256):
        if all(row["terminal"] for row in rows):
            break
        prepared = {i: conditional_slate(row) for i, row in enumerate(rows)
                    if not row["terminal"] and row["fresh"]}
        picked, by_index = {}, {}
        if prepared:
            state, portfolios, scores, valid = portfolio_features(actor.model, ranker, list(prepared.values()))
            if network is not None:
                code, _ = goal_tensor([[rows[i]["commitment_spec"]] for i in prepared])
                remaining = torch.tensor([1 - rows[i]["commitment_exchange"] / HORIZON for i in prepared])
                scores = network.lower_scores(
                    state, portfolios, scores, code.squeeze(1), torch.stack([targets[i] for i in prepared]), remaining
                )
            scores = scores.masked_fill(~valid, -torch.inf)
            for i, score in zip(prepared, scores, strict=True):
                by_index[i] = score
                picked[i] = int(score.argmax())
        if probes:
            collect_probes(call, actor, rows, prepared, picked, by_index, records)
        plans = {i: prepared[i]["portfolios"][pick] for i, pick in picked.items()}
        rows = call("step", commands=actor.commands(rows, plans, counts))
    if not all(row["terminal"] for row in rows):
        raise ValueError("a five-exchange commitment exceeded the action guard")
    finishes = call("planner_results")
    if [(branch["root"], branch["branch"]) for branch in finishes] != expected:
        raise ValueError("the completed branches are out of order")
    by_root = {}
    for branch, count, record in zip(finishes, counts, records, strict=True):
        for sample in record:
            played = branch["rounds"][sample["commitment_exchange"]]
            replayed = sample["alternatives"][0]["reply"]
            if (played["actions"], played["packed"]) != (replayed["actions"], replayed["packed"]):
                raise ValueError("the incumbent portfolio probe did not reproduce the live branch")
        by_root.setdefault(branch["root"], []).append({**branch, "actor_counts": count, "probes": record})
    return by_root


@torch.no_grad()
def propose(network, actor, rows, proposals_only):
    catalogs = [goal_catalog(row) for row in rows]
    assignments = {}
    targets = {}
    chosen = {}
    for row, variants in zip(rows, catalogs, strict=True):
        assignments[row["id"]] = variants
    if network is None:
        return assignments, targets, chosen
    z, spatial = planner_board_inputs(network, actor.model, [row["packed"] for row in rows])
    code, valid = goal_tensor(catalogs)
    forecast, _ = network.all_forecasts(z, code)
    candidates, endpoints, scores = network.plan(z, code, valid, spatial=spatial)
    for i, (row, variants) in enumerate(zip(rows, catalogs, strict=True)):
        names = [variants[j] for j in candidates[i].tolist()]
        selected = int(scores[i].argmax())
        chosen[row["id"]] = {"goals": names, "values": scores[i].sigmoid().tolist(), "chosen": selected}
        if proposals_only:
            assignments[row["id"]] = names + ([variants[0]] if variants[0] not in names else [])
        for variant, endpoint in zip(variants, forecast[i, :len(variants)], strict=True):
            targets[row["id"], goal_key(variant)] = endpoint
        for variant, endpoint in zip(names, endpoints[i], strict=True):
            targets[row["id"], goal_key(variant)] = endpoint
    return assignments, targets, chosen


def collect(args, actor, split):
    started = time.monotonic()
    archive = args.archive_root / f"{split}_archive"
    metadata = read_json(args.archive_root / f"{split}_archive.json")
    seeds = [row["seed"] for row in metadata["rows"]]
    seed_file = args.archive_root / f"{split}_seeds.json"
    if not seeds or metadata["game_mode"] != "might":
        raise ValueError("expected a nonempty Might archive")
    if seed_file.exists():
        manifest = read_json(seed_file)["seeds"]
        if [row["seed"] for row in manifest] != seeds or any(not row.get("tribe1") or not row.get("tribe2") for row in manifest):
            raise ValueError("replay seed manifest must specify the original map seeds and tribes in archive order")
    elif seeds != list(range(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("a nonsequential archive requires the original seed and tribe manifest")
    else:
        seed_file = None
    native = argparse.Namespace(**(vars(args) | {
        "seed": seeds[0], "games": min(len(seeds), args.scan_games), "seed_file": seed_file,
        "turns": metadata["max_turns"], "data": None,
    }))
    with TemporaryDirectory(dir=args.output) as temp, engine(native) as call:
        roots = call("planner_roots", archive=str(archive), per_game=args.roots_per_map,
                     limit=native.games * args.roots_per_map, game_mode="might", commitments=True)
        desired = getattr(args, f"{split}_roots")
        if args.up_to_roots:
            desired = min(desired, sum(bool(row["commitments"]) and 3 <= row["turn"] <= 18 for row in roots))
        if not desired:
            raise ValueError("the archive has no eligible planning starts")
        selected = [row for row, _ in build_panel(roots, desired, args.panel_seed)]
        seeds = {row["seed"] for row in selected}
        actor.check_seeds(seeds)
        ranker = load_arena_ranker("learned", args.ranker, actor.model, seeds)
        network = None
        if args.hierarchy:
            payload = torch.load(args.hierarchy, weights_only=True, map_location="cpu")
            if split != "train" and seeds & set(payload["train_seeds"]):
                raise ValueError("hierarchy collection overlaps training maps")
            if payload["actor"] != actor.identity:
                raise ValueError("hierarchy checkpoint needs the same frozen actor")
            network = load_hierarchy(payload, actor.model.core.latent)
        lookup = {row["id"]: row for row in selected}
        variants, targets, chosen = propose(network, actor, selected, args.proposed_only)
        staging = Path(temp, f"{split}.jsonl.gz")
        counts = Counter()
        with gzip.open(staging, "wt", compresslevel=2) as stream:
            for start in range(0, len(selected), args.batch_roots):
                batch = selected[start:start + args.batch_roots]
                ids = {row["id"] for row in batch}
                specs = [variants[row["id"]] if row["id"] in ids else [] for row in roots]
                by_root = rollouts(call, actor, ranker, roots, specs, lookup, network, targets, args.probes)
                for row in batch:
                    branches = by_root[row["id"]]
                    record = {key: row[key] for key in ("id", "seed", "seat", "turn", "packed")}
                    record.update(branches=branches, proposal=chosen.get(row["id"]))
                    counts["branches"] += len(branches)
                    counts["portfolio_probes"] += sum(len(b["probes"]) for b in branches)
                    counts["actions"] += sum(b["actor_counts"]["actions"] for b in branches)
                    stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                print(f"{split} {min(start + args.batch_roots, len(selected))}/{len(selected)} roots", flush=True)
        staging.replace(args.output / f"{split}.jsonl.gz")
    return {"roots": len(selected), "seeds": sorted(seeds), "seconds": time.monotonic() - started, **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=PROJECT / "target/profiling/world_pilot")
    parser.add_argument("--opponent", choices=("strategist", "greedy"), default="strategist")
    parser.add_argument("--hierarchy", type=Path)
    parser.add_argument("--proposed-only", action="store_true")
    parser.add_argument("--up-to-roots", action="store_true", help="use all eligible starts if the archive has fewer than requested")
    parser.add_argument("--probes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "validation", "test"),
                        default=("train", "validation", "test"))
    parser.add_argument("--train-roots", type=int, default=128)
    parser.add_argument("--validation-roots", type=int, default=32)
    parser.add_argument("--test-roots", type=int, default=64)
    parser.add_argument("--scan-games", type=int, default=128)
    parser.add_argument("--roots-per-map", type=int, default=8)
    parser.add_argument("--batch-roots", type=int, default=10)
    parser.add_argument("--panel-seed", type=int, default=65149)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.proposed_only and args.hierarchy is None:
        parser.error("proposed-only replay requires a hierarchy")
    if min(args.train_roots, args.validation_roots, args.test_roots, args.scan_games,
           args.roots_per_map, args.batch_roots, args.workers) <= 0 or len(set(args.splits)) != len(args.splits):
        parser.error("limits must be positive and each split must be requested once")
    args = argparse.Namespace(**(vars(args) | dict(command="arena", checkpoint=None, parent=None,
                              focused=None, parent_only=False, ranker=None, seed_file=None, versus=None)))
    args.output = args.output.resolve()
    args.archive_root = args.archive_root.resolve()
    apply_promotion(args, parser)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    actor = FrozenActor(args)
    reports = {split: collect(args, actor, split) for split in args.splits}
    log_json(args.output / "collection.json", {"opponent": args.opponent, "actor": actor.identity,
                                                "ranker": str(args.ranker), "splits": reports})


if __name__ == "__main__":
    main()
