"""Replay matched village interventions against Strategist with the frozen actor."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from portfolio_hierarchy import PROPOSALS, append_order, goal_catalog, load_hierarchy
from run_portfolio_hierarchy import propose, rollouts
from run_portfolio_planner import (
    PROJECT, FrozenActor, apply_promotion, checkpoint_identity, engine, load_arena_ranker,
    log_json, read_json,
)
from village_priority_panel import CAPTURE, HORIZON, STEP, advance_steps, board, choose_pair, distance, neutrals


def priority_move(row, site, previous, first):
    """Intervene once per turn, while the destination is still a known neutral."""
    raw = board(row["packed"])
    if not neutrals(raw)[site]:
        return None
    legal = row["legal"]
    for i, (kind, source, _, _) in enumerate(legal):
        if kind == CAPTURE and source == site:
            return i
    if raw[25, site] != 0:
        return None
    reserved = {src for kind, src, _, _ in legal if kind == CAPTURE}
    steps = advance_steps(legal, site)
    usable = [s for s in steps if s not in reserved and (not first or s == previous)]
    if not usable:
        return None
    src = min(usable, key=lambda s: (distance(steps[s], site), s != previous, distance(s, site), s))
    return next(i for i, action in enumerate(legal) if action[:3] == [STEP, src, steps[src]])


class Intervention:
    """Give one scout priority, retaining all ordinary moves for the rest of the turn."""

    def __init__(self, actor, cases, side):
        self.actor, self.model, self.side = actor, actor.model, side
        self.cases = cases
        self.scouts = {key: c["source"] for key, c in cases.items()}
        self.events = defaultdict(list)

    def commands(self, rows, plans, counts):
        forced = {}
        plans = dict(plans)
        for i, plan in plans.items():
            row = rows[i]
            key = row["root"]
            sample = self.cases[key]
            target = sample["sites"][self.side]
            first = row["commitment_exchange"] == 0
            move = priority_move(row, target, self.scouts[key], first)
            if move is None:
                if first:
                    raise ValueError("verified village fork lost its opening step")
                continue
            kind, source, dest, _ = row["legal"][move]
            if first and (source != sample["source"] or dest != sample["steps"][self.side]):
                raise ValueError("priority disagrees with panel")
            landing = source if kind == CAPTURE else dest
            self.scouts[key] = landing
            # Preserve unrelated orders. Drop a conflicting binding even when no waypoint is offered.
            orders = row["candidates"]
            matching = next((j for j, (k, src, tile) in enumerate(orders)
                             if k in ((0,) if kind == CAPTURE else (1, 2)) and
                             src == source and tile == landing), None)
            if matching is None:
                plans[i] = [j for j in plan if orders[j][0] == 4 or
                            (orders[j][1] != source and orders[j][2] != landing)]
            else:
                plans[i] = append_order(row, plan, matching)
            forced[i] = (move, matching)
        commands = self.actor.commands(rows, plans, counts)
        for i, (move, matched) in forced.items():
            row, cmd = rows[i], commands[i]
            self.events[row["root"]].append({
                "exchange": row["commitment_exchange"], "legal_choice": row["legal"][move],
                "actor_choice": row["legal"][cmd["action"]], "has_order": matched is not None,
            })
            cmd["action"] = move
        return commands


@torch.no_grad()
def collect_batch(args, actor, ranker, hierarchy, batch):
    cases = {item["id"]: item for item in batch}
    archive = batch[0]["archive"]
    with TemporaryDirectory(dir=args.output) as temp:
        seeds = Path(temp, "games.json")
        log_json(seeds, {"seeds": [item["game"] for item in batch]})
        native = argparse.Namespace(engine=args.engine, games=len(batch), seed=batch[0]["game"]["seed"],
                                    turns=30, workers=args.workers, opponent="strategist",
                                    seed_file=seeds, data=None)
        with engine(native) as call:
            if archive == "strategist-opening-v1":
                from scan_village_openings import fingerprint
                roots = call("village_roots", through_turn=batch[0]["through_turn"],
                             min_support_distance=batch[0]["min_support_distance"])
                if any(fingerprint(r) != cases[r["id"]]["fingerprint"] for r in roots):
                    raise ValueError("regenerated opening changed its observation or legal actions")
            else:
                roots = call("planner_roots", archive=archive, per_game=1, root_ids=list(cases),
                             limit=len(batch), game_mode="might", commitments=True)
            lookup = {r["id"]: r for r in roots}
            if set(lookup) != set(cases) or len(roots) != len(batch):
                raise ValueError("not all requested starts replayed")
            for root in roots:
                sample = cases[root["id"]]
                check = choose_pair(board(root["packed"]), root["legal"])
                if not check or list(check[3:]) != [sample["source"], *sample["sites"], *sample["steps"]]:
                    raise ValueError("the legal fork pair changed on replay")
            results = []
            active = {r["id"] for r in roots if 3 <= r["turn"] <= 18 and len(goal_catalog(r)) >= PROPOSALS}
            for enabled in (True, False):
                group = [r for r in roots if (r["id"] in active) == enabled]
                if not group:
                    continue
                network = hierarchy if enabled else None
                if enabled:
                    _, targets, proposals = propose(network, actor, group, True)
                    choices = {k: v["goals"][v["chosen"]] for k, v in proposals.items()}
                else:
                    targets = {}
                    choices = {r["id"]: {"target": None, "keep": 0} for r in group}
                specs = [[choices[r["id"]]] if r["id"] in choices else [] for r in roots]
                branches = defaultdict(list)
                # Three calls permit identical high-level specs without introducing a new game rule.
                for side in (0, 1, None):
                    player = actor if side is None else Intervention(actor, cases, side)
                    output = rollouts(call, player, ranker, roots, specs, lookup, network, targets, False)
                    for key in choices:
                        branch, = output[key]
                        rounds = branch["rounds"]
                        if (not 1 <= len(rounds) <= HORIZON or
                                (len(rounds) < HORIZON and rounds[-1]["result"] is None)
                                or branch["value"] not in (0, .5, 1) or not branch["outcome"]):
                            raise ValueError("missing endpoint or terminal result")
                        priority = None if side is None else cases[key]["sites"][side]
                        events = [] if side is None else player.events[key]
                        branches[key].append({**branch, "id": f"{key}:{len(branches[key])}",
                                              "branch": len(branches[key]), "priority": priority, "events": events})
                for root in group:
                    record = {k: root[k] for k in ("id", "seed", "seat", "turn", "packed")}
                    sample = cases[root["id"]]
                    results.append(dict(**record, sites=sample["sites"], source=sample["source"],
                                        split=sample["split"], game=sample["game"], hierarchy=enabled,
                                        branches=branches[root["id"]]))
    return results


def lane(args, index):
    torch.set_num_threads(args.threads)
    actor = FrozenActor(args)
    panel = read_json(args.panel)
    rows = panel["selected"]
    seeds = {r["game"]["seed"] for r in rows}
    if len(seeds) != len(rows):
        raise ValueError("use one start per map")
    actor.check_seeds(seeds)
    ranker = load_arena_ranker("learned", args.ranker, actor.model, seeds)
    payload = torch.load(args.hierarchy, weights_only=True, map_location="cpu")
    if payload["actor"] != actor.identity or seeds.intersection(payload["train_seeds"]):
        raise ValueError("incompatible hierarchy or overlapping maps")
    hierarchy = load_hierarchy(payload, actor.model.core.latent)
    groups = defaultdict(list)
    for r in rows:
        groups[r["archive"]].append(r)
    spec = {"actor": actor.identity, "ranker": checkpoint_identity(args.ranker),
            "hierarchy": checkpoint_identity(args.hierarchy), "panel": checkpoint_identity(args.panel),
            "engine": checkpoint_identity(args.engine), "batch": args.batch, "threads": args.threads,
            "collector": checkpoint_identity(Path(__file__)), "selector": checkpoint_identity(Path(__file__).with_name("village_priority_panel.py"))}
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.output / "config.json"
    if config.exists() and read_json(config) != spec:
        raise ValueError("cannot mix protocols")
    if index == 0:
        with TemporaryDirectory(dir=args.output) as tmp:
            staged = Path(tmp, "config.json")
            log_json(staged, spec)
            staged.replace(config)
    stats = []
    number = -1
    for group in groups.values():
        for offset in range(0, len(group), args.batch):
            number += 1
            if args.batches and number >= args.batches:
                return stats
            if number % args.lanes != index:
                continue
            batch = group[offset:offset + args.batch]
            path = args.output / f"forks_{number:03}.jsonl.gz"
            info = path.with_suffix(".json")
            if not info.exists():
                started = time.monotonic()
                results = collect_batch(args, actor, ranker, hierarchy, batch)
                with TemporaryDirectory(dir=args.output) as tmp:
                    staged = Path(tmp, path.name)
                    with gzip.open(staged, "wt", compresslevel=4) as stream:
                        for row in results:
                            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    staged.replace(path)
                counts = Counter()
                for row in results:
                    a, b, c = row["branches"]
                    av, bv = [board(x["rounds"][-1]["packed"])[31] > 0 for x in (a, b)]
                    left, right = row["sites"]
                    swap = bool(av[left] and not av[right] and bv[right] and not bv[left])
                    counts["swap"] += int(swap)
                    counts["decisive_swap"] += int(swap and a["value"] != b["value"])
                    counts["ab_disagree"] += int(a["value"] != b["value"])
                    counts["slate_disagree"] += int(len({a["value"], b["value"], c["value"]}) > 1)
                log_json(info, {"file": checkpoint_identity(path), "rows": len(results),
                                "seconds": time.monotonic() - started, **counts})
            report = read_json(info)
            if report["file"] != checkpoint_identity(path):
                raise ValueError("archive file changed")
            stats.append(report)
            print(path.name, {k: v for k, v in report.items() if k != "file"}, flush=True)
    return stats


def run(args):
    if args.lanes == 1:
        stats = lane(args, 0)
    else:
        with ProcessPoolExecutor(args.lanes) as pool:
            jobs = [pool.submit(lane, args, i) for i in range(args.lanes)]
            stats = [entry for job in jobs for entry in job.result()]
    if sum(r["rows"] for r in stats) == len(read_json(args.panel)["selected"]):
        log_json(args.output / "complete.json", sorted(stats, key=lambda item: item["file"]["path"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--engine", default=PROJECT / "target/profiling/world_pilot", type=Path)
    parser.add_argument("--hierarchy", default=PROJECT / "diagnostics/portfolio_hierarchy_20261209/fit1.pt", type=Path)
    parser.add_argument("--threads", default=3, type=int)
    parser.add_argument("--workers", default=6, type=int)
    parser.add_argument("--batch", default=36, type=int)
    parser.add_argument("--lanes", default=1, type=int)
    parser.add_argument("--batches", type=int)
    args = parser.parse_args()
    if min(args.threads, args.workers, args.batch, args.lanes) < 1:
        parser.error("workers, threads, lanes and batch must be positive")
    args.panel, args.output = args.panel.resolve(), args.output.resolve()
    args = argparse.Namespace(**vars(args), command="arena", checkpoint=None, parent=None, focused=None,
                              parent_only=False, ranker=None, seed_file=None, versus=None, opponent="strategist")
    apply_promotion(args, parser)
    run(args)


if __name__ == "__main__":
    main()
