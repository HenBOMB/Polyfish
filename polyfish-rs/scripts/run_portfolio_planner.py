"""Collect exact portfolio alternatives and play the promoted portfolio agent."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from tempfile import TemporaryDirectory
import time

import torch

from run_portfolio_adherence import actor_scores, engine, features, load_head, log_json, read_json
from world_pilot_portfolio_model import ATTACK_ORDER, MAX_ORDERS
from world_pilot_portfolio_train import load_portfolio, order_binding


ATTACK, STEP, CAPTURE, ABILITY, SUMMON, HARVEST, BUILD, RESEARCH, END_TURN = (1, 2, 3, 4, 5, 6, 7, 8, 10)
PLANNERS = ("strategist-five", "strategist", "learned", "learned-masked", "imitation")
LEARNED = PLANNERS[2:]
MAX_BRANCHES = 8
ACTOR_BATCH = 64
PROJECT = Path(__file__).resolve().parents[1]
PROMOTED = PROJECT / "portfolio_active.json"


def distance(source, target):
    return max(abs(source // 11 - target // 11), abs(source % 11 - target % 11))


def targeted_scores(reference, head, x, base, row, counts, scoped=False):
    """Apply the restricted reranking used on the December 9 focused checkpoint."""
    if head is None:
        return actor_scores(head, x, base, row, scoped)
    incumbent = actor_scores(reference, x, base, row, scoped)
    active = [(order, tech) for order, tech, enabled in zip(row["orders"], row["tech_codes"], row["active"], strict=True)
              if enabled]
    legal = row["legal"]
    best = int(incumbent.argmax())
    chosen, source, _, _ = legal[best]
    captures = {target for (kind, _, target), _ in active if kind == 0}
    if chosen == CAPTURE or any(action == CAPTURE and tile in captures for action, tile, _, _ in legal):
        return incumbent

    research = {code for (kind, _, _), code in active if kind == 4 and code is not None}
    attacking = {tile for (kind, _, tile), _ in active if kind == ATTACK_ORDER}
    alternatives = {}
    for i, (action, actor, target, option) in enumerate(legal):
        if action == RESEARCH and option in research and chosen in (SUMMON, HARVEST, BUILD, RESEARCH, END_TURN):
            alternatives[i] = "technology"
        if not attacking or chosen not in (ATTACK, STEP, ABILITY, END_TURN):
            continue
        if action == ATTACK and target in attacking:
            alternatives[i] = "attack"
        if action == STEP and source == actor and any(distance(target, city) < distance(actor, city) for city in attacking):
            alternatives[i] = "attack"

    alternatives.pop(best, None)
    if not alternatives:
        return incumbent
    counts["compared"] += 1
    updated = actor_scores(head, x, base, row, scoped)
    picked = max(sorted([best, *alternatives]), key=lambda index: updated[index].item())
    if picked == best:
        return incumbent
    counts[alternatives[picked]] += 1
    result = incumbent.clone()
    result[picked] = incumbent.max() + 1
    return result


def checkpoint_identity(path):
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def choose_actor_action(scores, row, counts):
    picked = int(scores.argmax())
    spending = row.get("commitment_spending")
    if spending is not None:
        blocked, research = spending
        if picked in blocked:
            eligible = scores.clone()
            eligible[blocked] = -torch.inf
            picked = int(eligible.argmax())
            counts["commitment_spending_deferred"] += 1
        if research is not None and row["legal"][picked][0] == END_TURN:
            picked = research
            counts["commitment_research"] += 1
    defense = row.get("capital_recovery")
    if defense and picked in defense["exposed_attacks"]:
        counts["capital_attacks_avoided"] += 1
        return defense["recover"]
    return picked


class FrozenActor:
    def __init__(self, args):
        self.model, payload = load_portfolio(args.checkpoint, torch.device("cpu"))
        # The promoted artifacts are verified together by content, including after relocation.
        base = None if args.promoted else args.checkpoint
        self.reference, trained = load_head(args.parent, base)
        self.head = None
        self.seeds = set(payload["train_seeds"]) | set(trained)
        self.validation_seeds = set(payload.get("validation_seeds", ()))
        self.identity = {"base": checkpoint_identity(args.checkpoint), "parent": checkpoint_identity(args.parent),
                         "scoring": "parent" if args.parent_only else "restricted-technology-attack"}
        if not args.parent_only:
            self.head, trained = load_head(args.focused, base)
            self.seeds.update(trained)
            self.identity["focused"] = checkpoint_identity(args.focused)

    def check_seeds(self, seeds, allow_overlap=False):
        seeds = set(seeds)
        overlap = sorted(seeds & self.seeds)
        if overlap and not allow_overlap:
            raise ValueError(f"the experiment overlaps frozen actor training maps: {overlap}")
        validation = sorted(seeds & self.validation_seeds)
        if validation:
            raise ValueError(f"the experiment overlaps frozen actor validation maps: {validation}")
        return overlap

    @torch.no_grad()
    def commands(self, rows, plans, counts):
        commands = [None] * len(rows)
        live = [i for i, row in enumerate(rows) if not row["terminal"]]
        for start in range(0, len(live), ACTOR_BATCH):
            ids = live[start:start + ACTOR_BATCH]
            examples = [assign_orders(rows[i], plans.get(i)) for i in ids]
            for i, row, (x, base) in zip(ids, examples, features(self.model, examples), strict=True):
                stats = counts[i]
                stats["actions"] += 1
                if self.head is None:
                    scores = actor_scores(self.reference, x, base, row)
                else:
                    scores = targeted_scores(self.reference, self.head, x, base, row, stats)
                if not torch.isfinite(scores).all().item():
                    raise ValueError("the frozen actor emitted a non-finite score")
                commands[i] = {"plan": plans.get(i), "action": choose_actor_action(scores, row, stats)}
        return commands


def assign_orders(row, plan):
    if plan is None:
        if row["fresh"]:
            raise ValueError("a fresh turn needs planner assignments")
        return row
    if not row["fresh"]:
        raise ValueError("an active turn cannot receive a second portfolio")
    return {**row, "orders": [row["candidates"][j] for j in plan],
            "tech_codes": [row["tech_codes"][j] for j in plan], "active": [True] * len(plan)}


def make_slate(row, catalogue_ablation=False):
    """Offer up to eight compatible portfolios from the legal catalog."""
    candidates = row["candidates"]
    bindings = [order_binding(order) for order in candidates]
    rng = random.Random(row["packed"])
    plans, sources, seen = [], [], {}

    def compatible(left, right):
        a, b = bindings[left], bindings[right]
        return a[0] != b[0] and a[1] != b[1]

    def add(plan, source):
        key = tuple(sorted(plan))
        if key in seen:
            return seen[key]
        if (len(plan) > MAX_ORDERS or any(not 0 <= i < len(bindings) for i in plan)
                or any(not compatible(i, j) for offset, i in enumerate(plan) for j in plan[:offset])):
            raise ValueError(f"incompatible {source} portfolio at seed {row['seed']}, turn {row['turn']}")
        if len(plans) == MAX_BRANCHES:
            raise ValueError("portfolio slate exceeded the branch cap")
        seen[key] = len(plans)
        plans.append(list(plan))
        sources.append(source)
        return seen[key]

    expanded = row["teacher_selected"]
    five = row["teacher_five"]
    strategist = add(expanded, "strategist")
    strategist_five = add(five, "strategist-five") if catalogue_ablation else None
    add([], "empty")

    attack_pair = None
    attack_indices = [i for i, order in enumerate(candidates) if order[0] == ATTACK_ORDER]
    if catalogue_ablation and attack_indices:
        without_attack = [i for i in expanded if i not in attack_indices]
        attack = next((i for i in expanded if i in attack_indices), None)
        if attack is None:
            attack = min(attack_indices, key=lambda a: sum(not compatible(a, i) for i in without_attack))
        matched = [i for i in without_attack if compatible(attack, i)][:MAX_ORDERS - 1]
        attack_pair = [add(matched, "matched-no-attack"), add([*matched, attack], "matched-attack")]

    candidate_order = list(range(len(candidates)))
    rng.shuffle(candidate_order)
    edit_base = (five or expanded) if catalogue_ablation else expanded
    dropped = [edit_base[:i] + edit_base[i + 1:] for i in range(len(edit_base))]
    extended = [[*edit_base, i] for i in candidate_order
                if len(edit_base) < MAX_ORDERS and all(compatible(i, j) for j in edit_base)]
    swapped = [[*plan, i] for plan in dropped for i in candidate_order
               if i not in edit_base and all(compatible(i, j) for j in plan)]
    for label, options in (("swap", swapped), ("drop", dropped), ("add", extended)):
        if len(plans) == MAX_BRANCHES - 1:
            break
        variation = next((plan for plan in options if tuple(sorted(plan)) not in seen), None)
        if variation is not None:
            add(variation, label)

    for _ in range(32):
        if not candidate_order or len(plans) == MAX_BRANCHES:
            break
        rng.shuffle(candidate_order)
        wanted = rng.randint(1, min(len(candidates), MAX_ORDERS))
        random_plan = []
        for i in candidate_order:
            if all(compatible(i, j) for j in random_plan):
                random_plan.append(i)
                if len(random_plan) == wanted:
                    break
        if tuple(sorted(random_plan)) not in seen:
            add(random_plan, "random")
            if catalogue_ablation:
                break

    return {"portfolios": plans, "portfolio_sources": sources,
            "strategist": strategist, "strategist_five": strategist_five, "attack_pair": attack_pair}


def collect_branches(call, actor, roots, plans):
    expected = [(row["id"], i) for row, choices in zip(roots, plans, strict=True) for i in range(len(choices))]
    rows = call("planner_fork", plans=plans)
    if (any(row["terminal"] or row["fresh"] for row in rows)
            or [(row["root"], row["branch"]) for row in rows] != expected):
        raise ValueError("the fork panel did not return the requested assigned branches in order")
    traces = [[] for _ in rows]
    counts = [Counter() for _ in rows]
    for _ in range(256):
        if all(row["terminal"] for row in rows):
            break
        commands = actor.commands(rows, {}, counts)
        for row, command, trace in zip(rows, commands, traces, strict=True):
            if command is not None:
                trace.append(row["legal"][command["action"]])
        rows = call("step", commands=commands)
    if not all(row["terminal"] for row in rows):
        raise ValueError("the fork panel exceeded the actor action guard")
    results = call("planner_results")
    if (not all(row["terminal"] for row in results)
            or [(row["root"], row["branch"]) for row in results] != expected):
        raise ValueError("the fork panel did not complete in root and branch order")

    by_root = {}
    for result, trace, stats in zip(results, traces, counts, strict=True):
        by_root.setdefault(result["root"], []).append({**result, "action_trace": trace, "actor_counts": stats})
    return by_root, sum(counts, Counter())


def collect(args):
    started = time.monotonic()
    actor = FrozenActor(args)
    diversity = Counter(branches=0, distinct_action_roots=0, distinct_value_roots=0)
    actor_counts = Counter()
    root_ids = read_json(args.root_ids) if args.root_ids is not None else None
    if root_ids is not None and (not isinstance(root_ids, list)
                                 or not 0 < len(root_ids) <= args.limit
                                 or not all(isinstance(key, str) for key in root_ids)
                                 or len(set(root_ids)) != len(root_ids)):
        raise ValueError("requested roots must be a nonempty list of distinct turn ids within the root limit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp, args.output.name)
        with engine(args) as call, gzip.open(staged, "wt", compresslevel=2) as output:
            roots = call("planner_roots", archive=str(args.archive), per_game=args.per_game, limit=args.limit,
                         game_mode=args.game_mode, root_ids=root_ids)
            if not roots or len(roots) > args.limit or len({row["id"] for row in roots}) != len(roots):
                raise ValueError("the collector returned an invalid root panel")
            if root_ids is not None and {row["id"] for row in roots} != set(root_ids):
                raise ValueError("the collector could not match the requested archived turns")
            overlap = actor.check_seeds((row["seed"] for row in roots), args.allow_actor_training_maps)
            slates = [make_slate(row, catalogue_ablation=args.game_mode == "domination") for row in roots]
            for start in range(0, len(roots), args.batch_roots):
                end = min(start + args.batch_roots, len(roots))
                plans = [slate["portfolios"] if start <= i < end else [] for i, slate in enumerate(slates)]
                by_root, batch_counts = collect_branches(call, actor, roots, plans)
                actor_counts.update(batch_counts)
                for row, slate in zip(roots[start:end], slates[start:end], strict=True):
                    branches = by_root[row["id"]]
                    record = {key: row[key] for key in (
                        "id", "seed", "seat", "turn", "game_mode", "packed", "candidates", "attacks")}
                    record.update(slate, branches=branches)
                    output.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                    diversity["branches"] += len(branches)
                    diversity["distinct_action_roots"] += len({tuple(map(tuple, branch["action_trace"]))
                                                               for branch in branches}) > 1
                    diversity["distinct_value_roots"] += len({branch["value"] for branch in branches}) > 1
        staged.replace(args.output)
    report = {"roots": len(roots), "seeds": sorted({row["seed"] for row in roots}), "game_mode": args.game_mode,
              "attack_roots": sum(bool(row["attacks"]) for row in roots),
              **diversity,
              "slate_sources": Counter(label for slate in slates for label in slate["portfolio_sources"]),
              "actor_counts": actor_counts, "actor": actor.identity, "archive": str(args.archive),
              "actor_training_overlap": {"seeds": overlap, "maps": len(overlap),
                                         "roots": sum(row["seed"] in actor.seeds for row in roots)},
              "per_game": args.per_game, "limit": args.limit, "batch_roots": args.batch_roots,
              "requested_roots": str(args.root_ids) if args.root_ids is not None else None,
              "seconds": time.monotonic() - started}
    if args.report:
        log_json(args.report, report)
    print(json.dumps(report), flush=True)


def choose_plans(planner, ranker, model, rows, catalogue_ablation=False):
    if planner not in LEARNED:
        field = "teacher_five" if planner == "strategist-five" else "teacher_selected"
        return [row[field] for row in rows]
    from train_portfolio_ranker import select_ranker

    slates = [{**row, **make_slate(row, catalogue_ablation)} for row in rows]
    selected = select_ranker(ranker, model, slates, mask_attack=planner == "learned-masked")
    return [row["portfolios"][i] for row, i in zip(slates, selected, strict=True)]


def load_arena_ranker(planner, path, model, seeds):
    if planner not in LEARNED:
        return None
    from train_portfolio_ranker import load_ranker

    ranker = load_ranker(path, model)
    if ranker.variant not in (("imitation",) if planner == "imitation" else ("direct", "slow")):
        raise ValueError(f"ranker variant {ranker.variant} cannot play as {planner}")
    overlap = set(seeds) & (ranker.train_seeds | ranker.validation_seeds)
    if overlap:
        raise ValueError(f"the arena overlaps ranker development maps: {sorted(overlap)}")
    return ranker


def arena_orientation(args, actor, rankers, seeds, seat):
    direct = args.versus is not None
    bound = args.opponent == "strategist-bound" and not direct
    native = argparse.Namespace(**(vars(args) | {"opponent": "strategist" if bound else args.opponent}))
    with engine(native) as call:
        rows = call("start", arena=not direct, teacher_goals=True, goal_bound_opponent=bound,
                    play_metrics=bound, replay_seat=args.replay_seat, game_mode=args.game_mode,
                    capital_safety=args.capital_safety)
        if args.capital_safety and any("capital_recovery" not in row for row in rows if not row["terminal"]):
            raise ValueError("the arena engine does not provide capital-risk checks")
        if len(rows) != len(seeds) * (1 if direct else 2):
            raise ValueError("the arena did not start the expected games")
        board_counts = [{1: Counter(), 2: Counter()} for _ in rows]
        for _ in range(256 * (args.turns + 1)):
            live = [i for i, row in enumerate(rows) if not row["terminal"]]
            if not live:
                break
            routes = {i: int(direct and rows[i]["seat"] != seat) for i in live}
            plans = {}
            for arm, planner in enumerate((args.planner, args.versus)):
                ids = [i for i in live if rows[i]["fresh"] and routes[i] == arm]
                if ids:
                    choices = choose_plans(planner, rankers[arm], actor.model, [rows[i] for i in ids],
                                           args.catalogue_ablation or planner == "learned-masked")
                    for i, plan in zip(ids, choices, strict=True):
                        row = rows[i]
                        plans[i] = plan
                        stats = board_counts[i][row["seat"]]
                        attack_orders = sum(row["candidates"][j][0] == ATTACK_ORDER for j in plan)
                        stats["planner_turns"] += 1
                        stats["attack_catalog_turns"] += any(order[0] == ATTACK_ORDER for order in row["candidates"])
                        stats["attack_turns"] += bool(attack_orders)
                        stats["attack_orders"] += attack_orders
            decision_counts = {i: board_counts[i][rows[i]["seat"]] for i in live}
            rows = call("step", commands=actor.commands(rows, plans, decision_counts))
        if args.replay_output:
            replay = call("export_replay")
            args.replay_output.parent.mkdir(parents=True, exist_ok=True)
            with args.replay_output.open("x") as output:
                json.dump(replay, output, separators=(",", ":"), allow_nan=False)
    expected = {(seed, side) for seed in seeds for side in ((seat,) if direct else (1, 2))}
    found = {(row["seed"], seat if direct else row["seat"]) for row in rows}
    if not all(row["terminal"] for row in rows) or found != expected or len(rows) != len(expected):
        raise ValueError("the arena did not finish its requested maps and seats")
    if not direct and any(row["opponent"] != native.opponent or row["goal_bound_opponent"] != bound
                          for row in rows):
        raise ValueError("the arena did not use the requested opponent planner and actor")
    played = []
    for row, counts in zip(rows, board_counts, strict=True):
        focal = seat if direct else row["seat"]
        if not counts[focal]["actions"] or bool(counts[3 - focal]["actions"]) != direct:
            raise ValueError("the arena did not route the frozen actor to the requested seats")
        if bound:
            native_routes = row["bound_routes"]
            if not native_routes["actions"] or not native_routes["planner_turns"]:
                raise ValueError("the arena did not execute a bound Strategist turn")
            counts[3 - focal].update(actions=native_routes["actions"], planner_turns=native_routes["planner_turns"],
                                    attack_orders=native_routes["orders"][ATTACK_ORDER])
        played.append({**row, "seat": focal, "route_counts": counts})
    return played


def gameplay_summary(rows, focal):
    sides = [row["outcome"]["sides"][focal(row["seat"]) - 1] for row in rows]
    victories = [side["score"] for row, side in zip(rows, sides, strict=True)
                 if row["results"][side["player"] - 1] > 0]
    events = [side["events"] for side in sides]
    style = [event["play_style"] for event in events]
    first_village = [row["first_village_turn"] for row in style if row["first_village_turn"] is not None]
    first_giant = [row["first_giant_turn"] for row in style if row["first_giant_turn"] is not None]
    kills = sum(side["kills"] for side in sides)
    deaths = sum(side["casualties"] for side in sides)
    return {"games": len(sides), "mean_first_village_turn": mean(first_village) if first_village else None,
            "games_with_village": len(first_village),
            "mean_neutral_villages_captured": mean(row["villages_captured"] for row in events),
            "mean_villages_lost": mean(row["cities_lost"] for row in events),
            "mean_villages_taken": mean(row["enemy_cities_captured"] for row in events),
            "kills": kills, "deaths": deaths, "kill_death_ratio": kills / deaths if deaths else None,
            "mean_army_stars_lost": mean(row["army_stars_lost"] for row in events),
            "mean_army_stars_produced": mean(row["army_stars_produced"] for row in style),
            "mean_unique_unit_types_produced": mean(len(row["unit_types_produced"]) for row in style),
            "mean_score_when_winning": mean(victories) if victories else None,
            "mean_first_giant_turn": mean(first_giant) if first_giant else None,
            "games_with_giant": len(first_giant), "mean_giants_produced": mean(row["giants_produced"] for row in style)}


def paired_score_interval(rows):
    scores = {}
    for row in rows:
        scores.setdefault(row["seed"], []).append((1 + row["results"][row["seat"] - 1]) / 2)
    if any(len(pair) != 2 for pair in scores.values()):
        return None
    pairs = [mean(pair) for pair in scores.values()]
    rng = random.Random(42)
    draws = sorted(mean(rng.choices(pairs, k=len(pairs))) for _ in range(5000))
    return [draws[125], draws[4875]]


def arena(args):
    started = time.monotonic()
    seeds = [row["seed"] for row in read_json(args.seed_file)["seeds"][:args.games]]
    if len(seeds) != args.games or len(set(seeds)) != len(seeds):
        raise ValueError("the seed file must contain the requested number of distinct maps")
    actor = FrozenActor(args)
    actor.check_seeds(seeds)
    rankers = (load_arena_ranker(args.planner, args.ranker, actor.model, seeds),
               load_arena_ranker(args.versus, args.versus_ranker or args.ranker, actor.model, seeds))
    orientations = (args.seat,) if not args.versus or args.seat else (1, 2)
    rows = [row for seat in orientations for row in arena_orientation(args, actor, rankers, seeds, seat)]
    same_policy = args.versus == args.planner and (args.versus_ranker or args.ranker) == args.ranker
    if same_policy and len(orientations) == 2:
        results = {seat: {row["seed"]: row["results"] for row in rows if row["seat"] == seat} for seat in (1, 2)}
        if results[1] != results[2]:
            raise ValueError("the same-planner arena changed outcomes when the seats swapped")
    outcomes = [row["results"][row["seat"] - 1] for row in rows]
    route_counts = {role: sum((row["route_counts"][side(row["seat"])] for row in rows), Counter())
                    for role, side in (("planner", lambda seat: seat), ("opponent", lambda seat: 3 - seat))}
    report = {"games": len(rows), "maps": len(seeds), "wins": sum(x > 0 for x in outcomes),
              "draws": sum(x == 0 for x in outcomes), "losses": sum(x < 0 for x in outcomes),
              "game_mode": args.game_mode,
              "planner": args.planner, "opponent": args.versus or args.opponent,
              "direct": args.versus is not None, "actor": actor.identity, "route_counts": route_counts,
              "ranker": str(args.ranker) if args.ranker else None,
              "versus_ranker": str(args.versus_ranker) if args.versus_ranker else None,
              "catalogue_ablation": args.catalogue_ablation,
              "capital_safety": args.capital_safety,
              "paired_score_interval": paired_score_interval(rows),
              "seed_file": str(args.seed_file), "seeds": seeds, "max_turns": args.turns,
              "seconds": time.monotonic() - started}
    if args.opponent == "strategist-bound" and args.versus is None:
        report["gameplay"] = {"planner": gameplay_summary(rows, lambda seat: seat),
                              "strategist": gameplay_summary(rows, lambda seat: 3 - seat)}
    log_json(args.output, {**report, "rows": rows})
    print(json.dumps(report), flush=True)


def absolute(path):
    return Path(path).resolve()


def apply_promotion(args, parser):
    arena = args.command == "arena"
    paths = ("checkpoint", "parent", "focused", "ranker") if arena else ("checkpoint", "parent", "focused")
    selected = not any(getattr(args, field) for field in paths if field != "ranker") and not args.parent_only
    args.promoted = selected
    if selected:
        manifest = read_json(PROMOTED)
        if (manifest["version"], manifest["catalog"], manifest["actor_gate"]) != (
                1, "six-kind", "restricted-technology-attack"):
            parser.error("unknown promoted portfolio configuration")
        for field in paths:
            if field == "ranker" and args.ranker is not None:
                continue
            entry = manifest[field]
            path = PROJECT / entry["path"]
            if not path.is_file() or checkpoint_identity(path)["sha256"] != entry["sha256"]:
                parser.error(f"promoted {field} checkpoint is missing or has changed: {path}")
            setattr(args, field, path)
        if arena:
            args.seed_file = args.seed_file or PROJECT / manifest["seed_file"]
            if getattr(args, "capital_safety", None) is None:
                args.capital_safety = manifest.get("capital_safety", False)
    if not args.checkpoint or not args.parent or not (args.focused or args.parent_only):
        parser.error("supply --checkpoint, --parent and --focused or --parent-only, or use the promoted arena defaults")
    if args.command == "arena" and not args.seed_file:
        parser.error("the arena requires --seed-file")
    if arena:
        args.capital_safety = bool(args.capital_safety)
    args.opponent = args.opponent or ("strategist-bound" if arena and selected and not args.versus else "strategist")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    collect_cli = subs.add_parser("collect")
    collect_cli.add_argument("--archive", type=absolute, required=True)
    collect_cli.add_argument("--per-game", type=int, default=4)
    collect_cli.add_argument("--limit", type=int, default=128)
    collect_cli.add_argument("--batch-roots", type=int, default=64)
    collect_cli.add_argument("--allow-actor-training-maps", action="store_true",
                             help="allow archive maps from the frozen actor's training set")
    collect_cli.add_argument("--report", type=absolute)
    collect_cli.add_argument("--root-ids", type=absolute, help="collect a JSON list of specified archived turns")
    arena_cli = subs.add_parser("arena")
    arena_cli.add_argument("--planner", choices=PLANNERS, default="learned")
    arena_cli.add_argument("--ranker", type=absolute)
    arena_cli.add_argument("--versus", choices=PLANNERS, help="play both orientations against a second planner")
    arena_cli.add_argument("--versus-ranker", type=absolute)
    arena_cli.add_argument("--seat", type=int, choices=(1, 2), help="play only this orientation with --versus")
    arena_cli.add_argument("--catalogue-ablation", action="store_true", help="reproduce the old matched Attack slate")
    arena_cli.add_argument("--capital-safety", action=argparse.BooleanOptionalAction,
                           help="replace a garrison attack with Recover if it exposes the capital in Might")
    arena_cli.add_argument("--replay-output", type=absolute, help="save one arena game as a canonical replay")
    arena_cli.add_argument("--replay-seat", type=int, choices=(1, 2), help="Learned's seat in the saved replay")
    for command in (collect_cli, arena_cli):
        command.add_argument("--game-mode", choices=("might", "domination"), default="might")
        command.add_argument("--engine", type=absolute, default=PROJECT / "target/profiling/world_pilot")
        command.add_argument("--checkpoint", type=absolute)
        command.add_argument("--parent", type=absolute)
        execution = command.add_mutually_exclusive_group()
        execution.add_argument("--focused", type=absolute)
        execution.add_argument("--parent-only", action="store_true")
        command.add_argument("--seed-file", type=absolute)
        command.add_argument("--games", type=int, default=100 if command is arena_cli else 32)
        command.add_argument("--seed", type=int, default=1)
        command.add_argument("--turns", type=int, default=30)
        command.add_argument("--workers", type=int, default=8)
        opponents = ("strategist", "greedy", "strategist-bound") if command is arena_cli else ("strategist", "greedy")
        command.add_argument("--opponent", choices=opponents)
        command.add_argument("--output", type=absolute, required=True)
        command.set_defaults(data=None)
    args = parser.parse_args()
    apply_promotion(args, parser)
    if min(args.games, args.turns, args.workers) < 1:
        parser.error("games, turns and workers must be positive")
    if args.command == "collect":
        if min(args.per_game, args.limit, args.batch_roots) < 1:
            parser.error("per-game, limit and batch-roots must be positive")
    else:
        if (args.replay_output is not None or args.replay_seat is not None) and (
                not args.replay_output or not args.replay_seat or args.games != 1 or args.versus
                or args.opponent != "strategist-bound"):
            parser.error("replay export requires --replay-output, --replay-seat, one map, and bound Strategist")
        if args.versus and args.opponent == "strategist-bound":
            parser.error("use --opponent strategist-bound for the full Strategist agent, without --versus")
        if args.planner in LEARNED and args.ranker is None:
            parser.error("the selected planner requires --ranker")
        if args.versus in LEARNED and (args.versus_ranker or args.ranker) is None:
            parser.error("the direct opponent requires --versus-ranker or --ranker")
        if args.versus is None and (args.seat or args.versus_ranker):
            parser.error("--seat and --versus-ranker require --versus")
    torch.set_num_threads(4)
    {"collect": collect, "arena": arena}[args.command](args)


if __name__ == "__main__":
    main()
