"""Play the hierarchy against a fixed opponent in both seats."""

import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import mean
import time

import torch

from evaluate_portfolio_commitments import paired_interval
from portfolio_hierarchy import (
    HORIZON, PROPOSALS, choose_with_inertia, conditional_slate, goal_catalog, goal_key,
    goal_tensor, load_hierarchy, planner_board_inputs, portfolio_features,
)
from run_portfolio_planner import (
    FrozenActor, PROJECT, apply_promotion, choose_plans, engine, load_arena_ranker,
    log_json, read_json,
)


def review_goals(call, actor, hierarchy, rows, fresh, targets, counts, reviews, margin):
    eligible = {}
    incumbents = {}
    for i in fresh:
        row = rows[i]
        active = "commitment_spec" in row
        if margin is None and active:
            continue
        if margin is not None and "incumbent_goal" not in row:
            raise ValueError("the engine did not provide the live goal for review")
        incumbent = row.get("incumbent_goal") if margin is not None else None
        catalog = goal_catalog(row, incumbent)
        if active or (3 <= row["turn"] <= 18 and len(catalog) >= (2 if incumbent else PROPOSALS)):
            eligible[i] = catalog
            incumbents[i] = incumbent
    if not eligible:
        return
    z, spatial = planner_board_inputs(hierarchy, actor.model, [rows[i]["packed"] for i in eligible])
    code, valid = goal_tensor(list(eligible.values()))
    prior = torch.tensor([
        next((j for j, goal in enumerate(catalog) if incumbent and goal_key(goal) == goal_key(incumbent)), -1)
        for catalog, incumbent in zip(eligible.values(), incumbents.values(), strict=True)
    ])
    indices, forecasts, logits = hierarchy.plan(z, code, valid, prior if margin is not None else None, spatial)
    selected = choose_with_inertia(indices, logits, prior if margin is not None else None, margin)
    assignments = [None] * len(rows)
    values = logits.sigmoid()
    for j, (i, catalog) in enumerate(eligible.items()):
        row = rows[i]
        active = "commitment_spec" in row
        incumbent = incumbents[i]
        slot = int(selected[j])
        goal = catalog[int(indices[j, slot])]
        retained = incumbent is not None and goal_key(goal) == goal_key(incumbent)
        decision = "keep" if active else "renew"
        if not retained:
            decision = "switch" if incumbent is not None else ("replace_finished" if active else "start")
        if margin is not None:
            incumbent_value = float(values[j, indices[j].eq(prior[j])][0]) if incumbent else None
            challenger_value = float(values[j].max())
            counts[f"review_{decision}"] += 1
            if retained and challenger_value > incumbent_value:
                counts["switches_blocked_by_margin"] += 1
            reviews.append({
                "seed": row["seed"], "seat": row["seat"], "turn": row["turn"],
                "elapsed": row.get("commitment_exchange"), "incumbent": incumbent,
                "goal": goal, "decision": decision, "incumbent_value": incumbent_value,
                "best_value": challenger_value, "selected_value": float(values[j, slot]),
            })
        if active and retained:
            continue
        assignments[i] = goal
        targets[i] = forecasts[j, slot]
        counts["five_turn_intents"] += 1
        counts["goal_technology" if goal["target"] is not None
               else f"goal_{goal.get('strategy', 'normal')}"] += 1
    if not any(goal is not None for goal in assignments):
        return
    updated = call("assign_commitments", goals=assignments)
    if [i for i, _ in updated] != [i for i in eligible if assignments[i] is not None]:
        raise ValueError("the engine assigned the wrong batch of high goals")
    for i, row in updated:
        if (row["packed"], row["legal"]) != (rows[i]["packed"], rows[i]["legal"]):
            raise ValueError("assigning a high goal changed the live board or legal moves")
        if row["commitment_exchange"] != 0:
            raise ValueError("a new high goal must start a fresh window")
        rows[i] = row


@torch.no_grad()
def play(args, actor, ranker, hierarchy, seeds):
    started = time.monotonic()
    bound = args.opponent == "strategist-bound"
    native = argparse.Namespace(**(vars(args) | {"opponent": "strategist" if bound else args.opponent, "data": None}))
    counts = Counter()
    reviews = []
    with engine(native) as call:
        rows = call("start", arena=True, teacher_goals=True, goal_bound_opponent=bound,
                    game_mode="might", capital_safety=True, hierarchy_arena=hierarchy is not None)
        actor_counts = [Counter() for _ in rows]
        targets = {}
        for _ in range(256 * (args.turns + 1)):
            if all(row["terminal"] for row in rows):
                break
            fresh = [i for i, row in enumerate(rows) if not row["terminal"] and row["fresh"]]
            if hierarchy is not None:
                review_goals(call, actor, hierarchy, rows, fresh, targets, counts, reviews,
                             None if args.fixed_goals else args.switch_margin)
            active = [i for i in fresh if "commitment_spec" in rows[i]]
            fallback = [i for i in fresh if "commitment_spec" not in rows[i]]
            plans = dict(zip(fallback, choose_plans("learned", ranker, actor.model, [rows[i] for i in fallback]),
                             strict=True)) if fallback else {}
            counts["ordinary_turns"] += len(fallback)
            if active:
                slates = [conditional_slate(rows[i]) for i in active]
                z, portfolios, prior, valid = portfolio_features(actor.model, ranker, slates)
                code, _ = goal_tensor([[rows[i]["commitment_spec"]] for i in active])
                left = torch.tensor([1 - rows[i]["commitment_exchange"] / HORIZON for i in active])
                forecasts = torch.stack([targets[i] for i in active])
                scores = hierarchy.lower_scores(z, portfolios, prior, code.squeeze(1), forecasts, left)
                picks = scores.masked_fill(~valid, -torch.inf).argmax(1)
                baseline = prior.masked_fill(~valid, -torch.inf).argmax(1)
                counts["target_conditioned_turns"] += len(active)
                counts["target_changed_portfolio"] += int((picks != baseline).sum())
                plans.update((i, slate["portfolios"][int(pick)])
                             for i, slate, pick in zip(active, slates, picks, strict=True))
            rows = call("step", commands=actor.commands(rows, plans, actor_counts))
    expected = {(seed, seat) for seed in seeds for seat in (1, 2)}
    if not all(row["terminal"] for row in rows) or {(r["seed"], r["seat"]) for r in rows} != expected:
        raise ValueError("the arena did not finish both seats on every map")
    return {"rows": rows, "seconds": time.monotonic() - started, "counts": counts, "reviews": reviews}


def outcome(row):
    return (row["results"][row["seat"] - 1] + 1) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hierarchy", type=Path, required=True)
    parser.add_argument("--reference-hierarchy", type=Path, help="compare another hierarchy on the same seats")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-file", type=Path)
    parser.add_argument("--engine", type=Path, default=PROJECT / "target/profiling/world_pilot")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--opponent", choices=("strategist-bound", "greedy"), default="strategist-bound")
    parser.add_argument("--switch-margin", type=float, default=0.05)
    parser.add_argument("--fixed-goals", action="store_true", help="use the original locked five-turn commitments")
    args = parser.parse_args()
    if not math.isfinite(args.switch_margin) or not 0 <= args.switch_margin <= 1:
        parser.error("switch margin must be between zero and one")
    args = argparse.Namespace(**(vars(args) | dict(command="arena", checkpoint=None, parent=None,
                              focused=None, parent_only=False, ranker=None, versus=None)))
    apply_promotion(args, parser)
    torch.set_num_threads(4)
    seeds = [row["seed"] for row in read_json(args.seed_file)["seeds"][:args.games]]
    if len(seeds) != args.games or len(set(seeds)) != len(seeds):
        parser.error("the arena needs the requested number of distinct maps")
    actor = FrozenActor(args)
    actor.check_seeds(seeds)
    ranker = load_arena_ranker("learned", args.ranker, actor.model, seeds)
    def checked_hierarchy(path):
        payload = torch.load(path, weights_only=True, map_location="cpu")
        if set(seeds) & (set(payload["train_seeds"]) | set(payload["validation_seeds"])) or actor.identity != payload["actor"]:
            raise ValueError("the arena needs disjoint seeds and the frozen actor used to train the hierarchy")
        return load_hierarchy(payload, actor.model.core.latent)

    reference = checked_hierarchy(args.reference_hierarchy) if args.reference_hierarchy else None
    network = checked_hierarchy(args.hierarchy)
    reports = {}
    for arm, fitted in (("current", reference), ("hierarchy", network)):
        report = play(args, actor, ranker, fitted, seeds)
        scores = [outcome(row) for row in report["rows"]]
        report.update(wins=scores.count(1), draws=scores.count(0.5), losses=scores.count(0), score=mean(scores))
        reports[arm] = report
        print(arm, {k: v for k, v in report.items() if k not in ("rows", "reviews")}, flush=True)
    current = {(row["seed"], row["seat"]): outcome(row) for row in reports["current"]["rows"]}
    differences = [(row["seed"], outcome(row) - current[row["seed"], row["seat"]])
                   for row in reports["hierarchy"]["rows"]]
    log_json(args.output, {"arms": reports, "opponent": args.opponent, "maps": seeds,
                           "reference_hierarchy": str(args.reference_hierarchy) if args.reference_hierarchy else None,
                           "switch_margin": None if args.fixed_goals else args.switch_margin,
                           "score_delta": mean(d for _, d in differences),
                           "paired_95_interval": paired_interval(differences)})


if __name__ == "__main__":
    main()
