"""Compare how well planned goal effects can be learned after one, two, and five exchanges."""

import argparse
import copy
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_portfolio_commitments import endpoint
from export_portfolio_latents import TACTICAL_FACTS, goal_name, tactical_facts
from inspect_portfolio_latents import frozen_critic, panels, value_directions
from portfolio_hierarchy import Hierarchy, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_live_portfolio_critic import read_rows
from train_portfolio_live_residual import (
    Residual, align_to_prior, build_pairs, calibrated_residual, cross_map_neighbors, groups,
    load_slate, paired_values, training_priors,
)
from world_pilot_graph import BOARD
from world_pilot_portfolio_train import load_portfolio, unpack_frames

HORIZONS = (1, 2, 5)
FACTS = ("income", "army", "visible_enemy_units")
LOCATION = ("friendly_units_center", "villages_with_friendly_unit_within_two", "friendly_cities_with_enemy_within_two")
TARGETS = FACTS + LOCATION


@torch.no_grad()
def horizon_targets(points):
    tile = torch.arange(BOARD)
    x, y = tile % 11, tile // 11
    radius = torch.maximum((x[:, None] - x).abs(), (y[:, None] - y).abs())
    neighbors = (radius <= 2).float()
    center = (x - 5).abs().le(2) & (y - 5).abs().le(2)
    location = [TACTICAL_FACTS.index(key) for key in LOCATION]
    batches = []
    for i in range(0, len(points), 64):
        batch = points[i:i + 64]
        observed = unpack_frames([point["packed"] for point in batch], "cpu")
        flags = torch.tensor([[len(point["facts"]["tech"])] for point in batch])
        facts = torch.tensor([[point["facts"][name] for name in FACTS] for point in batch], dtype=torch.float32)
        map_facts = tactical_facts(observed, flags, neighbors, center)
        batches.append(torch.cat((facts, map_facts[:, location]), dim=1))
    return torch.cat(batches)


def load_all_horizons(split, paths, source, ranker, hierarchy, actor, coarse, direction):
    slate = load_slate(split, paths, source, ranker, hierarchy, actor, coarse, direction)
    pair = build_pairs(slate, direction)
    one, two = read_rows(split, paths, source, ranker)
    if [row["seed"] for row in one] != slate.seeds.tolist():
        raise ValueError("the archived snapshots and training features did not align")
    branches = []
    for i, rows in enumerate(zip(one, two, strict=True)):
        for row in rows:
            by_goal = {goal_name(branch["spec"]): branch for branch in row["branches"]}
            if len(by_goal) != len(row["branches"]):
                raise ValueError("the snapshot audit needs unique goal names within a slate")
            branches.extend(by_goal[key] for key in slate.goals[i])
    results = {}
    for horizon in HORIZONS:
        endpoints = horizon_targets([endpoint(branch, horizon) for branch in branches]).reshape(
            len(one), 2, 3, len(TARGETS)
        )
        by_branch = endpoints.transpose(1, 2)[pair.roots[:, None], pair.slots]
        outcomes = by_branch[:, 0] - by_branch[:, 1]
        results[horizon] = (replace(pair, target=outcomes.mean(1)), outcomes)
    return results


def known_pairs(data, priors):
    return data.live & torch.tensor([key in priors for key in data.keys])


def errors(estimate, truth, scale):
    squared_error = ((estimate - truth) / scale).square()
    energy = (truth / scale).square()
    r2 = 1 - squared_error.mean() / energy.mean()
    per_fact = 1 - squared_error.mean(0) / energy.mean(0).clamp_min(1e-8)
    return {"r2": float(r2), "per_fact_r2": dict(zip(TARGETS, per_fact.tolist(), strict=True))}


def fit(train, validation, buckets, priors, updates):
    torch.manual_seed(330)
    model = Residual(train.slate.context.size(-1), compact=True, output_width=len(TARGETS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.1)
    neighbors = cross_map_neighbors(train, buckets)
    eligible = np.asarray(list(neighbors))
    rng = np.random.default_rng(391)
    centered = train.target - align_to_prior(train, priors, len(TARGETS))
    scale = centered[train.live].square().mean(0).sqrt().clamp_min(1e-4)
    mask = known_pairs(validation, priors)
    target = (validation.target - align_to_prior(validation, priors, len(TARGETS)))[mask]
    best, history = None, []
    for step in range(updates + 1):
        if step % 20 == 0 or step == updates:
            effect = calibrated_residual(model, train, validation, buckets, priors, shuffle=False)[mask]
            metrics = errors(effect, target, scale)
            history.append({"update": step, "validation": metrics, "train_loss": float(loss.detach()) if step else None})
            if best is None or metrics["r2"] > best[0]:
                best = (metrics["r2"], step, copy.deepcopy(model.state_dict()))
        if step == updates:
            break
        left = rng.choice(eligible, size=64)
        right = np.asarray([rng.choice(neighbors[i]) for i in left])
        actual = train.target[left] - train.target[right]
        predicted = paired_values(model, train, left) - paired_values(model, train, right)
        loss = ((predicted - actual) / scale).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.load_state_dict(best[2])
    return model.eval().requires_grad_(False), scale, best[1], history


def reply_agreement(test, train_replies, test_replies, buckets, mask):
    prior = {key: (train_replies[rows].mean(0), 0) for key, rows in buckets.items()}
    delta = (test_replies - align_to_prior(test, prior, (2, len(TARGETS))))[mask]
    a, b = delta.unbind(1)
    cosine = (a * b).sum(0) / (a.square().sum(0) * b.square().sum(0)).sqrt().clamp_min(1e-8)
    return dict(zip(TARGETS, cosine.tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spatial-fit", "vectors", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}", type=Path, nargs=2, required=True)
    parser.add_argument("--updates", type=int, default=400)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("updates must be positive")
    started = time.monotonic()
    torch.set_num_threads(4)
    metadata = read_json(args.spatial_fit / "report.json")
    source_path = Path(metadata["identities"]["checkpoint"]["path"])
    if checkpoint_identity(source_path) != metadata["identities"]["checkpoint"]:
        raise ValueError("the original hierarchy changed")
    source = torch.load(source_path, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("a frozen encoder changed")
    actor, _ = load_portfolio(actor_path, "cpu")
    coarse = load_state_encoder(coarse_path)
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(source["state"])
    with np.load(args.vectors, allow_pickle=False) as archive:
        direction, _ = value_directions(frozen_critic(archive), panels(archive)["train"])
    train, validation, test = (
        load_all_horizons(split, getattr(args, split), source, metadata["ranker"], hierarchy, actor, coarse, direction)
        for split in ("train", "validation", "test")
    )
    train_maps, val_maps, test_maps = (set(split[1][0].slate.seeds.tolist()) for split in (train, validation, test))
    if train_maps & val_maps or (train_maps | val_maps) & test_maps:
        raise ValueError("the horizon folds must be map disjoint")
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for horizon in HORIZONS:
        training, first_replies = train[horizon]
        valid, _ = validation[horizon]
        held, last_replies = test[horizon]
        buckets = groups(training, live_only=True)
        priors = training_priors(training, buckets)
        model, scale, best, history = fit(training, valid, buckets, priors, args.updates)
        path = args.output / f"exchange_{horizon}.pt"
        torch.save(model.state_dict(), path)
        mask = known_pairs(held, priors)
        target = (held.target - align_to_prior(held, priors, len(TARGETS)))[mask]
        quality = {}
        for mode, shuffle in (("matched", False), ("boards_swapped", True)):
            predicted = calibrated_residual(model, training, held, buckets, priors, shuffle)[mask]
            quality[mode] = errors(predicted, target, scale)
        results[horizon] = {"selected_update": best, "history": history, "test": quality,
                            "reply_agreement": reply_agreement(held, first_replies, last_replies, buckets, mask),
                            "train_pairs": int(training.live.sum()), "test_pairs": int(mask.sum()),
                            "checkpoint": checkpoint_identity(path)}
    log_json(args.output / "report.json", {"seconds": time.monotonic() - started, "updates": args.updates,
                                         "maps": [len(train_maps), len(val_maps), len(test_maps)], "horizons": results})
    print({horizon: (entry["selected_update"], entry["test"]) for horizon, entry in results.items()}, flush=True)


if __name__ == "__main__":
    main()
