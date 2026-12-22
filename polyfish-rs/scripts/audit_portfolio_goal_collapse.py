"""Replay a frozen-head forecast fit and measure board-dependent effects between goals."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from distill_portfolio_value_gaps import gather
from inspect_portfolio_latents import center, frozen_critic, panels, value_directions
from portfolio_hierarchy import Hierarchy, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_live_portfolio_critic import compare, report_scores
from train_spatial_portfolio_endpoint import forecast_loss, initial_forecast, load_dataset, load_fit, replace_exact
from world_pilot_portfolio_train import load_portfolio


def normalized_geometry(prediction, actual):
    p, y = prediction.flatten().double(), actual.flatten().double()
    return {"forecast_rms": float(p.square().mean().sqrt()), "exact_rms": float(y.square().mean().sqrt()),
            "cosine": float(F.cosine_similarity(p, y, dim=0)),
            "r2_vs_zero": float(1 - (p - y).square().sum() / y.square().sum())}


def expand_normal(z, goals):
    both = (goals == "expand").any(1) & (goals == "normal").any(1)
    i = torch.from_numpy(np.argmax(goals[both] == "expand", axis=1))
    j = torch.from_numpy(np.argmax(goals[both] == "normal", axis=1))
    rows = torch.arange(len(i))
    return z[both][rows, i] - z[both][rows, j], both


def profile(train, held, predicted_train, predicted_held, direction):
    exact_train, exact_held = train.exact.mean(1), held.exact.mean(1)
    mean_forecast = predicted_train.mean(dim=(0, 1))
    mean_exact = exact_train.mean(dim=(0, 1))
    left, selection = expand_normal(predicted_held, held.goals)
    right, _ = expand_normal(exact_held, held.goals)
    prior_left, _ = expand_normal(predicted_train, train.goals)
    prior_right, _ = expand_normal(exact_train, train.goals)
    left = left - prior_left.mean(0)
    right = right - prior_right.mean(0)
    result = {
        "root_means_after_training_mean": normalized_geometry(predicted_held.mean(1) - mean_forecast,
                                                              exact_held.mean(1) - mean_exact),
        "within_root_goal_effect": normalized_geometry(center(predicted_held), center(exact_held)),
        "within_root_value_direction": normalized_geometry(center(predicted_held) @ direction,
                                                         center(exact_held) @ direction),
        "expand_normal_after_training_goal_offset": normalized_geometry(left, right),
        "expand_normal_value_direction_after_training_goal_offset": normalized_geometry(left @ direction, right @ direction),
    }
    jointly_live = held.live.all(1)[selection]
    chosen_goals = held.goals[selection]
    relevant = torch.from_numpy((chosen_goals == "normal") | (chosen_goals == "expand"))
    live = (jointly_live | ~relevant).all(1)
    result["expand_normal_live_pairs"] = int(live.sum())
    result["expand_normal_value_direction_after_training_goal_offset_live"] = normalized_geometry(
        left[live] @ direction, right[live] @ direction
    )
    return result


@torch.no_grad()
def checkpoint_metrics(model, critic, train, valid, test, splits, direction):
    train_z = gather(model(train.context, train.start_map), train.comparisons.indices)
    result, values = {}, {}
    for name, dataset in (("validation", valid), ("test", test)):
        panel = dataset.comparisons
        full = model(dataset.context, dataset.start_map)
        shortlist = gather(full, panel.indices)
        matched = splits[name]
        scores = critic(shortlist).squeeze(-1).sigmoid()[:, None].expand_as(panel.targets)
        values[name] = scores
        result[name] = {
            **report_scores(scores, panel), **profile(splits["train"], matched, train_z, shortlist, direction),
            "endpoint_mean_mse": float(F.mse_loss(shortlist, matched.exact.mean(1))),
            "loss": float(forecast_loss(full, critic, panel.exact, panel.valid, panel.outcomes.mean(1))),
        }
    return result, values


def live_goal_prior(training, test):
    observed = defaultdict(list)

    def pairs(panel):
        mean = panel.outcomes.mean(1)
        live = panel.live.all(1)
        for i, tags in enumerate(panel.goals.tolist()):
            ordered = sorted((tag, slot) for slot, tag in enumerate(tags) if live[i, slot])
            for j, (first, left) in enumerate(ordered):
                for second, right in ordered[j + 1:]:
                    yield (first, second), float(mean[i, left] - mean[i, right])

    for key, result in pairs(training):
        observed[key].append(result)
    wins, count, unseen = 0., 0, 0
    for key, result in pairs(test):
        if result == 0:
            continue
        prior = observed.get(key, [])
        side = sum(prior) * result
        wins += 1 if side > 0 else (0.5 if side == 0 else 0)
        count += 1
        unseen += int(not prior)
    return {"correct": wins, "decisive_pairs": count, "unseen_goal_pairs": unseen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "vectors", "original-vectors", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    locked = read_json(args.fit / "report.json")
    base = Path(locked["identities"]["checkpoint"]["path"])
    snapshot = args.fit / "spatial_with_map.pt"
    if (checkpoint_identity(base) != locked["identities"]["checkpoint"]
            or checkpoint_identity(snapshot) != locked["training"]["spatial_with_map"]["checkpoint"]):
        raise ValueError("the saved fit changed")
    state = torch.load(base, weights_only=True, map_location="cpu")
    actor_path = Path(state["actor"]["base"]["path"])
    coarse_path = Path(state["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (state["actor"]["base"], state["state_encoder"]):
        raise ValueError("the frozen actor or coarse encoder changed")
    actor, _ = load_portfolio(actor_path, "cpu")
    coarse = load_state_encoder(coarse_path)
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(state["state"])
    width = hierarchy.forecast[0].in_features
    encoder, critic, selected = load_fit(snapshot, actor.core.latent, coarse[0][0].in_features, width)
    ranker = locked["ranker"]
    datasets = []
    with np.load(args.vectors, allow_pickle=False) as archive:
        split_vectors = panels(archive)
        direction, _ = value_directions(frozen_critic(archive), split_vectors["train"])
    with np.load(args.original_vectors, allow_pickle=False) as archive:
        originals = panels(archive)
        old_direction, _ = value_directions(frozen_critic(archive), originals["train"])
    for split in ("train", "validation", "test"):
        data = load_dataset(split, getattr(args, split), state, ranker, hierarchy, actor, coarse)
        panel = replace_exact(encoder, data)
        if panel.seeds != split_vectors[split].seeds.tolist():
            raise ValueError("the folds do not match the extracted vectors")
        torch.testing.assert_close(gather(panel.exact.mean(1), panel.indices), split_vectors[split].exact.mean(1),
                                   atol=2e-6, rtol=2e-5)
        datasets.append(replace(data, comparisons=panel))
    train, valid, test = datasets
    predicted_train = originals["train"].predicted
    old = profile(originals["train"], originals["test"], predicted_train, originals["test"].predicted, old_direction)
    model = initial_forecast(width, True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(522)
    panel = train.comparisons
    target = panel.outcomes.mean(1)
    best_step = locked["training"]["spatial_with_map"]["forecast_update"]
    steps = locked["training"]["spatial_with_map"]["forecast"][-1]["update"]
    history = []
    early = None
    for i in range(1, steps + 1):
        idx = torch.randint(len(train.context), (64,), generator=rng)
        forecast = model(train.context[idx], train.start_map[idx])
        loss = forecast_loss(forecast, critic, panel.exact[idx], panel.valid[idx], target[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i == best_step:
            for name, value in selected.state_dict().items():
                torch.testing.assert_close(model.state_dict()[name], value, atol=1e-6, rtol=1e-5)
        if i % 20 == 0 or i == steps:
            measured, values = checkpoint_metrics(model, critic, train, valid, test, split_vectors, direction)
            if early is None:
                early = values
            if i in (best_step, steps):
                measured["test"]["relative_to_first_checkpoint"] = compare(
                    values["test"], early["test"], test.comparisons
                )
            history.append({"update": i, "train_loss": float(loss.detach()), **measured})
    log_json(args.output, {"source": checkpoint_identity(snapshot), "selected_update": best_step,
                           "original": old, "live_goal_prior": live_goal_prior(originals["train"], originals["test"]),
                           "history": history})
    print({"reproduced_update": best_step, "updates": steps, "measured": len(history)}, flush=True)


if __name__ == "__main__":
    main()
