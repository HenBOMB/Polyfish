"""Fit board-specific effects from cross-map contrasts on the same live goal pair."""

import argparse
import copy
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from distill_portfolio_value_gaps import gather
from evaluate_portfolio_commitments import FACT_SCALES, load_panel
from export_portfolio_latents import goal_name
from inspect_portfolio_latents import center, frozen_critic, panels, value_directions
from portfolio_hierarchy import Hierarchy, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_portfolio_order_forecast import ORDER_INPUT, ORDER_STRIDE, order_vector
from train_spatial_portfolio_endpoint import load_dataset
from world_pilot_common import mlp
from world_pilot_graph import BOARD
from world_pilot_portfolio_model import MAX_ORDERS
from world_pilot_portfolio_train import load_portfolio

TARGETS = ("value_direction", "income", "army", "visible_enemy_units")
ARMS = ("residual", "boards_shuffled")


@dataclass(frozen=True)
class Slate:
    seeds: np.ndarray
    goals: np.ndarray
    context: torch.Tensor
    orders: torch.Tensor
    locations: torch.Tensor
    forecast: torch.Tensor
    exact: torch.Tensor
    values: torch.Tensor
    targets: torch.Tensor
    live: torch.Tensor


@dataclass(frozen=True)
class Pairs:
    slate: Slate
    roots: torch.Tensor
    slots: torch.Tensor
    keys: tuple[tuple[str, str], ...]
    target: torch.Tensor
    outcome: torch.Tensor
    live: torch.Tensor

    @property
    def seeds(self):
        return self.slate.seeds[self.roots.numpy()]


class Residual(nn.Module):
    def __init__(self, feature_width, compact, output_width=len(TARGETS)):
        super().__init__()
        order_width, hidden = (8, 16) if compact else (24, 64)
        self.orders = nn.Linear(ORDER_INPUT, order_width, bias=False)
        self.head = mlp(feature_width + MAX_ORDERS * 2 * 32 + order_width, hidden, output_width)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, context, orders, locations):
        return self.head(torch.cat((context, self.orders(orders), locations), dim=-1))


@torch.no_grad()
def load_slate(split, paths, source, ranker, hierarchy, actor, coarse, direction):
    data = load_dataset(split, paths, source, ranker, hierarchy, actor, coarse)
    panel = data.comparisons
    rows = load_panel(paths[0] / f"{split}.jsonl.gz")
    if [row["seed"] for row in rows] != panel.seeds:
        raise ValueError("the first-turn order archive did not match the endpoint panel")
    shortlist = [[row["branches"][i] for i in indices]
                 for row, indices in zip(rows, panel.indices.tolist(), strict=True)]
    goals = np.asarray([[goal_name(branch["spec"]) for branch in choices] for choices in shortlist])
    orders = torch.stack([torch.stack([order_vector(branch["rounds"][0]["orders"]) for branch in choices])
                          for choices in shortlist])
    tile = orders[..., :MAX_ORDERS * ORDER_STRIDE].reshape(len(rows), 3, MAX_ORDERS, ORDER_STRIDE)
    tile = tile[..., :2 * BOARD].reshape(len(rows), 3 * MAX_ORDERS * 2, BOARD)
    locations = (tile @ data.start_map.flatten(2).transpose(1, 2)).reshape(len(rows), 3, -1)
    picked = panel.indices[:, None, :].expand(-1, 2, -1)
    exact = panel.exact.gather(2, picked[..., None].expand(-1, -1, -1, panel.exact.size(-1))).mean(1)
    slots = torch.zeros_like(data.present, dtype=torch.long)
    slots[data.present] = torch.arange(len(data.features.facts))
    fact = data.features.facts[slots.gather(2, picked)].mean(1)
    columns = [list(FACT_SCALES).index(name) for name in TARGETS[1:]]
    scales = fact.new_tensor([FACT_SCALES[name] for name in TARGETS[1:]])
    targets = torch.cat((exact @ direction, fact[..., columns] * scales), dim=-1)
    return Slate(np.asarray(panel.seeds), goals, gather(data.context, panel.indices), orders, locations,
                 panel.predicted, exact, panel.targets.mean(1), targets, panel.live_shortlist.all(1))


def build_pairs(slate, direction):
    slots = torch.triu_indices(3, 3, offset=1).T
    roots = torch.arange(len(slate.seeds)).repeat_interleave(len(slots))
    slots = slots.repeat(len(slate.seeds), 1)
    labels = slate.goals[roots.numpy()[:, None], slots.numpy()]
    reverse = torch.from_numpy(labels[:, 0] > labels[:, 1])
    slots[reverse] = slots[reverse].flip(1)
    labels = slate.goals[roots.numpy()[:, None], slots.numpy()]
    truth = slate.targets[roots[:, None], slots].clone()
    truth[..., :1] -= slate.forecast[roots[:, None], slots] @ direction
    target = truth[:, 0] - truth[:, 1]
    outcome = slate.values[roots, slots[:, 0]] - slate.values[roots, slots[:, 1]]
    live = slate.live[roots[:, None], slots].all(1)
    return Pairs(slate, roots, slots, tuple(map(tuple, labels.tolist())), target, outcome, live)


def groups(data, live_only):
    buckets = defaultdict(list)
    for i, key in enumerate(data.keys):
        if not live_only or data.live[i]:
            buckets[key].append(i)
    return {key: np.asarray(rows) for key, rows in buckets.items()}


def cross_map_neighbors(data, buckets):
    options = {}
    seeds = data.seeds
    for rows in buckets.values():
        for i in rows:
            others = rows[seeds[rows] != seeds[i]]
            if len(others):
                options[int(i)] = others
    return options


def shuffled_rows(data):
    rng = np.random.default_rng(216)
    neighbors = cross_map_neighbors(data, groups(data, live_only=False))
    selected = np.arange(len(data.keys))
    changed = np.zeros(len(selected), dtype=bool)
    for i, allowed in neighbors.items():
        selected[i] = rng.choice(allowed)
        changed[i] = True
    return torch.from_numpy(selected), torch.from_numpy(changed)


def paired_values(model, examples, rows):
    root = examples.roots[rows, None]
    slots = examples.slots[rows]
    slate = examples.slate
    value = model(slate.context[root, slots], slate.orders[root, slots], slate.locations[root, slots])
    return value[:, 0] - value[:, 1]


def training_priors(data, buckets):
    return {key: (data.target[rows].mean(0), float(data.outcome[rows].mean())) for key, rows in buckets.items()}


def align_to_prior(data, priors, shape):
    return torch.stack([priors[key][0] if key in priors else torch.zeros(shape) for key in data.keys])


@torch.no_grad()
def calibrated_residual(model, training, data, buckets, priors, shuffle):
    train_value = torch.cat([paired_values(model, training, ids) for ids in torch.arange(len(training.keys)).split(128)])
    means = {key: train_value[rows].mean(0) for key, rows in buckets.items()}
    if shuffle:
        ids, changed = shuffled_rows(data)
    else:
        ids, changed = torch.arange(len(data.keys)), torch.ones(len(data.keys), dtype=torch.bool)
    values = torch.cat([paired_values(model, data, part) for part in ids.split(128)])
    # Cross-map contrasts leave a free intercept per pair. Anchor it to the training mean.
    # An unseen pair keeps the original forecast, with zero directional correction.
    average = align_to_prior(data, {key: (value, 0) for key, value in means.items()}, values.size(-1))
    known = torch.tensor([key in priors for key in data.keys])
    return (values - average) * (known & changed).unsqueeze(1)


def consistent_slots(data, gaps):
    shape = (len(data.slate.seeds), 3)
    pairs = data.slots.reshape(*shape, 2)
    gaps = gaps.reshape(shape)
    score = gaps.new_zeros(shape)
    score.scatter_add_(dim=1, index=pairs[..., 0], src=gaps)
    score.scatter_add_(dim=1, index=pairs[..., 1], src=-gaps)
    return score / shape[1]


def values(critic, data, direction, correction):
    adjusted = data.slate.forecast + consistent_slots(data, correction[:, 0]).unsqueeze(-1) @ direction.T
    return critic(adjusted.clamp(-1, 1)).squeeze(-1)


def score_metrics(data, scores):
    slate = data.slate
    delta = scores[data.roots, data.slots[:, 0]] - scores[data.roots, data.slots[:, 1]]
    decisive = data.live & data.outcome.ne(0)
    pair = delta * data.outcome
    correct = (pair > 0).float() + 0.5 * (pair == 0).float()
    live = slate.live.all(1)
    regret = slate.values.amax(1) - slate.values.gather(1, scores.argmax(dim=1, keepdim=True)).squeeze(1)
    return {"regret": float(regret.mean()), "live_regret": float(regret[live].mean()),
            "live_slates": int(live.sum()), "decisive_live_slates": int((live & (slate.values.amax(1) != slate.values.amin(1))).sum()),
            "live_pairs": int(decisive.sum()), "live_pairs_correct": float(correct[decisive].sum()),
            "pair_accuracy": float(correct[decisive].mean())}, regret, correct


def intervals(data, candidate, reference):
    _, regrets_a, correct_a = score_metrics(data, candidate)
    _, regrets_b, correct_b = score_metrics(data, reference)
    roots = data.slate.seeds
    _, inv = np.unique(roots, return_inverse=True)
    decisive = data.live & data.outcome.ne(0)
    live = data.slate.live.all(1)
    pair_changes = ((correct_a - correct_b) * decisive).reshape(-1, 3).sum(1)
    pair_counts = decisive.reshape(-1, 3).sum(1)
    rng = np.random.default_rng(328)
    indices = rng.integers(inv.max() + 1, size=(5000, inv.max() + 1))
    result = {}
    for key, numerator, denominator in (
        ("all_regret", regrets_a - regrets_b, torch.ones_like(regrets_a)),
        ("live_regret", (regrets_a - regrets_b) * live, live),
        ("live_pair_accuracy", pair_changes, pair_counts),
    ):
        a = np.bincount(inv, weights=numerator.numpy())
        b = np.bincount(inv, weights=denominator.numpy())
        counts = b[indices].sum(1)
        draws = a[indices].sum(1)
        result[key] = {"delta": float(a.sum() / b.sum()),
                       "paired_95_interval": np.quantile(draws[counts > 0] / counts[counts > 0], [0.025, 0.975]).tolist()}
    return result


def residual_metrics(residual, baseline, data, known):
    mask = data.live & known
    target = (data.target - baseline)[mask]
    predicted = residual[mask]
    error = (predicted - target).square().mean(0)
    energy = target.square().mean(0)
    return {name: {"r2_vs_pair_mean": float(1 - error[i] / energy[i]), "rmse": float(error[i].sqrt())}
            for i, name in enumerate(TARGETS)}


def train(arm, training, valid, buckets, priors, critic, direction, steps, compact):
    torch.manual_seed(330)
    model = Residual(training.slate.context.size(-1), compact)
    lr, decay = (0.0003, 0.1) if compact else (0.001, 0.01)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    neighbors = cross_map_neighbors(training, buckets)
    eligible = np.asarray(list(neighbors))
    if not len(eligible):
        raise ValueError("the fit needs the same goal pair on different maps")
    rng = np.random.default_rng(391)
    shuffle_rng = np.random.default_rng(520)
    shift = align_to_prior(training, priors, len(TARGETS))
    scale = (training.target - shift)[training.live].square().mean(0).sqrt().clamp_min(1e-4)
    weight = torch.tensor([1, 0.25, 0.25, 0.25])
    validation_prior = align_to_prior(valid, priors, len(TARGETS))
    known = torch.tensor([key in priors for key in valid.keys])
    best, history = None, []
    for step in range(steps + 1):
        if step % 20 == 0 or step == steps:
            with torch.no_grad():
                residual = calibrated_residual(model, training, valid, buckets, priors, arm == "boards_shuffled")
                projected = values(critic, valid, direction, validation_prior + residual)
                state = residual_metrics(residual, validation_prior, valid, known)
                choice, _, _ = score_metrics(valid, projected)
            entry = {"update": step, "validation": choice, "validation_residual": state}
            if step:
                entry["train_loss"] = float(loss.detach())
            history.append(entry)
            candidate = (choice["live_regret"], -choice["pair_accuracy"], -state["value_direction"]["r2_vs_pair_mean"])
            if best is None or candidate < best[0]:
                best = (candidate, step, copy.deepcopy(model.state_dict()))
        if step == steps:
            break
        left = rng.choice(eligible, size=64)
        right = np.asarray([rng.choice(neighbors[i]) for i in left])
        target = (training.target[left] - training.target[right]) / scale
        if arm == "boards_shuffled":
            left = np.asarray([shuffle_rng.choice(neighbors[i]) for i in left])
            right = np.asarray([shuffle_rng.choice(neighbors[i]) for i in right])
        residual = paired_values(model, training, left) - paired_values(model, training, right)
        loss = ((residual / scale - target).square() * weight).mean()
        if not loss.isfinite():
            raise ValueError("the cross-map contrast loss became nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.load_state_dict(best[2])
    return model.eval().requires_grad_(False), best[1], history


@torch.no_grad()
def evaluate(training, data, heads, buckets, priors, critic, direction):
    # The slate is fully scored before the future-live mask is applied to evaluation.
    anchor = align_to_prior(data, priors, len(TARGETS))
    win_prior = torch.tensor([priors[key][1] if key in priors else 0 for key in data.keys])
    known = torch.tensor([key in priors for key in data.keys])
    results = {
        "original": critic(data.slate.forecast).squeeze(-1),
        "goal_identity": consistent_slots(data, win_prior),
        "goal_axis_prior": values(critic, data, direction, anchor),
        "exact": critic(data.slate.exact).squeeze(-1),
        "exact_axis": values(critic, data, direction, data.target),
    }
    results["expansion"] = torch.from_numpy((data.slate.goals == "expand").astype(np.float32))
    scalars = {}
    for name in ("residual", "boards_shuffled", "residual_with_boards_swapped"):
        head = heads[name] if name in heads else heads["residual"]
        effect = calibrated_residual(head, training, data, buckets, priors, shuffle=name != "residual")
        scalars[name] = residual_metrics(effect, anchor, data, known)
        results[name] = values(critic, data, direction, anchor + effect)
    decisive = data.live & data.outcome.ne(0)
    sign = win_prior[decisive] * data.outcome[decisive]
    report = {"roots": len(data.slate.seeds), "maps": len(set(data.slate.seeds.tolist())),
              "unknown_pairs": int((~known).sum()), "unshufflable_pairs": int((~shuffled_rows(data)[1]).sum()),
              "goal_identity_pair_correct": float((sign > 0).sum() + 0.5 * (sign == 0).sum()),
              "live_pairs": int(decisive.sum()), "forecasts": {}}
    for name, result in results.items():
        stats, _, _ = score_metrics(data, result)
        report["forecasts"][name] = {**stats, "residual_targets": scalars.get(name),
                                     "comparisons": {old: intervals(data, result, results[old])
                                                     for old in ("original", "goal_identity", "goal_axis_prior", "boards_shuffled")}}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spatial-fit", "vectors", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}", type=Path, nargs=2)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--compact", action="store_true", help="use stronger regularization in a smaller residual head")
    parser.add_argument("--fitted", type=Path)
    args = parser.parse_args()
    if not args.train or (args.fitted and (not args.test or args.validation)) or (
        not args.fitted and (not args.validation or args.test)
    ):
        parser.error("fit on train and validation, or evaluate locked weights on train and test")
    if args.steps < 1:
        parser.error("the training budget must be positive")
    started = time.monotonic()
    torch.set_num_threads(4)
    manifest = read_json(args.spatial_fit / "report.json")
    source_path = Path(manifest["identities"]["checkpoint"]["path"])
    if checkpoint_identity(source_path) != manifest["identities"]["checkpoint"]:
        raise ValueError("the original planner changed")
    source = torch.load(source_path, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("the frozen actor or coarse encoder changed")
    actor, metadata = load_portfolio(actor_path, "cpu")
    coarse = load_state_encoder(coarse_path)
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(source["state"])
    with np.load(args.vectors, allow_pickle=False) as archive:
        archived = panels(archive)
        direction, energy = value_directions(frozen_critic(archive), archived["train"])
    ranker = manifest["ranker"]
    training = build_pairs(load_slate("train", args.train, source, ranker, hierarchy, actor, coarse, direction), direction)
    compares_to = archived["train"]
    if not np.array_equal(training.slate.seeds, compares_to.seeds.numpy()) or not np.array_equal(training.slate.goals, compares_to.goals):
        raise ValueError("the training archive must match the direction-fit vectors")
    torch.testing.assert_close(training.slate.exact, compares_to.exact.mean(1))
    torch.testing.assert_close(training.slate.forecast, compares_to.predicted)
    buckets = groups(training, live_only=True)
    priors = training_priors(training, buckets)
    train_seeds = set(training.slate.seeds.tolist()) | set(source["train_seeds"])
    args.output.mkdir(parents=True, exist_ok=False)
    heads = {}
    if args.fitted:
        locked = read_json(args.fitted / "report.json")
        test = build_pairs(load_slate("test", args.test, source, ranker, hierarchy, actor, coarse, direction), direction)
        prior_maps = set(locked["train_seeds"] + locked["validation_seeds"])
        prior_maps.update(metadata["train_seeds"])
        prior_maps.update(metadata.get("validation_seeds", ()))
        prior_maps.update(archived["test"].seeds.tolist())
        if prior_maps & set(test.slate.seeds.tolist()):
            raise ValueError("test maps must be fresh")
        if locked["vectors"] != checkpoint_identity(args.vectors) or set(locked["train_seeds"]) != train_seeds:
            raise ValueError("the fitted direction or training panel changed")
        for arm in ARMS:
            path = args.fitted / f"{arm}.pt"
            if checkpoint_identity(path) != locked["training"][arm]["checkpoint"]:
                raise ValueError(f"{arm} changed after validation selection")
            model = Residual(training.slate.context.size(-1), locked.get("compact", False))
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            heads[arm] = model.eval().requires_grad_(False)
        report = {"test": evaluate(training, test, heads, buckets, priors, hierarchy.value, direction),
                  "fitted": str(args.fitted)}
    else:
        valid = build_pairs(load_slate("validation", args.validation, source, ranker, hierarchy, actor, coarse, direction), direction)
        val_seeds = set(valid.slate.seeds.tolist()) | set(source["validation_seeds"])
        if train_seeds & val_seeds:
            raise ValueError("train and validation maps overlap")
        runs = {}
        for arm in ARMS:
            head, step, history = train(arm, training, valid, buckets, priors, hierarchy.value, direction,
                                        args.steps, args.compact)
            path = args.output / f"{arm}.pt"
            torch.save(head.state_dict(), path)
            heads[arm] = head
            runs[arm] = {"update": step, "history": history, "checkpoint": checkpoint_identity(path)}
        report = {
            "validation": evaluate(training, valid, heads, buckets, priors, hierarchy.value, direction),
            "training": runs, "steps": args.steps, "train_seeds": sorted(train_seeds), "validation_seeds": sorted(val_seeds),
            "train_live_pairs": int(training.live.sum()), "train_named_pairs": len(buckets), "gradient_energy": energy,
            "compact": args.compact,
        }
    report["vectors"] = checkpoint_identity(args.vectors)
    report["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", report)
    section = report["test" if args.fitted else "validation"]
    print({name: (round(run["live_regret"], 5), round(run["pair_accuracy"], 5))
           for name, run in section["forecasts"].items()}, flush=True)


if __name__ == "__main__":
    main()
