"""Compare anti-collapse objectives on the frozen-coordinate five-turn forecast."""

import argparse
import copy
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from audit_portfolio_goal_collapse import normalized_geometry
from distill_portfolio_value_gaps import gather
from evaluate_portfolio_commitments import FACT_SCALES
from export_portfolio_latents import goal_name
from portfolio_hierarchy import Hierarchy, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_live_portfolio_critic import compare, read_rows, report_scores
from train_signed_strategic_effects import shuffle_pairs
from train_spatial_portfolio_endpoint import forecast_loss, load_dataset, load_fit, replace_exact
from train_strategic_portfolio_forecast import pairs
from world_pilot_portfolio_train import load_portfolio


ARMS = ("baseline", "global_vicreg", "conditional_vicreg", "conditional_sigreg", "conditional_matching")
REPEATABLE = "repeatable_matching"
FLOOR = 0.40
WEIGHT = 0.25
AXES = 24


@dataclass(frozen=True)
class Forks:
    seeds: list
    goals: np.ndarray
    context: torch.Tensor
    spatial: torch.Tensor
    exact: torch.Tensor
    outcomes: torch.Tensor
    live: torch.Tensor
    facts: torch.Tensor

    @property
    def targets(self):
        return self.outcomes

    @property
    def live_shortlist(self):
        return self.live


@torch.no_grad()
def load_forks(split, paths, source, ranker, hierarchy, actor, coarse, encoder):
    data = load_dataset(split, paths, source, ranker, hierarchy, actor, coarse)
    panel = replace_exact(encoder, data)
    first, _ = read_rows(split, paths, source, ranker)
    if panel.seeds != [row["seed"] for row in first]:
        raise ValueError("goal names and endpoint observations are misaligned")
    goals = [[goal_name(row["branches"][i]["spec"]) for i in indices]
             for row, indices in zip(first, panel.indices.tolist(), strict=True)]
    positions = torch.zeros_like(data.present, dtype=torch.long)
    positions[data.present] = torch.arange(len(data.features.facts))
    numeric = data.features.facts[positions, :len(FACT_SCALES)]
    return Forks(panel.seeds, np.asarray(goals), gather(data.context, panel.indices), data.start_map,
                 torch.stack([gather(reply, panel.indices) for reply in panel.exact.unbind(1)], dim=1),
                 panel.targets, panel.live_shortlist,
                 torch.stack([gather(reply, panel.indices) for reply in numeric.unbind(1)], dim=1))


def merge(old, extra):
    if set(old.seeds) & set(extra.seeds):
        raise ValueError("training map pools overlap")
    return Forks(old.seeds + extra.seeds, np.concatenate((old.goals, extra.goals)),
                 torch.cat((old.context, extra.context)), torch.cat((old.spatial, extra.spatial)),
                 torch.cat((old.exact, extra.exact)), torch.cat((old.outcomes, extra.outcomes)),
                 torch.cat((old.live, extra.live)), torch.cat((old.facts, extra.facts)))


def pair_means(values, comparison):
    groups = defaultdict(list)
    for key, gap, live in zip(comparison.names, values.flatten(0, 1), comparison.live.flatten(), strict=True):
        if live:
            groups[key].append(gap)
    return {key: torch.stack(group).mean(0) for key, group in groups.items()}


def residual(values, comparison, means):
    zero = values.new_zeros(values.size(-1))
    return values - torch.stack([means.get(key, zero) for key in comparison.names]).reshape_as(values)


def projection(exact):
    centered = exact - exact.mean(0)
    cov = centered.T @ centered / (len(centered) - 1)
    variance, axes = torch.linalg.eigh(cov)
    scales = variance[-AXES:].clamp_min(0.02 * variance.max()).sqrt()
    return axes[:, -AXES:] / scales


def repeatable_projection(first, second):
    # Whiten variance supported by both reply datasets, then find shared directions.
    a, b = first - first.mean(0), second - second.mean(0)
    normalizer = 2 * (len(a) - 1)
    total = (a.T @ a + b.T @ b) / normalizer
    shared = (a.T @ b + b.T @ a) / normalizer
    variance, basis = torch.linalg.eigh(total)
    supported = variance >= 0.02 * variance.max()
    white = basis[:, supported] / variance[supported].sqrt()
    reliability, axes = torch.linalg.eigh(white.T @ shared @ white)
    selected = (reliability >= 0.15).nonzero().flatten()[-AXES:]
    if not len(selected):
        raise ValueError("the measured replies share no supported goal-effect directions")
    scale = ((1 + reliability[selected]) / 2).sqrt()
    return (white @ axes[:, selected]) / scale, reliability[selected]


def vicreg(values):
    centered = values - values.mean(0)
    covariance = centered.T @ centered / (len(centered) - 1)
    diagonal = covariance.diagonal()
    std = (diagonal + 1e-4).sqrt()
    off_diagonal = covariance - diagonal.diag()
    return F.relu(FLOOR - std).square().mean() + 0.05 * off_diagonal.square().sum() / values.size(1)


class Targets:
    def __init__(self, train):
        self.pair = pairs(train)
        self.exact = train.exact.mean(1)
        gaps = self.pair.difference(self.exact)
        self.priors = pair_means(gaps, self.pair)
        eligible = self.pair.live
        partners, mask = shuffle_pairs(self.pair.names, train.seeds, eligible)
        self.matches = torch.stack((torch.where(mask.flatten())[0], partners[mask.flatten()]), dim=1)
        self.gaps = gaps.flatten(0, 1)
        differences = self.gaps[self.matches[:, 0]] - self.gaps[self.matches[:, 1]]
        self.global_projection = projection(self.exact.flatten(0, 1))
        self.effect_projection = projection(differences)
        individual = [self.pair.difference(reply).flatten(0, 1) for reply in train.exact.unbind(1)]
        self.repeat_projection, self.train_reliability = repeatable_projection(
            *(arm[self.matches[:, 0]] - arm[self.matches[:, 1]] for arm in individual))
        rng = torch.Generator().manual_seed(727)
        self.directions = F.normalize(torch.randn(AXES, 32, generator=rng), dim=0)
        self.frequencies = torch.linspace(0, 3, 9)

    def sigreg(self, values):
        # Match the real and imaginary characteristic functions in unit directions.
        sketches = (values @ self.directions) / FLOOR
        angles = sketches.unsqueeze(-1) * self.frequencies
        normal = (-0.5 * self.frequencies.square()).exp()
        return (((angles.cos().mean(0) - normal).square() + angles.sin().mean(0).square()) * normal).mean()

    def paired_effects(self, model, data, match, project, encode=None):
        count = len(match)
        flat = match.T.flatten()
        rows, pairs_in_row = flat // self.pair.slots.size(1), flat % self.pair.slots.size(1)
        slots = self.pair.slots[rows, pairs_in_row]
        output = model(data.context[rows], data.spatial[rows])
        first, second = output[torch.arange(len(rows))[:, None], slots].unbind(1)
        difference = first - second
        predicted = difference[:count] - difference[count:]
        if encode is None:
            exact = self.gaps[match[:, 0]] - self.gaps[match[:, 1]]
        else:
            actual = encode(data.exact[rows]).mean(1)
            first, second = actual[torch.arange(len(rows))[:, None], slots].unbind(1)
            difference = first - second
            exact = difference[:count] - difference[count:]
        return predicted @ project, exact @ project


def covariance_rank(values):
    centered = values - values.mean(0)
    singular = torch.linalg.svdvals(centered).square()
    weights = singular / singular.sum().clamp_min(1e-12)
    return float((-(weights * weights.clamp_min(1e-12).log()).sum()).exp())


@torch.no_grad()
def assess(model, train, held, targets, critic, encoder):
    predicted = model(held.context, held.spatial)
    exact = held.exact.mean(1)
    pair = pairs(held)
    train_predicted = model(train.context, train.spatial)
    train_gap = targets.pair.difference(train_predicted)
    guess = residual(pair.difference(predicted), pair, pair_means(train_gap, targets.pair))
    truth = residual(pair.difference(exact), pair, targets.priors)
    known = torch.tensor([key in targets.priors for key in pair.names]).reshape_as(pair.live)
    valid = pair.live & known
    matched, subset = shuffle_pairs(pair.names, held.seeds, valid)
    shuffled = guess.flatten(0, 1)[matched].reshape_as(guess)
    forecast_scores = critic(predicted).squeeze(-1).sigmoid()[:, None].expand_as(held.outcomes)
    geometry = normalized_geometry(guess[valid], truth[valid])
    geometry["forecast_rank"] = covariance_rank(guess[valid])
    geometry["exact_rank"] = covariance_rank(truth[valid])
    numeric = len(FACT_SCALES)
    forecast_facts = encoder.read_facts(predicted)[..., :numeric]
    exact_facts = encoder.read_facts(exact)[..., :numeric]
    observed_facts = held.facts.mean(1)
    forecast_matched = normalized_geometry(guess[subset], truth[subset])
    shuffled_matched = normalized_geometry(shuffled[subset], truth[subset])
    def value_effect(past, held_out):
        prior = pair_means(targets.pair.difference(critic(past)), targets.pair)
        return residual(pair.difference(critic(held_out)), pair, prior)[valid]

    value_geometry = normalized_geometry(value_effect(train_predicted, predicted), value_effect(targets.exact, exact))
    def repeatable_effect(reply, training_reply):
        prior = pair_means(targets.pair.difference(training_reply), targets.pair)
        return residual(pair.difference(reply), pair, prior)[valid] @ targets.repeat_projection

    first, second = [repeatable_effect(reply, training_reply) for reply, training_reply in
                     zip(held.exact.unbind(1), train.exact.unbind(1), strict=True)]
    repeatable_geometry = normalized_geometry(guess[valid] @ targets.repeat_projection, (first + second) / 2)
    return {
        "rank": report_scores(forecast_scores, held),
        "forecast_loss": float(forecast_loss(predicted, critic, held.exact, torch.ones_like(held.context[..., 0], dtype=torch.bool),
                                             held.outcomes.mean(1))),
        "latent_mse": float(F.mse_loss(predicted, exact)),
        "fact_mse": float(F.mse_loss(forecast_facts, observed_facts)),
        "exact_fact_mse": float(F.mse_loss(exact_facts, observed_facts)),
        "live_pairs": int(valid.sum()), "matched_pairs": int(subset.sum()), "geometry": geometry,
        "matched_geometry": forecast_matched, "shuffled_geometry": shuffled_matched, "value_geometry": value_geometry,
        "repeatable_geometry": repeatable_geometry, "repeatable_reply_cosine": normalized_geometry(first, second)["cosine"],
    }, forecast_scores


def fit(arm, starting, train, valid, targets, critic, encoder, args):
    started = time.monotonic()
    model = copy.deepcopy(starting).eval().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = torch.Generator().manual_seed(522)
    mask = torch.ones(train.context.shape[:2], dtype=torch.bool)
    best, geometry_best, history = None, None, []
    for update in range(args.steps + 1):
        if update % 40 == 0 or update == args.steps:
            metrics, _ = assess(model, train, valid, targets, critic, encoder)
            history.append({"update": update, "train_loss": float(loss.detach()) if update else None,
                            "validation": metrics})
            geometry = metrics["repeatable_geometry" if arm == REPEATABLE else "geometry"]
            key = metrics["rank"]["regret"], -geometry["r2_vs_zero"]
            if best is None or key < best[0]:
                best = (key, update, copy.deepcopy(model.state_dict()))
            if geometry_best is None or key[::-1] < geometry_best[0]:
                geometry_best = (key[::-1], update, copy.deepcopy(model.state_dict()))
        if update == args.steps:
            break
        roots = torch.randint(len(train.seeds), (64,), generator=rng)
        match = targets.matches[torch.randint(len(targets.matches), (32,), generator=rng)]
        forecast = model(train.context[roots], train.spatial[roots])
        loss = forecast_loss(forecast, critic, train.exact[roots], mask[roots], train.outcomes[roots].mean(1))
        if arm == "global_vicreg":
            loss = loss + WEIGHT * vicreg(forecast.flatten(0, 1) @ targets.global_projection)
        if arm.startswith("conditional_") or arm == REPEATABLE:
            project = targets.repeat_projection if arm == REPEATABLE else targets.effect_projection
            predicted, exact = targets.paired_effects(model, train, match, project)
            penalty = targets.sigreg(predicted) if arm == "conditional_sigreg" else vicreg(predicted)
            if arm in ("conditional_matching", REPEATABLE):
                penalty = penalty + F.smooth_l1_loss(predicted, exact)
            loss = loss + WEIGHT * penalty
        if not loss.isfinite():
            raise ValueError(f"{arm} loss became nonfinite at update {update}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    selected, selections = {}, {}
    for kind, selection in (("rank", best), ("geometry", geometry_best)):
        path = args.output / f"{arm}_{kind}.pt"
        torch.save({"forecast": selection[2], "update": selection[1]}, path)
        checkpoint = copy.deepcopy(starting).eval().requires_grad_(False)
        checkpoint.load_state_dict(selection[2])
        selected[kind] = checkpoint
        selections[kind] = {"update": selection[1], "checkpoint": checkpoint_identity(path)}
    print({"arm": arm, "update": best[1], "validation_regret": best[0][0], "validation_effect_r2": -best[0][1]},
          flush=True)
    return selected, {"selections": selections, "history": history, "seconds": time.monotonic() - started}


def load_experiment(spatial_fit):
    meta = read_json(spatial_fit / "report.json")
    source_path = Path(meta["identities"]["checkpoint"]["path"])
    snapshot = spatial_fit / "spatial_with_map.pt"
    if (checkpoint_identity(source_path) != meta["identities"]["checkpoint"]
            or checkpoint_identity(snapshot) != meta["training"]["spatial_with_map"]["checkpoint"]):
        raise ValueError("the fixed hierarchy or spatial fit changed")
    source = torch.load(source_path, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("a frozen encoder changed")
    actor, params = load_portfolio(actor_path, "cpu")
    coarse = load_state_encoder(coarse_path)
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(source["state"])
    encoder, critic, initial = load_fit(snapshot, actor.core.latent, coarse[0][0].in_features,
                                       hierarchy.forecast[0].in_features)

    def load(split, paths):
        return load_forks(split, paths, source, meta["ranker"], hierarchy, actor, coarse, encoder)

    return snapshot, source, params, encoder, critic, initial, load


def parser_for_experiment(*, require_raw_splits=True):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spatial-fit", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("train", "extra-train", "validation", "test"):
        parser.add_argument(f"--{name}", type=Path, nargs=2, required=require_raw_splits)
    parser.add_argument("--seen-test", type=Path, action="append", default=[])
    parser.add_argument("--lr", type=float, default=0.0003)
    return parser


def earlier_test_seeds(args):
    return {seed for manifest in args.seen_test for seed in read_json(manifest)["splits"]["test"]["seeds"]}


def main():
    parser = parser_for_experiment()
    parser.add_argument("--evaluate-locked", action="store_true")
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=(*ARMS, REPEATABLE))
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    if not np.isfinite(args.lr) or args.lr <= 0 or args.steps <= 0:
        parser.error("training updates and learning rate must be positive")
    started = time.monotonic()
    torch.set_num_threads(4)
    snapshot, source, params, encoder, critic, initial, load = load_experiment(args.spatial_fit)

    train = merge(load("train", args.train), load("train", args.extra_train))
    valid = load("validation", args.validation)
    trained = set(train.seeds) | set(source["train_seeds"])
    validation = set(valid.seeds) | set(source["validation_seeds"])
    if trained & validation:
        raise ValueError("training and validation maps overlap")
    targets = Targets(train)
    report = {"starting_checkpoint": checkpoint_identity(snapshot), "steps": args.steps,
              "lr": args.lr, "spread_target": FLOOR, "regularizer_weight": WEIGHT, "axes": AXES,
              "repeatable_train_reliability": targets.train_reliability.tolist(),
              "train": {"roots": len(train.seeds), "maps": len(set(train.seeds)), "matched_pairs": len(targets.matches)},
              "initial_validation": assess(initial, train, valid, targets, critic, encoder)[0], "training": {}}
    models = {"initial": initial}
    lock_path = args.output / "locked_validation.json"
    if args.evaluate_locked:
        locked = read_json(lock_path)
        if locked["starting_checkpoint"] != report["starting_checkpoint"] or locked["train"] != report["train"]:
            raise ValueError("locked fit comes from a different checkpoint or training panel")
        report = locked
        for arm, training in report["training"].items():
            for kind, selection in training["selections"].items():
                path = args.output / f"{arm}_{kind}.pt"
                if checkpoint_identity(path) != selection["checkpoint"]:
                    raise ValueError("locked checkpoint changed")
                model = copy.deepcopy(initial).eval().requires_grad_(False)
                model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["forecast"])
                models[arm if kind == "rank" else f"{arm}_geometry"] = model
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for arm in args.arms:
            selected, report["training"][arm] = fit(arm, initial, train, valid, targets, critic, encoder, args)
            models[arm] = selected["rank"]
            models[f"{arm}_geometry"] = selected["geometry"]
        log_json(lock_path, report)

    used = trained | validation | earlier_test_seeds(args) | set(params["train_seeds"]) | set(params.get("validation_seeds", ()))
    test = load("test", args.test)
    if set(test.seeds) & used:
        raise ValueError("fresh test overlaps an earlier map pool")
    metrics, scores = {}, {}
    for arm, model in models.items():
        metrics[arm], scores[arm] = assess(model, train, test, targets, critic, encoder)
    scores["exact"] = critic(test.exact).squeeze(-1).sigmoid()
    scores["exact_mean"] = critic(test.exact.mean(1)).squeeze(-1).sigmoid()[:, None].expand_as(test.outcomes)
    for arm in ("exact", "exact_mean"):
        metrics[arm] = {"rank": report_scores(scores[arm], test)}
    report["test"] = metrics
    report["paired"] = {f"{name}_vs_{baseline}": compare(scores[name], scores[baseline], test)
                        for baseline in ("initial", "baseline") if baseline in scores
                        for name in scores if name != baseline}
    report["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", report)
    print({name: row["rank"]["regret"] for name, row in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()
