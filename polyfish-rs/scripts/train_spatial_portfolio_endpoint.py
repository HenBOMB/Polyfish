"""Compare five-turn targets from summary facts, pooled board features, and tiled features."""

import argparse
import copy
from dataclasses import dataclass, replace
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from distill_portfolio_value_gaps import gather
from evaluate_portfolio_commitments import FACT_SCALES, endpoint, fact_vector
from portfolio_hierarchy import (
    HORIZON, LATENT_WIDTH, EndpointForecast, Hierarchy, board_features, goal_key, goal_tensor, load_state_encoder,
)
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_live_portfolio_critic import Panel, compare, fit, masks, read_rows, report_scores, score
from train_portfolio_hierarchy import effects, pairwise
from world_pilot_common import mlp
from world_pilot_graph import BOARD, MAP
from world_pilot_portfolio_train import load_portfolio, unpack_frames

ARMS = ("coarse", "pooled", "spatial", "coarse_with_map", "spatial_with_map")
TILE_CHANNELS = 10


@dataclass(frozen=True)
class EndpointFeatures:
    spatial: torch.Tensor
    pooled: torch.Tensor
    facts: torch.Tensor
    tiles: torch.Tensor
    visible: torch.Tensor

    def select(self, indices):
        return EndpointFeatures(self.spatial[indices], self.pooled[indices], self.facts[indices],
                                self.tiles[indices], self.visible[indices])


@dataclass(frozen=True)
class Dataset:
    comparisons: Panel
    features: EndpointFeatures
    present: torch.Tensor
    context: torch.Tensor
    start_map: torch.Tensor
    expansion: torch.Tensor


class EndpointEncoder(nn.Module):
    def __init__(self, base_width, facts_width, use_map, identity_weight=0):
        super().__init__()
        self.use_map = use_map
        self.identity_weight = identity_weight
        self.project = nn.Conv2d(32, 8, 1)
        self.encode = mlp(base_width + facts_width + 8 * BOARD, 256, LATENT_WIDTH)
        self.read_tiles = nn.Linear(LATENT_WIDTH, TILE_CHANNELS * BOARD)
        self.read_facts = nn.Linear(LATENT_WIDTH, facts_width)

    def forward(self, features):
        if self.use_map:
            tiles = self.project(features.spatial).flatten(1)
        else:
            tiles = features.pooled.new_zeros((len(features.pooled), 8 * BOARD))
        return self.encode(torch.cat((features.pooled, features.facts, tiles), dim=1)).tanh()


@torch.no_grad()
def tile_labels(packed):
    raw = packed[:, :MAP].reshape(-1, 70, BOARD)
    unit = raw[:, 64:70].amax(1) > 0.5
    owner = raw[:, 25]
    tiles = torch.cat(((unit & (owner > 0))[:, None], (unit & (owner < 0))[:, None],
                       raw[:, 64:70] > 0.5, raw[:, 30:31] > 0.5, raw[:, 43:44] > 0.5), dim=1)
    return tiles, raw[:, 38] > 0.5


@torch.no_grad()
def endpoint_features(actor, points):
    spatial, pooled, tiles, visible = [], [], [], []
    for i in range(0, len(points), 64):
        packed = unpack_frames([point["packed"] for point in points[i:i + 64]], "cpu")
        h, z, _ = actor.core.encode_packed(packed)
        spatial.append(h)
        pooled.append(z)
        labels, known = tile_labels(packed)
        tiles.append(labels)
        visible.append(known)
    return EndpointFeatures(torch.cat(spatial), torch.cat(pooled),
                            torch.tensor([fact_vector(point) for point in points], dtype=torch.float32),
                            torch.cat(tiles), torch.cat(visible))


@torch.no_grad()
def load_dataset(split, directories, source, ranker, network, actor, coarse):
    first, second = read_rows(split, directories, source, ranker)
    branches = [row["branches"] for row in first]
    codes, valid = goal_tensor([[branch["spec"] for branch in group] for group in branches])
    start_map, start = board_features(actor, [row["packed"] for row in first])
    indices, forecast, _ = network.plan(start, codes, valid)
    for row, shortlist in zip(first, indices.tolist(), strict=True):
        actual = [goal_key(row["branches"][i]["spec"]) for i in shortlist]
        if actual != [goal_key(spec) for spec in row["proposal"]["goals"]]:
            raise ValueError(f"{row['id']}: the frozen proposer changed the archived shortlist")
    points = [endpoint(branch, HORIZON) for pair in zip(first, second, strict=True)
              for row in pair for branch in row["branches"]]
    features = endpoint_features(actor, points)
    present = valid[:, None, :].expand(-1, 2, -1)
    outcomes = torch.zeros(present.shape)
    outcomes[present] = torch.tensor([branch["value"] for pair in zip(first, second, strict=True)
                                     for row in pair for branch in row["branches"]])
    live = torch.zeros_like(present)
    live[present] = torch.tensor([point["result"] is None for point in points])
    exact = torch.zeros((*present.shape, LATENT_WIDTH))
    exact[present] = coarse(features.facts)
    comparisons = Panel([row["seed"] for row in first], exact, forecast, outcomes, live, valid, indices)
    expansion = (codes[..., 0].gather(1, indices) == 1)
    if not expansion.any(dim=1).all():
        raise ValueError("the fixed shortlist needs Expansion as a common baseline")
    return Dataset(comparisons, features, present, network.context(start, codes), start_map, expansion)


def reconstruction(encoder, features):
    z = encoder(features)
    tile = encoder.read_tiles(z).reshape(-1, TILE_CHANNELS, BOARD)
    facts = encoder.read_facts(z)
    loss = endpoint_readout_loss(tile, facts, features.tiles, features.visible, features.facts, encoder.identity_weight)
    return loss, tile


def endpoint_readout_loss(tile, facts, labels, visible, summary_labels, identity_weight):
    occupied = labels[:, :2].any(1)
    mask = visible[:, None, :].expand_as(labels).clone()
    mask[:, 2:8] &= occupied[:, None, :]
    weights = tile.new_tensor([10, 10, 1, 1, 1, 1, 1, 1, 12, 12])[None, :, None]
    spatial = F.binary_cross_entropy_with_logits(tile, labels.to(tile), pos_weight=weights, reduction="none")
    numeric = len(FACT_SCALES)
    summary = F.mse_loss(facts[:, :numeric], summary_labels[:, :numeric])
    tech = F.binary_cross_entropy_with_logits(facts[:, numeric:], summary_labels[:, numeric:], pos_weight=facts.new_tensor(4))
    identity_mask = mask[:, 2:8]
    identity = (spatial[:, 2:8] * identity_mask).sum() / identity_mask.sum().clamp_min(1)
    return (spatial * mask).sum() / mask.sum() + summary + tech + identity_weight * identity


@torch.no_grad()
def reconstruction_metrics(encoder, features):
    def fidelity(actual, predicted):
        tp = (actual & predicted).sum().item()
        p = predicted.sum().item()
        r = actual.sum().item()
        return {"precision": tp / max(p, 1), "recall": tp / max(r, 1), "f1": 2 * tp / max(p + r, 1)}

    losses, logits = [], []
    for ids in torch.arange(len(features.facts)).split(128):
        loss, forecast = reconstruction(encoder, features.select(ids))
        losses.append(float(loss) * len(ids))
        logits.append(forecast)
    predictions = torch.cat(logits) > 0
    obs = features.visible
    actual = features.tiles & obs[:, None]
    predictions &= obs[:, None]
    occupied = actual[:, :2].any(1)
    return {"loss": sum(losses) / len(features.facts),
            "own_unit": fidelity(actual[:, 0], predictions[:, 0]),
            "enemy_unit": fidelity(actual[:, 1], predictions[:, 1]),
            "city": fidelity(actual[:, 8], predictions[:, 8]),
            "village": fidelity(actual[:, 9], predictions[:, 9]),
            "unit_type_accuracy": float((actual[:, 2:8] == predictions[:, 2:8]).all(1)[occupied].float().mean())}


def train_encoder(encoder, train, valid, steps, batch_size):
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=0.001)
    best = None
    history = []
    sampler = torch.Generator().manual_seed(613)
    for step in range(1, steps + 1):
        batch = torch.randint(len(train.facts), (batch_size,), generator=sampler)
        loss, _ = reconstruction(encoder, train.select(batch))
        if not loss.isfinite():
            raise ValueError("nonfinite endpoint reconstruction loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 80 == 0 or step == steps:
            metrics = reconstruction_metrics(encoder, valid)
            history.append({"update": step, "training_loss": float(loss.detach()), "validation": metrics})
            if best is None or metrics["loss"] < best[0]:
                best = (metrics["loss"], copy.deepcopy(encoder.state_dict()), step)
    encoder.load_state_dict(best[1])
    return encoder.eval().requires_grad_(False), best[2], history


@torch.no_grad()
def replace_exact(encoder, dataset):
    exact = torch.zeros_like(dataset.comparisons.exact)
    exact[dataset.present] = torch.cat([encoder(dataset.features.select(ids))
                                       for ids in torch.arange(len(dataset.features.facts)).split(128)])
    return replace(dataset.comparisons, exact=exact)


def forecast_loss(latent, critic, exact, valid, target):
    mean = exact.mean(dim=1)
    absolute = F.mse_loss(latent[valid], mean[valid])
    effect = F.mse_loss(effects(latent, valid)[valid], effects(mean, valid)[valid])
    logits = critic(latent).squeeze(-1)
    outcome = F.binary_cross_entropy_with_logits(logits[valid], target[valid]) + pairwise(logits, target, valid)
    return 3 * absolute + 6 * effect + 0.15 * outcome


@torch.no_grad()
def predict(forecast, dataset, panel):
    full = forecast(dataset.context, dataset.start_map)
    return replace(panel, predicted=gather(full, panel.indices))


@torch.no_grad()
def forecast_metrics(forecast, critic, dataset, panel):
    actual = panel.exact.mean(dim=1)
    predicted = forecast(dataset.context, dataset.start_map)
    valid = panel.valid
    changes = effects(actual, valid)
    predicted_changes = effects(predicted, valid)
    shuffled = torch.zeros_like(predicted_changes)
    for i, mask in enumerate(valid):
        shuffled[i, mask] = predicted_changes[i, mask].roll(1, dims=0)
    return {
        **report_scores(score(critic, predict(forecast, dataset, panel), predicted=True), panel),
        "latent_mse": float(F.mse_loss(predicted[valid], actual[valid])),
        "effect_mse": float(F.mse_loss(predicted_changes[valid], changes[valid])),
        "no_effect_mse": float(changes[valid].square().mean()),
        "shuffled_mse": float(F.mse_loss(shuffled[valid], changes[valid])),
        "reply_variance_floor": float((panel.exact[:, 0] - panel.exact[:, 1])[valid].square().mean() / 4),
    }


def train_forecast(forecast, critic, train, exact_train, valid, exact_valid, steps, batch_size):
    optimizer = torch.optim.AdamW(forecast.parameters(), lr=0.001)
    sampler = torch.Generator().manual_seed(522)
    history = []
    best = None
    target = exact_train.outcomes.mean(dim=1)
    for step in range(1, steps + 1):
        idx = torch.randint(len(train.context), (batch_size,), generator=sampler)
        latent = forecast(train.context[idx], train.start_map[idx])
        loss = forecast_loss(latent, critic, exact_train.exact[idx],
                             exact_train.valid[idx], target[idx])
        if not loss.isfinite():
            raise ValueError("nonfinite endpoint forecast loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == steps:
            measured = forecast_metrics(forecast, critic, valid, exact_valid)
            with torch.no_grad():
                val_loss = forecast_loss(forecast(valid.context, valid.start_map), critic, exact_valid.exact,
                                         exact_valid.valid, exact_valid.outcomes.mean(dim=1))
            history.append({"update": step, "training_loss": float(loss.detach()),
                            "validation_loss": float(val_loss), "validation": measured})
            key = (measured["regret"], measured["live_regret"], measured["effect_mse"])
            if best is None or key < best[0]:
                best = (key, copy.deepcopy(forecast.state_dict()), step)
    forecast.load_state_dict(best[1])
    return forecast.eval().requires_grad_(False), best[2], history


def evaluate(dataset, fitted, network, ordinary):
    panel = dataset.comparisons
    expansion = dataset.expansion[:, None].expand_as(panel.targets).float()
    original = score(network.value, panel, predicted=True)
    ordinary_exact = score(ordinary, panel)
    expected = panel.targets.mean(dim=1)
    expansion_points = (expected * dataset.expansion).sum(1)
    report = {"expansion": report_scores(expansion, panel), "original_prediction": report_scores(original, panel),
              "previous_exact_critic": report_scores(ordinary_exact, panel),
              "better_than_expansion_available": int((expected.max(dim=1).values > expansion_points).sum()),
              "arms": {}}
    for name, (encoder, critic, forecaster) in fitted.items():
        exact = panel if encoder is None else replace_exact(encoder, dataset)
        upper = score(critic, exact)
        forecast = predict(forecaster, dataset, exact)
        projected = score(critic, forecast, predicted=True)
        stats = {"exact": report_scores(upper, exact),
                 "forecast": forecast_metrics(forecaster, critic, dataset, exact),
                 "exact_vs_previous": compare(upper, ordinary_exact, panel),
                 "forecast_vs_original": compare(projected, original, panel)}
        for key, scores in (("exact", upper), ("forecast", projected)):
            chosen = scores.mean(dim=1).argmax(dim=1)
            chosen_points = expected.gather(1, chosen[:, None]).squeeze(1)
            stats[key].update(versus_expansion=compare(scores, expansion, panel),
                              better_than_expansion=int((chosen_points > expansion_points).sum()),
                              worse_than_expansion=int((chosen_points < expansion_points).sum()))
        if encoder is not None:
            stats["reconstruction"] = reconstruction_metrics(encoder, dataset.features)
        report["arms"][name] = stats
    return report


def load_fit(path, base_width, facts_width, ctx):
    state = torch.load(path, weights_only=True, map_location="cpu")
    encoder = None
    if state["encoder"] is not None:
        encoder = EndpointEncoder(base_width, facts_width, state["arm"].startswith("spatial"), state.get("identity_weight", 0))
        encoder.load_state_dict(state["encoder"])
        encoder.eval().requires_grad_(False)
    critic, forecast = mlp(LATENT_WIDTH, 64, 1), EndpointForecast(ctx, state["use_map"])
    critic.load_state_dict(state["critic"])
    forecast.load_state_dict(state["forecast"])
    return encoder, critic.eval().requires_grad_(False), forecast.eval().requires_grad_(False)


def initial_forecast(width, use_map):
    torch.manual_seed(133)
    pooled = EndpointForecast(width)
    if not use_map:
        return pooled
    tiled = EndpointForecast(width, True)
    with torch.no_grad():
        tiled.transition[0].weight.zero_()
        tiled.transition[0].weight[:, :width].copy_(pooled.transition[0].weight)
        tiled.transition[0].bias.copy_(pooled.transition[0].bias)
        tiled.transition[-1].load_state_dict(pooled.transition[-1].state_dict())
    return tiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "coarse-critic", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("train", "validation", "test"):
        parser.add_argument(f"--{name}", type=Path, nargs=2, metavar=("STRATEGIST", "GREEDY"))
    parser.add_argument("--fitted", type=Path)
    parser.add_argument("--reconstruction-updates", type=int, default=800)
    parser.add_argument("--critic-updates", type=int, default=240)
    parser.add_argument("--forecast-updates", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--identity-weight", type=float, default=0,
                        help="additional reconstruction weight for unit type on occupied tiles")
    args = parser.parse_args()
    if args.fitted:
        if not args.test or args.train or args.validation:
            parser.error("--fitted requires only --test")
    elif not args.train or not args.validation or args.test:
        parser.error("fit on train and validation in a separate run before evaluating test")
    if min(args.reconstruction_updates, args.critic_updates, args.forecast_updates, args.batch_size) < 1:
        parser.error("training budgets and batch size must be positive")
    if not 0 <= args.identity_weight < float("inf"):
        parser.error("the unit type reconstruction weight must be nonnegative and finite")
    clock = time.monotonic()
    torch.set_num_threads(4)
    source = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("the frozen actor or coarse endpoint encoder changed")
    actor, actor_metadata = load_portfolio(actor_path, torch.device("cpu"))
    coarse = load_state_encoder(coarse_path)
    network = Hierarchy(actor.core.latent)
    network.load_state_dict(source["state"])
    network.eval().requires_grad_(False)
    ordinary = mlp(LATENT_WIDTH, 64, 1)
    reference = torch.load(args.coarse_critic, weights_only=True, map_location="cpu")
    ordinary.load_state_dict({k.removeprefix("value."): v for k, v in reference["state"].items() if k.startswith("value.")})
    ordinary.eval().requires_grad_(False)
    base_width = actor.core.latent
    identities = {"checkpoint": checkpoint_identity(args.checkpoint), "coarse_critic": checkpoint_identity(args.coarse_critic)}
    args.output.mkdir(parents=True, exist_ok=False)

    if args.fitted:
        locked = read_json(args.fitted / "report.json")
        if locked["identities"] != identities:
            raise ValueError("the base hierarchy or comparison critic changed")
        test = load_dataset("test", args.test, source, locked["ranker"], network, actor, coarse)
        used = set(locked["train_seeds"] + locked["validation_seeds"])
        for key in ("train_seeds", "validation_seeds"):
            used.update(actor_metadata.get(key, ()))
        if set(test.comparisons.seeds) & used:
            raise ValueError("test maps must be disjoint")
        fitted = {}
        for name in ARMS:
            path = args.fitted / f"{name}.pt"
            if checkpoint_identity(path) != locked["training"][name]["checkpoint"]:
                raise ValueError(f"the {name} checkpoint changed after selection")
            fitted[name] = load_fit(path, base_width, test.features.facts.size(1), test.context.size(-1))
        report = {"identities": identities, "selected": locked["selected"],
                  "test": evaluate(test, fitted, network, ordinary)}
    else:
        ranker = read_json(args.train[0] / "collection.json")["ranker"]
        train = load_dataset("train", args.train, source, ranker, network, actor, coarse)
        valid = load_dataset("validation", args.validation, source, ranker, network, actor, coarse)
        train_seeds = sorted(set(train.comparisons.seeds) | set(source["train_seeds"]) | set(reference["train_seeds"]))
        valid_seeds = sorted(set(valid.comparisons.seeds) | set(source["validation_seeds"]) | set(reference["validation_seeds"]))
        if set(train_seeds) & set(valid_seeds):
            raise ValueError("train and validation maps overlap")
        fitted, training, exact_arms = {}, {}, {}
        for arm in ARMS:
            exact_arm = arm.removesuffix("_with_map")
            use_map = exact_arm != arm
            details = {"exact_arm": exact_arm}
            if exact_arm not in exact_arms:
                encoder = None
                train_panel, valid_panel = train.comparisons, valid.comparisons
                if arm != "coarse":
                    torch.manual_seed(131)
                    encoder = EndpointEncoder(base_width, train.features.facts.size(1), arm == "spatial", args.identity_weight)
                    encoder, step, history = train_encoder(
                        encoder, train.features, valid.features, args.reconstruction_updates, args.batch_size,
                    )
                    train_panel, valid_panel = replace_exact(encoder, train), replace_exact(encoder, valid)
                    details.update(reconstruction_update=step, reconstruction=history)
                torch.manual_seed(132)
                critic, step, history = fit(mlp(LATENT_WIDTH, 64, 1), train_panel, valid_panel,
                                            masks(train_panel)["all"], args.critic_updates, 0.001, float("inf"))
                details.update(critic_update=step, critic=history)
                exact_arms[exact_arm] = encoder, critic, train_panel, valid_panel
            encoder, critic, train_panel, valid_panel = exact_arms[exact_arm]
            forecast, forecast_step, forecast_history = train_forecast(
                initial_forecast(train.context.size(-1), use_map), critic, train, train_panel,
                valid, valid_panel, args.forecast_updates, args.batch_size,
            )
            path = args.output / f"{arm}.pt"
            runtime = args.output / f"hierarchy_{arm}.pt"
            weights = {"version": 1, "use_map": use_map, "critic": critic.state_dict(), "forecast": forecast.state_dict()}
            torch.save({"arm": arm, "encoder": encoder.state_dict() if encoder is not None else None,
                        "identity_weight": args.identity_weight, **weights}, path)
            torch.save({**source, "endpoint_ranker": weights, "train_seeds": train_seeds, "validation_seeds": valid_seeds},
                       runtime)
            fitted[arm] = encoder, critic, forecast
            training[arm] = {**details, "checkpoint": checkpoint_identity(path), "runtime": checkpoint_identity(runtime),
                             "forecast_update": forecast_step, "forecast": forecast_history}
        validation = evaluate(valid, fitted, network, ordinary)
        selected = min(ARMS, key=lambda arm: (validation["arms"][arm]["forecast"]["regret"],
                                             validation["arms"][arm]["forecast"]["live_regret"]))
        report = {"identities": identities, "ranker": ranker, "train_seeds": train_seeds,
                  "settings": {"identity_weight": args.identity_weight, "batch_size": args.batch_size,
                               "reconstruction_updates": args.reconstruction_updates,
                               "critic_updates": args.critic_updates, "forecast_updates": args.forecast_updates},
                  "validation_seeds": valid_seeds, "training": training, "selected": selected, "validation": validation}
    report["seconds"] = time.monotonic() - clock
    log_json(args.output / "report.json", report)
    measured = report["test" if args.fitted else "validation"]
    print({"selected": report["selected"], "expansion": measured["expansion"]["regret"],
           "arms": {name: {key: pair[key]["regret"] for key in ("exact", "forecast")}
                    for name, pair in measured["arms"].items()}}, flush=True)


if __name__ == "__main__":
    main()
