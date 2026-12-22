"""Fit the five-turn predictor with matched real, shuffled and masked first-turn orders."""

import argparse
import copy
from dataclasses import dataclass, replace
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from distill_portfolio_value_gaps import gather
from evaluate_portfolio_commitments import load_panel
from portfolio_hierarchy import EndpointForecast, Hierarchy, goal_key, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_live_portfolio_critic import compare, report_scores, score
from train_spatial_portfolio_endpoint import Dataset, forecast_loss, load_dataset, load_fit, replace_exact
from train_portfolio_hierarchy import effects
from world_pilot_graph import BOARD
from world_pilot_portfolio_model import MAX_ORDERS, SAVE_FOR_TECH, TECHNOLOGY_COUNT
from world_pilot_portfolio_train import load_portfolio

ARMS = ("masked", "shuffled", "orders")
ORDER_KINDS = 6
ORDER_STRIDE = 2 * BOARD + ORDER_KINDS
ORDER_INPUT = MAX_ORDERS * ORDER_STRIDE + TECHNOLOGY_COUNT
PLAN_WIDTH = 32


@dataclass(frozen=True)
class Examples:
    dataset: Dataset
    orders: torch.Tensor
    shuffled: torch.Tensor

    @property
    def panel(self):
        return self.dataset.comparisons


def order_vector(plan):
    features = torch.zeros(ORDER_INPUT)
    if len(plan) > MAX_ORDERS:
        raise ValueError("the lower plan exceeded its order budget")
    for slot, (kind, source, target) in enumerate(plan):
        if not 0 <= kind < ORDER_KINDS:
            raise ValueError("unrecognized portfolio order")
        offset = slot * ORDER_STRIDE
        features[offset + 2 * BOARD + kind] = 1
        if kind == SAVE_FOR_TECH:
            if source != BOARD or not 0 <= target < TECHNOLOGY_COUNT:
                raise ValueError("invalid technology order")
            features[MAX_ORDERS * ORDER_STRIDE + target] = 1
        else:
            if not (0 <= source < BOARD and 0 <= target < BOARD):
                raise ValueError("invalid order source or target tile")
            features[offset + source] = 1
            features[offset + BOARD + target] = 1
    return features


def shuffle_orders(orders, valid, sampler):
    """Derange the valid orders independently within each root."""
    counts = valid.sum(dim=1, keepdim=True)
    shifts = (torch.rand((len(orders), 1), generator=sampler) * (counts - 1)).long() + 1
    shuffled = (torch.arange(orders.size(1)) + shifts) % counts
    return gather(orders, shuffled) * valid.unsqueeze(-1)


class OrderForecast(nn.Module):
    def __init__(self, base, context_width):
        super().__init__()
        self.order_projection = nn.Linear(ORDER_INPUT, PLAN_WIDTH, bias=False)
        self.forecast = EndpointForecast(context_width + PLAN_WIDTH, use_map=True)
        with torch.no_grad():
            self.forecast.map_projection.load_state_dict(base.map_projection.state_dict())
            source = base.transition[0]
            fusion = self.forecast.transition[0]
            fusion.weight[:, :context_width].copy_(source.weight[:, :context_width])
            fusion.weight[:, context_width:context_width + PLAN_WIDTH].zero_()
            fusion.weight[:, context_width + PLAN_WIDTH:].copy_(source.weight[:, context_width:])
            fusion.bias.copy_(source.bias)
            self.forecast.transition[-1].load_state_dict(base.transition[-1].state_dict())

    def forward(self, context, spatial, orders):
        return self.forecast(torch.cat((context, self.order_projection(orders)), dim=-1), spatial)


@torch.no_grad()
def examples(split, paths, source, ranker, hierarchy, actor, coarse, encoder):
    data = load_dataset(split, paths, source, ranker, hierarchy, actor, coarse)
    panel = replace_exact(encoder, data)
    rows = load_panel(paths[0] / f"{split}.jsonl.gz")
    if [row["seed"] for row in rows] != panel.seeds:
        raise ValueError("first-turn orders are out of endpoint order")
    orders = torch.zeros((*panel.valid.shape, ORDER_INPUT))
    for i, row in enumerate(rows):
        stored = [goal_key(row["branches"][j]["spec"]) for j in panel.indices[i].tolist()]
        if stored != [goal_key(goal) for goal in row["proposal"]["goals"]]:
            raise ValueError("orders did not match the frozen goal shortlist")
        for j, branch in enumerate(row["branches"]):
            orders[i, j] = order_vector(branch["rounds"][0]["orders"])
    # load_dataset verifies these orders are identical across the two continuations.
    shuffled = shuffle_orders(orders, panel.valid, torch.Generator().manual_seed(249))
    return Examples(replace(data, comparisons=panel), orders, shuffled)


def inputs(data, arm):
    if arm == "orders":
        return data.orders
    if arm == "shuffled":
        return data.shuffled
    return torch.zeros_like(data.orders)


@torch.no_grad()
def latent_and_scores(model, critic, data, arm):
    latent = model(data.dataset.context, data.dataset.start_map, inputs(data, arm))
    projected = replace(data.panel, predicted=gather(latent, data.panel.indices))
    return latent, score(critic, projected, predicted=True)


@torch.no_grad()
def assess(latent, scores, data):
    panel = data.panel
    real = panel.exact.mean(dim=1)
    valid = panel.valid
    predicted_effect = effects(latent, valid)[valid]
    target_effect = effects(real, valid)[valid]
    return {**report_scores(scores, panel), "effect_mse": float(F.mse_loss(predicted_effect, target_effect)),
            "no_effect_mse": float(target_effect.square().mean())}


@torch.no_grad()
def tile_effects(encoder, latent, data):
    panel = data.panel
    slots = torch.zeros_like(data.dataset.present, dtype=torch.long)
    slots[data.dataset.present] = torch.arange(len(data.dataset.features.facts))
    picked = panel.indices[:, None, :].expand(-1, 2, -1)
    selected = slots.gather(2, picked)
    labels = data.dataset.features.tiles[selected][:, :, :, :2].float()
    visible = data.dataset.features.visible[selected]
    alive = panel.live.gather(2, picked)
    forecast = gather(latent, panel.indices)
    probability = encoder.read_tiles(forecast).reshape(*forecast.shape[:2], -1, BOARD)[:, :, :2].sigmoid()
    results = {}
    pair = torch.triu_indices(panel.indices.size(1), panel.indices.size(1), offset=1)
    truth = labels[:, :, pair[0]] - labels[:, :, pair[1]]
    predicted = probability[:, pair[0]] - probability[:, pair[1]]
    known = visible[:, :, pair[0]] & visible[:, :, pair[1]]
    live = alive[:, :, pair[0]] & alive[:, :, pair[1]]
    changed = (truth != 0) & known.unsqueeze(3) & live[..., None, None]
    signed = predicted[:, None] * truth
    for i, name in enumerate(("friendly", "enemy")):
        values = signed[:, :, :, i][changed[:, :, :, i]]
        correct = (values > 0).float() + 0.5 * (values == 0).float()
        results[name] = {"tiles": len(values), "direction_accuracy": float(correct.mean()),
                         "signed_probability_gap": float(values.mean()),
                         "mse": float((values - 1).square().mean())}
    return results


def train(arm, base, critic, training, validation, steps, batch, lr):
    torch.manual_seed(426)
    model = OrderForecast(base, training.dataset.context.size(-1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    sampler = torch.Generator().manual_seed(941)
    shuffle_rng = torch.Generator().manual_seed(952)
    warm, _ = latent_and_scores(model, critic, validation, arm)
    with torch.no_grad():
        torch.testing.assert_close(warm, base(validation.dataset.context, validation.dataset.start_map))
    truth = training.panel.outcomes.mean(dim=1)
    valid = validation.panel
    losses, best = [], None
    for update in range(steps + 1):
        if update % 20 == 0 or update == steps:
            latent, scores = latent_and_scores(model, critic, validation, arm)
            summary = assess(latent, scores, validation)
            with torch.no_grad():
                val_loss = forecast_loss(latent, critic, valid.exact, valid.valid, valid.outcomes.mean(dim=1))
            entry = {"update": update, "validation": summary, "validation_loss": float(val_loss)}
            if update:
                entry["train_loss"] = float(loss.detach())
            losses.append(entry)
            candidate = (summary["regret"], summary["live_regret"], summary["effect_mse"])
            if best is None or candidate < best[0]:
                best = (candidate, update, copy.deepcopy(model.state_dict()))
        if update == steps:
            break
        idx = torch.randint(len(training.orders), (batch,), generator=sampler)
        order = training.orders[idx]
        if arm == "shuffled":
            order = shuffle_orders(order, training.panel.valid[idx], shuffle_rng)
        elif arm == "masked":
            order = torch.zeros_like(order)
        latent = model(training.dataset.context[idx], training.dataset.start_map[idx], order)
        loss = forecast_loss(latent, critic, training.panel.exact[idx], training.panel.valid[idx], truth[idx])
        if not loss.isfinite():
            raise ValueError("order-conditioned forecast loss became nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.load_state_dict(best[2])
    return model.eval().requires_grad_(False), best[1], losses


@torch.no_grad()
def evaluate(data, heads, initial, hierarchy, encoder, critic):
    panel = data.panel
    expansion = data.dataset.expansion[:, None].expand_as(panel.targets).float()
    original = score(hierarchy.value, panel, predicted=True)
    forecasts = {arm: latent_and_scores(head, critic, data, arm) for arm, head in heads.items()}
    forecasts["orders_swapped_at_test"] = latent_and_scores(heads["orders"], critic, data, "shuffled")
    ranking = score(critic, panel)
    warm = initial(data.dataset.context, data.dataset.start_map)
    forecasts["earlier_spatial"] = warm, score(critic, replace(panel, predicted=gather(warm, panel.indices)), predicted=True)
    outcomes = panel.targets.mean(dim=1)
    expand = (outcomes * data.dataset.expansion).sum(1)
    report = {"original": report_scores(original, panel), "expansion": report_scores(expansion, panel),
              "exact": report_scores(ranking, panel), "better_than_expansion_available": int((outcomes.amax(1) > expand).sum()),
              "unchanged_shuffle_orders": int(((data.orders == data.shuffled).all(-1) & panel.valid).sum()),
              "catalog_goals": int(panel.valid.sum()),
              "arms": {}}
    for arm, (latent, scores) in forecasts.items():
        chosen = outcomes.gather(1, scores.mean(1).argmax(1, keepdim=True)).squeeze(1)
        report["arms"][arm] = {
            **assess(latent, scores, data), "tile_difference": tile_effects(encoder, latent, data),
            "better_than_expansion": int((chosen > expand).sum()), "worse_than_expansion": int((chosen < expand).sum()),
            "versus_current": compare(scores, original, panel), "versus_expansion": compare(scores, expansion, panel),
            "versus_masked": compare(scores, forecasts["masked"][1], panel),
            "versus_shuffled": compare(scores, forecasts["shuffled"][1], panel),
        }
    report["correct_vs_swapped"] = compare(forecasts["orders"][1], forecasts["orders_swapped_at_test"][1], panel)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spatial-fit", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("train", "validation", "test"):
        parser.add_argument(f"--{name}", type=Path, nargs=2)
    parser.add_argument("--fitted", type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0003)
    args = parser.parse_args()
    if args.fitted:
        if not args.test or args.train or args.validation:
            parser.error("--fitted requires only --test")
    elif not args.train or not args.validation or args.test:
        parser.error("fit on train and validation in a separate run before evaluating test")
    if min(args.steps, args.batch_size) < 1 or not 0 < args.lr < float("inf"):
        parser.error("training budgets and learning rate must be positive")
    started = time.monotonic()
    torch.set_num_threads(4)
    upstream = read_json(args.spatial_fit / "report.json")
    hierarchy_checkpoint = Path(upstream["identities"]["checkpoint"]["path"])
    base_checkpoint = args.spatial_fit / "spatial_with_map.pt"
    base_id = checkpoint_identity(base_checkpoint)
    if (checkpoint_identity(hierarchy_checkpoint) != upstream["identities"]["checkpoint"]
            or base_id != upstream["training"]["spatial_with_map"]["checkpoint"]):
        raise ValueError("the upstream hierarchy or spatial fit changed")
    source = torch.load(hierarchy_checkpoint, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("the frozen actor or coarse encoder changed")
    actor, metadata = load_portfolio(actor_path, "cpu")
    coarse = load_state_encoder(coarse_path)
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(source["state"])
    width = hierarchy.forecast[0].in_features
    encoder, critic, prior = load_fit(base_checkpoint, actor.core.latent, coarse[0][0].in_features, width)
    ranker = upstream["ranker"]
    args.output.mkdir(parents=True, exist_ok=False)
    heads = {}
    if args.fitted:
        locked = read_json(args.fitted / "report.json")
        if locked["base"] != base_id:
            raise ValueError("the spatial forecaster changed between selection and evaluation")
        test = examples("test", args.test, source, ranker, hierarchy, actor, coarse, encoder)
        seen = set(locked["train_seeds"] + locked["validation_seeds"])
        seen.update(metadata["train_seeds"])
        seen.update(metadata.get("validation_seeds", ()))
        if set(test.panel.seeds) & seen:
            raise ValueError("test maps must be disjoint")
        for arm in ARMS:
            path = args.fitted / f"{arm}.pt"
            if checkpoint_identity(path) != locked["training"][arm]["checkpoint"]:
                raise ValueError(f"{arm} changed after validation selection")
            head = OrderForecast(prior, width)
            head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            heads[arm] = head.eval().requires_grad_(False)
        report = {"test": evaluate(test, heads, prior, hierarchy, encoder, critic), "base": base_id}
    else:
        training, validation = (examples(name, getattr(args, name), source, ranker, hierarchy, actor, coarse, encoder)
                                for name in ("train", "validation"))
        train_seeds = sorted(set(training.panel.seeds) | set(upstream["train_seeds"]))
        val_seeds = sorted(set(validation.panel.seeds) | set(upstream["validation_seeds"]))
        if set(train_seeds) & set(val_seeds):
            raise ValueError("training and validation maps overlap")
        runs = {}
        for arm in ARMS:
            head, step, history = train(arm, prior, critic, training, validation, args.steps, args.batch_size, args.lr)
            path = args.output / f"{arm}.pt"
            torch.save(head.state_dict(), path)
            heads[arm] = head
            runs[arm] = {"checkpoint": checkpoint_identity(path), "update": step, "history": history}
        report = {"validation": evaluate(validation, heads, prior, hierarchy, encoder, critic),
                  "training": runs, "base": base_id, "train_seeds": train_seeds, "validation_seeds": val_seeds,
                  "settings": {"steps": args.steps, "lr": args.lr, "batch_size": args.batch_size}}
    report["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", report)
    result = report["test" if args.fitted else "validation"]
    print({"current": result["original"]["regret"], "expansion": result["expansion"]["regret"],
           **{arm: stats["regret"] for arm, stats in result["arms"].items()}}, flush=True)


if __name__ == "__main__":
    main()
