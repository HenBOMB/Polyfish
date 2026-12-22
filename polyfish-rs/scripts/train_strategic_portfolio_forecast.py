"""Fit interpretable five-exchange forecasts and validate their effect on goal choice."""

import argparse
import copy
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from portfolio_hierarchy import Hierarchy, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from strategic_portfolio_targets import BINARY, FIELDS, NAMES, TECH, load_split
from train_live_portfolio_critic import compare, report_scores
from world_pilot_common import mlp
from world_pilot_portfolio_train import load_portfolio

ARMS = ("board_and_goal", "with_orders")
WIDTH = len(NAMES)
REGIONAL_WIDTH = len(FIELDS["regional"])
PROBABILITY = torch.tensor([name in (*BINARY, "near_contact_fraction") for name in NAMES])


@dataclass(frozen=True)
class Pairs:
    slots: torch.Tensor
    names: tuple[tuple[str, str], ...]
    live: torch.Tensor

    def difference(self, values):
        indices = self.slots.unsqueeze(-1).expand(-1, -1, -1, values.size(-1))
        ordered = values[:, None].expand(-1, self.slots.size(1), -1, -1).gather(2, indices)
        return ordered[:, :, 0] - ordered[:, :, 1]

    def per_goal(self, effects):
        result = effects.new_zeros(effects.shape)
        for side, sign in ((0, 1), (1, -1)):
            index = self.slots[..., side, None].expand_as(effects)
            result.scatter_add_(1, index, effects * sign)
        return result / result.size(1)


def pairs(data):
    pair = torch.triu_indices(3, 3, 1).T
    slots = pair.unsqueeze(0).repeat(len(data.goals), 1, 1)
    entries = data.goals[:, pair.numpy()]
    reverse = torch.from_numpy(entries[..., 0] > entries[..., 1])
    slots[reverse] = slots[reverse].flip(1)
    tags = np.take_along_axis(data.goals[:, None, :], slots.numpy(), axis=-1)
    live = data.live.all(1)[:, None].expand(-1, 3, -1).gather(2, slots).all(2)
    return Pairs(slots, tuple(map(tuple, tags.reshape(-1, 2).tolist())), live)


@dataclass(frozen=True)
class TrainingReference:
    priors: dict
    shift: torch.Tensor
    scale: torch.Tensor
    gap_scale: torch.Tensor
    weights: torch.Tensor

    def effects(self, pair):
        zero = self.shift.new_zeros(WIDTH)
        return torch.stack([self.priors.get(name, zero) for name in pair.names]).reshape(len(pair.slots), 3, WIDTH)


def reference(data, pair):
    actual = data.replies.mean(1)
    effects = pair.difference(actual)
    grouped = defaultdict(list)
    for i, name in enumerate(pair.names):
        if pair.live.flatten()[i]:
            grouped[name].append(effects.flatten(0, 1)[i])
    scale = actual.flatten(0, 1).std(dim=0).clamp_min(0.20)
    gap = effects[pair.live].square().mean(0).sqrt().clamp_min(0.20 * scale)
    field_weights = torch.cat([torch.full((len(group),), 1 / len(group)) for group in FIELDS.values()])
    return TrainingReference({key: torch.stack(value).mean(0) for key, value in grouped.items()},
                             (actual - data.start[:, None]).mean(dim=(0, 1)), scale, gap, field_weights)


def bounded(values):
    nonnegative = values.clamp_min(0)
    return torch.where(PROBABILITY, nonnegative.clamp_max(1), nonnegative)


class Forecast(nn.Module):
    def __init__(self, base_width, context_width, opportunities, order_width):
        super().__init__()
        self.board = mlp(base_width + WIDTH + opportunities, 64, WIDTH)
        self.effect = mlp(context_width + WIDTH + opportunities + order_width, 32, WIDTH)
        for trunk in (self.board, self.effect):
            nn.init.zeros_(trunk[-1].weight)
            nn.init.zeros_(trunk[-1].bias)

    def forward(self, context, board, opportunities, orders, anchor, scale, gap_scale):
        base = context[:, 0, :context.size(-1) - 48]
        shared = torch.cat((board / scale, opportunities / 5), dim=-1)
        offset = self.board(torch.cat((base, shared), dim=-1))
        features = torch.cat((context, shared[:, None].expand(-1, context.size(1), -1), orders), dim=-1)
        effect = self.effect(features)
        effect = effect - effect.mean(dim=1, keepdim=True)
        return anchor + offset[:, None] * scale + effect * gap_scale, effect


class RegionalForecast(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = copy.deepcopy(base).requires_grad_(False)
        self.region = mlp(4 + 3 + 6 + 48, 24, 4)
        nn.init.zeros_(self.region[-1].weight)
        nn.init.zeros_(self.region[-1].bias)

    def forward(self, context, board, opportunities, orders, anchor, scale, gap_scale):
        prediction, effect = self.base(context, board, opportunities, orders, anchor, scale, gap_scale)
        batch, goals = context.shape[:2]
        regions = board[:, :REGIONAL_WIDTH].reshape(batch, 4, 4) / scale[:REGIONAL_WIDTH].reshape(4, 4)
        root = torch.cat((regions, opportunities.reshape(batch, 4, 3) / 5), dim=-1)
        local_orders = orders.reshape(batch, goals, 5, 6)[..., :4, :]
        goal = context[..., -48:].unsqueeze(2).expand(-1, -1, 4, -1)
        features = torch.cat((root[:, None].expand(-1, goals, -1, -1), local_orders, goal), dim=-1)
        change = self.region(features).flatten(2)
        change = change - change.mean(dim=1, keepdim=True)
        change = F.pad(change, (0, WIDTH - REGIONAL_WIDTH))
        return prediction + change * gap_scale, effect + change


def inputs(data, pair, ref, arm, rows):
    orders = data.orders[rows]
    if arm == "board_and_goal":
        orders = torch.zeros_like(orders)
    budget = data.start[:, None] + ref.shift + pair.per_goal(ref.effects(pair))
    return data.contexts[rows], data.start[rows], data.opportunities[rows], orders, budget[rows], ref.scale, ref.gap_scale


def gap_stats(predicted, actual, prior, mask, ref):
    errors = ((predicted - actual) / ref.gap_scale).square()[mask]
    controls = ((prior - actual) / ref.gap_scale).square()[mask]
    report, offset = {}, 0
    for group, fields in FIELDS.items():
        end = offset + len(fields)
        e, baseline = errors[:, offset:end].sum(), controls[:, offset:end].sum()
        report[group] = {"r2": float(1 - e / baseline) if baseline > 0 else None,
                         "different_labels": int((actual[mask, offset:end] != 0).sum())}
        offset = end
    total = (controls * ref.weights).sum()
    report["all"] = {"r2": float(1 - (errors * ref.weights).sum() / total)}
    return report


def read_forecast(model, data, pair, ref, arm):
    raw, _ = model(*inputs(data, pair, ref, arm, slice(None)))
    return bounded(raw)


def new_forecast(train):
    return Forecast(train.contexts.size(-1) - 48, train.contexts.size(-1),
                    train.opportunities.size(-1), train.orders.size(-1))


@torch.no_grad()
def gap_validation(model, data, pair, ref, arm, group):
    truth = pair.difference(data.replies.mean(1))
    forecast = read_forecast(model, data, pair, ref, arm)
    known = torch.tensor([key in ref.priors for key in pair.names]).reshape_as(pair.live)
    metrics = gap_stats(pair.difference(forecast), truth, ref.effects(pair), pair.live & known, ref)
    return metrics[group]["r2"]


def train_forecast(train, valid, train_pair, valid_pair, ref, arm, steps, base=None):
    torch.manual_seed(127)
    if base is None:
        model = new_forecast(train)
    else:
        model = RegionalForecast(base)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0006, weight_decay=0.08)
    rng = torch.Generator().manual_seed(941)
    true = train.replies.mean(1)
    target_gap = (train_pair.difference(true) - ref.effects(train_pair)) / ref.gap_scale
    best, history = None, []
    for step in range(steps + 1):
        if step % 20 == 0 or step == steps:
            quality = gap_validation(model, valid, valid_pair, ref, arm, "all" if base is None else "regional")
            history.append({"update": step, "validation_gap_r2": quality,
                            "train_loss": float(loss.detach()) if step else None})
            if best is None or quality > best[0]:
                best = (quality, step, copy.deepcopy(model.state_dict()))
        if step == steps:
            break
        rows = torch.randint(len(train.seeds), (64,), generator=rng)
        forecast, effect = model(*inputs(train, train_pair, ref, arm, rows))
        chosen = train_pair.slots[rows]
        local = torch.arange(len(rows))[:, None, None]
        effect_by_pair = effect[local, chosen]
        residual = effect_by_pair[:, :, 0] - effect_by_pair[:, :, 1]
        live = train_pair.live[rows]
        absolute = (((forecast - true[rows]) / ref.scale).square() * ref.weights).mean()
        relative = ((residual[live] - target_gap[rows][live]).square() * ref.weights).mean()
        loss = 0.5 * absolute + relative
        if not loss.isfinite():
            raise ValueError("the forecast loss became nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.load_state_dict(best[2])
    return model.eval().requires_grad_(False), best[1], history


def panel(data):
    return SimpleNamespace(seeds=data.seeds, targets=data.outcomes, live_shortlist=data.live)


def expected_regret(logits, outcomes):
    """Compare sibling goals only, keeping each board and reply policy separate."""
    if logits.shape != outcomes.shape:
        raise ValueError("each goal needs its own matching outcome")
    costs = outcomes.amax(dim=-1, keepdim=True) - outcomes
    return (logits.softmax(dim=-1) * costs).sum(dim=-1).mean()


def exact_scores(logits):
    # The historical two-opponent benchmark averages per-opponent probabilities.
    return logits if logits.size(1) == 1 else logits.sigmoid()


def train_critic(train, valid, ref, steps, *, hidden=32, seed=251, control_loss=None, selection_key=None,
                 model_factory=None):
    torch.manual_seed(seed)
    model = mlp(train.replies.size(-1), hidden, 1) if model_factory is None else model_factory()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    train_inputs = train.replies / ref.scale
    valid_inputs = valid.replies / ref.scale
    best, history = None, []
    for i in range(steps + 1):
        logits = model(train_inputs).squeeze(-1)
        train_regret = expected_regret(logits, train.outcomes)
        loss = train_regret if control_loss is None else control_loss(logits, train)
        if not loss.isfinite():
            raise ValueError("nonfinite strategic critic loss")
        if i % 20 == 0 or i == steps:
            with torch.no_grad():
                values = model(valid_inputs).squeeze(-1)
                stats = report_scores(exact_scores(values), panel(valid), from_logits=values.size(1) == 1)
                stats["expected_regret"] = float(expected_regret(values, valid.outcomes))
                stats["loss"] = stats["expected_regret"] if control_loss is None else float(control_loss(values, valid))
            history.append({"update": i, "train_loss": float(loss.detach()),
                            "train_expected_regret": float(train_regret.detach()), "validation": stats})
            candidate = (stats["regret"], stats["expected_regret"]) if selection_key is None else selection_key(stats)
            if best is None or candidate < best[0]:
                best = (candidate, i, copy.deepcopy(model.state_dict()))
        if i == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.load_state_dict(best[2])
    return model.eval().requires_grad_(False), best[1], history


def board_swap(data, pair, gaps):
    by_name = defaultdict(list)
    for i, key in enumerate(pair.names):
        by_name[key].append(i)
    rng = np.random.default_rng(625)
    seed = np.repeat(data.seeds, 3)
    source = np.arange(len(pair.names))
    for rows in by_name.values():
        ids = np.asarray(rows)
        for i in ids:
            matches = ids[seed[i] != seed[ids]]
            if len(matches):
                source[i] = rng.choice(matches)
    return gaps.flatten(0, 1)[source].reshape_as(gaps), torch.from_numpy(source != np.arange(len(source))).reshape_as(pair.live)


def gap_intervals(predicted, actual, prior, mask, data, ref, fields=None):
    err = ((predicted - actual) / ref.gap_scale).square()
    baseline = ((prior - actual) / ref.gap_scale).square()
    weights = ref.weights * mask.unsqueeze(-1)
    if fields is not None:
        weights = weights * torch.tensor([name in fields for name in NAMES])
    numerator = ((baseline - err) * weights).sum(dim=(1, 2)).numpy()
    denominator = (baseline * weights).sum(dim=(1, 2)).numpy()
    _, seeds = np.unique(data.seeds, return_inverse=True)
    a = np.bincount(seeds, weights=numerator)
    b = np.bincount(seeds, weights=denominator)
    rng = np.random.default_rng(346)
    sample = rng.integers(len(a), size=(5000, len(a)))
    numer, denom = a[sample].sum(1), b[sample].sum(1)
    return np.quantile(numer[denom > 0] / denom[denom > 0], (0.025, 0.975)).tolist()


def examples(data, forecasts):
    proposed = data.outcomes.mean(1)
    notes = []
    for kind in ("expansion", "technology"):
        candidates = []
        for root, goals in enumerate(data.goals):
            if "normal" not in goals or not data.live[root].all():
                continue
            normal = goals.tolist().index("normal")
            for other, goal in enumerate(goals):
                margin = float(proposed[root, other] - proposed[root, normal])
                fits = (goal == "expand") if kind == "expansion" else (goal.startswith("tech:"))
                if fits and margin > 0:
                    candidates.append((margin, root, other, normal))
        if not candidates:
            continue
        _, root, other, normal = max(candidates, key=lambda x: (x[0], -x[1]))
        note = {"id": data.ids[root], "goals": data.goals[root, [other, normal]].tolist(),
                "game_score": proposed[root, [other, normal]].tolist(), "facts": {}}
        actual = data.replies[root].mean(0)
        names = ["income", "confirmed_villages_captured_near_capital", "units_near_enemy_city", "observed_enemy_city_siege"]
        if kind == "expansion":
            regional = [f"{area}_explored" for area in ("north", "east", "south", "west")]
            names.insert(0, max(regional, key=lambda name: abs(float(actual[other, NAMES.index(name)] - actual[normal, NAMES.index(name)]))))
        else:
            target = int(data.goals[root, other].split(":")[1])
            names.insert(0, next(name for name, code in TECH.items() if code == target))
        for name in names:
            index = NAMES.index(name)
            note["facts"][name] = {
                "exact": actual[[other, normal], index].tolist(),
                "forecast": {key: values[root, [other, normal], index].tolist() for key, values in forecasts.items()},
            }
        notes.append(note)
    return notes


@torch.no_grad()
def evaluate(data, pair, ref, heads, critic):
    previous = data.current[:, None].expand_as(data.outcomes)
    expansion = torch.from_numpy((data.goals == "expand").astype(np.float32))[:, None].expand_as(data.outcomes)
    exact = exact_scores(critic(data.replies / ref.scale).squeeze(-1))
    true = data.replies.mean(1)
    exact_mean = critic(true / ref.scale).squeeze(-1)[:, None].expand_as(data.outcomes)
    prior = ref.effects(pair)
    expected = bounded(data.start[:, None] + ref.shift + pair.per_goal(prior))
    truth = pair.difference(true)
    mask = pair.live & torch.tensor([key in ref.priors for key in pair.names]).reshape_as(pair.live)
    guesses = {"root_and_pair_average": expected}
    for name, head in heads.items():
        guesses[name] = read_forecast(head, data, pair, ref, name)
    stats = {"roots": len(data.seeds), "maps": len(set(data.seeds)), "jointly_live_pairs": int(mask.sum()),
             "controls": {"original": report_scores(previous, panel(data)), "expansion": report_scores(expansion, panel(data)),
                          "exact": report_scores(exact, panel(data), from_logits=exact.size(1) == 1),
                          "exact_vs_original": compare(exact, previous, panel(data)),
                          "exact_mean": report_scores(exact_mean, panel(data), from_logits=True)},
             "forecasts": {}}
    for name, forecast in guesses.items():
        gap = pair.difference(forecast)
        swapped, different = board_swap(data, pair, gap)
        score = critic(forecast / ref.scale).squeeze(-1)[:, None].expand_as(data.outcomes)
        stats["forecasts"][name] = {
            "absolute_mae": dict(zip(NAMES, (forecast - true).abs().mean(dim=(0, 1)).tolist(), strict=True)),
            "goal_effect": gap_stats(gap, truth, prior, mask, ref),
            "goal_effect_paired_95_interval": gap_intervals(gap, truth, prior, mask, data, ref),
            "family_paired_95_intervals": {group: gap_intervals(gap, truth, prior, mask, data, ref, fields)
                                           for group, fields in FIELDS.items()},
            "matched_where_swap_available": gap_stats(gap, truth, prior, mask & different, ref),
            "boards_swapped": gap_stats(swapped, truth, prior, mask & different, ref),
            "versus_swapped_family_intervals": {group: gap_intervals(gap, truth, swapped, mask & different, data, ref, fields)
                                                for group, fields in FIELDS.items()},
            "rank": report_scores(score, panel(data), from_logits=True), "versus_original": compare(score, previous, panel(data)),
            "versus_expansion": compare(score, expansion, panel(data)),
        }
    stats["truth"] = {"means": dict(zip(NAMES, true.mean(dim=(0, 1)).tolist(), strict=True)),
                      "within_root_pairs_supported_by_training": int(mask.sum())}
    stats["examples"] = examples(data, guesses)
    return stats


def load_locked(path, train, source_path):
    report = read_json(path / "locked_validation.json")
    if report["original"] != checkpoint_identity(source_path) or tuple(report["fields"]) != NAMES:
        raise ValueError("the locked forecast uses a different original model or target layout")
    heads = {}
    for arm, training in report["training"].items():
        checkpoint = path / f"{arm}.pt"
        if training["checkpoint"] != checkpoint_identity(checkpoint):
            raise ValueError(f"{arm} weights changed after validation selection")
        model = RegionalForecast(heads["with_orders"]) if arm == "shared_regions" else new_forecast(train)
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        heads[arm] = model.eval().requires_grad_(False)
    critic_path = path / "critic.pt"
    if report["critic"]["checkpoint"] != checkpoint_identity(critic_path):
        raise ValueError("the critic changed after validation selection")
    critic = mlp(WIDTH, 32, 1)
    critic.load_state_dict(torch.load(critic_path, weights_only=True, map_location="cpu"))
    return report, heads, critic.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spatial-fit", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}", nargs=2, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--regional-steps", type=int, default=0,
                        help="continue the selected order-aware fit with weights shared across regions")
    parser.add_argument("--fitted", type=Path, help="evaluate an existing validation-locked fit")
    args = parser.parse_args()
    if args.steps < 1 or args.regional_steps < 0:
        parser.error("training updates must be positive and regional updates nonnegative")
    started = time.monotonic()
    torch.set_num_threads(4)
    meta = read_json(args.spatial_fit / "report.json")
    source_path = Path(meta["identities"]["checkpoint"]["path"])
    if checkpoint_identity(source_path) != meta["identities"]["checkpoint"]:
        raise ValueError("the original hierarchy changed")
    source = torch.load(source_path, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("a frozen encoder changed")
    actor, params = load_portfolio(actor_path, "cpu")
    coarse = load_state_encoder(coarse_path)
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(source["state"])
    train, valid = (load_split(split, getattr(args, split), source, meta["ranker"], hierarchy, actor, coarse)
                    for split in ("train", "validation"))
    train_seeds = set(train.seeds) | set(source["train_seeds"])
    val_seeds = set(valid.seeds) | set(source["validation_seeds"])
    if train_seeds & val_seeds:
        raise ValueError("training and validation maps overlap")
    train_pair, valid_pair = pairs(train), pairs(valid)
    ref = reference(train, train_pair)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.fitted:
        report, heads, critic = load_locked(args.fitted, train, source_path)
        report["fitted"] = str(args.fitted)
    else:
        heads, history = {}, {}
        requests = [(arm, args.steps) for arm in ARMS]
        if args.regional_steps:
            requests.append(("shared_regions", args.regional_steps))
        for arm, updates in requests:
            base = heads["with_orders"] if arm == "shared_regions" else None
            head, step, curve = train_forecast(train, valid, train_pair, valid_pair, ref, arm, updates, base=base)
            path = args.output / f"{arm}.pt"
            torch.save(head.state_dict(), path)
            heads[arm] = head
            history[arm] = {"selected_update": step, "history": curve, "checkpoint": checkpoint_identity(path)}
        critic, step, curve = train_critic(train, valid, ref, steps=240)
        critic_path = args.output / "critic.pt"
        torch.save(critic.state_dict(), critic_path)
        report = {"original": checkpoint_identity(source_path), "fields": NAMES, "steps": args.steps,
                  "regional_steps": args.regional_steps,
                  "training": history, "critic": {"objective": "expected_regret", "selected_update": step,
                                                 "history": curve, "checkpoint": checkpoint_identity(critic_path)},
                  "validation": evaluate(valid, valid_pair, ref, heads, critic)}
        log_json(args.output / "locked_validation.json", report)
    test = load_split("test", args.test, source, meta["ranker"], hierarchy, actor, coarse)
    used = train_seeds | val_seeds | set(params["train_seeds"]) | set(params.get("validation_seeds", ()))
    if set(test.seeds) & used:
        raise ValueError("test maps must be disjoint")
    report["test"] = evaluate(test, pairs(test), ref, heads, critic)
    report["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", report)
    print({"test": {name: (arm["goal_effect"]["all"]["r2"], arm["rank"]["regret"])
                    for name, arm in report["test"]["forecasts"].items()},
           "controls": {name: entry["regret"] for name, entry in report["test"]["controls"].items() if "regret" in entry}},
          flush=True)


if __name__ == "__main__":
    main()
