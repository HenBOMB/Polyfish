"""Resume the regional five-exchange head on matched training pools."""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch

from portfolio_hierarchy import Hierarchy, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from strategic_portfolio_targets import Dataset, FIELDS, load_split
from train_live_portfolio_critic import compare, report_scores
from train_strategic_portfolio_forecast import (
    REGIONAL_WIDTH,
    bounded,
    evaluate,
    exact_scores,
    gap_intervals,
    gap_stats,
    inputs,
    load_locked,
    pairs,
    panel,
    read_forecast,
    reference,
)
from world_pilot_portfolio_train import load_portfolio


def combine(old, extra):
    if set(old.seeds) & set(extra.seeds):
        raise ValueError("original and additional training maps overlap")
    return Dataset(
        old.seeds + extra.seeds, old.ids + extra.ids,
        torch.cat((old.contexts, extra.contexts)), torch.cat((old.start, extra.start)),
        torch.cat((old.opportunities, extra.opportunities)), torch.cat((old.orders, extra.orders)),
        np.concatenate((old.goals, extra.goals)), torch.cat((old.replies, extra.replies)),
        torch.cat((old.outcomes, extra.outcomes)), torch.cat((old.live, extra.live)),
        torch.cat((old.current, extra.current)),
    )


class ForecastBatch:
    def __init__(self, data, ref):
        self.data = data
        self.pair = pairs(data)
        self.ref = ref
        self.features = inputs(data, self.pair, ref, "shared_regions", slice(None))
        self.actual = data.replies.mean(1)
        self.gaps = self.pair.difference(self.actual)
        self.prior = ref.effects(self.pair)
        known = torch.tensor([name in ref.priors for name in self.pair.names]).reshape_as(self.pair.live)
        self.live = self.pair.live & known
        self.target_gap = (self.gaps - self.prior) / ref.gap_scale

    def forward(self, model, rows, *, include_goal_gap=True):
        features = tuple(feature[rows] for feature in self.features[:-2]) + self.features[-2:]
        raw, effect = model(*features)
        absolute_loss = (((raw - self.actual[rows]) / self.ref.scale).square() * self.ref.weights).mean()
        if not include_goal_gap:
            return raw, absolute_loss
        effect_by_pair = effect[torch.arange(len(raw))[:, None, None], self.pair.slots[rows]]
        relative = effect_by_pair[:, :, 0] - effect_by_pair[:, :, 1]
        live = self.live[rows]
        relative_loss = ((relative[live] - self.target_gap[rows][live]).square() * self.ref.weights).mean()
        return raw, 0.5 * absolute_loss + relative_loss


def critic_logits(critic, forecast, ref):
    return critic(forecast / ref.scale).squeeze(-1)


def score(critic, forecast, data, ref):
    value = critic_logits(critic, forecast, ref)
    return value[:, None].expand_as(data.outcomes)


@torch.no_grad()
def validate(model, valid, critic):
    raw, loss = valid.forward(model, slice(None))
    forecast = bounded(raw)
    gap = gap_stats(valid.pair.difference(forecast), valid.gaps, valid.prior, valid.live, valid.ref)
    rank = report_scores(score(critic, forecast, valid.data, valid.ref), panel(valid.data), from_logits=True)
    return {"regional_r2": gap["regional"]["r2"], "loss": float(loss), "rank": rank}


def fit(name, initial, train, valid, critic, args):
    started = time.monotonic()
    model = copy.deepcopy(initial).eval().requires_grad_(False)
    model.region.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.region.parameters(), lr=args.lr, weight_decay=0.08)
    rng = torch.Generator().manual_seed(941)
    checkpoint = args.output / f"{name}.pt"
    last_checkpoint = args.output / f"{name}_last.pt"
    history = []
    best = None
    all_rows = slice(None)
    with torch.no_grad():
        frozen_output = valid.forward(initial, all_rows)[0][..., REGIONAL_WIDTH:]
    for update in range(args.steps + 1):
        if update % 20 == 0 or update == args.steps:
            metrics = validate(model, valid, critic)
            with torch.no_grad():
                train_loss = float(train.forward(model, all_rows)[1])
                unchanged_output = valid.forward(model, all_rows)[0][..., REGIONAL_WIDTH:]
            if not torch.equal(frozen_output, unchanged_output):
                raise ValueError("a nonregional prediction changed")
            if not np.isfinite(train_loss) or not np.isfinite(metrics["loss"]):
                raise ValueError("the measured forecast loss is nonfinite")
            history.append({"update": update, "train_loss": train_loss, "validation": metrics})
            candidate = (metrics["regional_r2"], -metrics["rank"]["regret"])
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "sampler": rng.get_state(), "update": update}
            if best is None or candidate > best[0]:
                best = (candidate, update)
                torch.save(state, checkpoint)
            if update == args.steps:
                torch.save(state, last_checkpoint)
        if update == args.steps:
            break
        rows = torch.randint(len(train.data.seeds), (64,), generator=rng)
        _, loss = train.forward(model, rows)
        if not loss.isfinite():
            raise ValueError("the forecast loss became nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
    if any(not torch.equal(old, new) for old, new in zip(
            initial.base.state_dict().values(), model.base.state_dict().values(), strict=True)):
        raise ValueError("a frozen forecast tensor changed")
    result = {"roots": len(train.data.seeds), "maps": len(set(train.data.seeds)),
              "selected_update": best[1], "history": history, "checkpoint": checkpoint_identity(checkpoint),
              "last_checkpoint": checkpoint_identity(last_checkpoint), "seconds": time.monotonic() - started}
    print({"arm": name, "selected_update": best[1], "selected_regional_r2": best[0][0],
           "validation_regret": -best[0][1], "train_seconds": result["seconds"]}, flush=True)
    return model.requires_grad_(False), result


@torch.no_grad()
def paired_results(test, ref, heads, critic):
    batch = ForecastBatch(test, ref)
    forecasts = {name: read_forecast(head, test, batch.pair, ref, "shared_regions") for name, head in heads.items()}
    values = {name: score(critic, forecast, test, ref) for name, forecast in forecasts.items()}
    values["exact"] = exact_scores(critic(test.replies / ref.scale).squeeze(-1))
    choices = {name: value.mean(1).argmax(1) for name, value in values.items()}
    stats = {"exact_vs_original": compare(values["exact"], values["original"], panel(test))}
    for name, baseline in (("same_data", "original"), ("expanded_data", "original"), ("expanded_data", "same_data")):
        guess, prior = (batch.pair.difference(forecasts[key]) for key in (name, baseline))
        result = gap_stats(guess, batch.gaps, prior, batch.live, ref)["regional"]
        result["paired_95_interval"] = gap_intervals(
            guess, batch.gaps, prior, batch.live, test, ref, FIELDS["regional"],
        )
        stats[f"{name}_vs_{baseline}"] = {
            "regional_error_reduction": result,
            "ranking": compare(values[name], values[baseline], panel(test)),
            "different_choices": int((choices[name] != choices[baseline]).sum()),
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spatial-fit", "fitted", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("train", "extra-train", "validation", "test"):
        parser.add_argument(f"--{name}", type=Path, nargs=2, required=True)
    parser.add_argument("--seen-test", type=Path, action="append", default=[])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.0003)
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("training updates and learning rate must be positive")
    started = time.monotonic()
    torch.set_num_threads(4)
    meta = read_json(args.spatial_fit / "report.json")
    source_path = Path(meta["identities"]["checkpoint"]["path"])
    if checkpoint_identity(source_path) != meta["identities"]["checkpoint"]:
        raise ValueError("the original hierarchy changed")
    source = torch.load(source_path, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if checkpoint_identity(actor_path) != source["actor"]["base"] or checkpoint_identity(coarse_path) != source["state_encoder"]:
        raise ValueError("a frozen encoder changed")
    actor, params = load_portfolio(actor_path, "cpu")
    coarse = load_state_encoder(coarse_path)
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(source["state"])

    def load(split, paths):
        return load_split(split, paths, source, meta["ranker"], hierarchy, actor, coarse)

    old_train = load("train", args.train)
    extra_train = load("train", args.extra_train)
    expanded = combine(old_train, extra_train)
    validation = load("validation", args.validation)
    train_seeds = set(expanded.seeds) | set(source["train_seeds"])
    validation_seeds = set(validation.seeds) | set(source["validation_seeds"])
    if train_seeds & validation_seeds:
        raise ValueError("training and validation maps overlap")
    ref = reference(old_train, pairs(old_train))
    locked, previous, critic = load_locked(args.fitted, old_train, source_path)
    initial = previous["shared_regions"]
    valid = ForecastBatch(validation, ref)
    base = validate(initial, valid, critic)
    expected = locked["validation"]["forecasts"]["shared_regions"]
    if not np.isclose(base["regional_r2"], expected["goal_effect"]["regional"]["r2"], atol=1e-6) or not np.isclose(
            base["rank"]["regret"], expected["rank"]["regret"], atol=1e-6):
        raise ValueError("the original validation result failed to reproduce")

    args.output.mkdir(parents=True, exist_ok=False)
    print({"initial_validation": base, "original_train_roots": len(old_train.seeds),
           "extra_train_roots": len(extra_train.seeds)}, flush=True)
    heads = {"original": initial}
    results = {"original": locked["training"]["shared_regions"]["checkpoint"],
               "critic": locked["critic"]["checkpoint"], "starting_validation": base,
               "validation_roots": len(validation.seeds), "validation_maps": len(set(validation.seeds)),
               "steps": args.steps, "learning_rate": args.lr, "training": {}}
    for name, dataset in (("same_data", old_train), ("expanded_data", expanded)):
        heads[name], results["training"][name] = fit(name, initial, ForecastBatch(dataset, ref), valid, critic, args)
    log_json(args.output / "locked_validation.json", results)

    seen_test_seeds = {seed for meta_path in args.seen_test for seed in read_json(meta_path)["splits"]["test"]["seeds"]}
    used = train_seeds | validation_seeds | seen_test_seeds | set(params["train_seeds"]) | set(params.get("validation_seeds", ()))
    test = load("test", args.test)
    if set(test.seeds) & used:
        raise ValueError("test maps overlap a previously used split")
    results["test"] = evaluate(test, pairs(test), ref, heads, critic)
    results["test"]["paired_continuation"] = paired_results(test, ref, heads, critic)
    results["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", results)


if __name__ == "__main__":
    main()
