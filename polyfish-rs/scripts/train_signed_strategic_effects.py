"""Test a targeted goal-effect correction with matched exact and shuffled labels."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from continue_strategic_forecast import combine, score
from portfolio_hierarchy import Hierarchy, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from strategic_portfolio_targets import FIELDS, NAMES, load_split
from train_live_portfolio_critic import compare, report_scores
from train_strategic_portfolio_forecast import bounded, load_locked, pairs, panel, read_forecast, reference
from world_pilot_common import mlp
from world_pilot_portfolio_train import load_portfolio


TARGETS = FIELDS["economy"] + FIELDS["payoff"]
INDEX = torch.tensor([NAMES.index(name) for name in TARGETS])
UNTOUCHED = ~torch.isin(torch.arange(len(NAMES)), INDEX)
ARMS = ("gap_mse", "signed", "shuffled_board")


def shuffle_pairs(names, seeds, live):
    groups = defaultdict(list)
    maps = [seed for seed in seeds for _ in range(live.size(1))]
    eligible = live.flatten().tolist()
    for i, (name, include) in enumerate(zip(names, eligible, strict=True)):
        if include:
            groups[name].append(i)
    source = torch.arange(len(names))
    for entries in groups.values():
        ordered = sorted(entries, key=maps.__getitem__)
        shift = max(Counter(maps[i] for i in ordered).values())
        if 2 * shift > len(ordered):
            for i in ordered:
                eligible[i] = False
            continue
        swapped = ordered[shift:] + ordered[:shift]
        if any(maps[i] == maps[j] for i, j in zip(ordered, swapped, strict=True)):
            raise ValueError("a shuffled label used its original map")
        source[ordered] = torch.tensor(swapped)
    return source, torch.tensor(eligible).reshape_as(live)


class Correction(nn.Module):
    def __init__(self, feature_width):
        super().__init__()
        self.net = mlp(feature_width, 24, len(TARGETS))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        correction = self.net(features)
        return correction - correction.mean(dim=1, keepdim=True)


class Forks:
    def __init__(self, data, ref, base):
        self.data = data
        self.ref = ref
        self.pair = pairs(data)
        known = torch.tensor([key in ref.priors for key in self.pair.names]).reshape_as(self.pair.live)
        self.live = self.pair.live & known
        self.start = read_forecast(base, data, self.pair, ref, "shared_regions")
        self.scale = ref.gap_scale[INDEX]
        self.prior = ref.effects(self.pair)[..., INDEX] / self.scale
        gaps = [self.pair.difference(branch[..., INDEX]) / self.scale for branch in data.replies.unbind(1)]
        self.target = torch.stack(gaps, dim=-2)
        self.truth = self.target.mean(dim=-2)
        summary = torch.cat((data.start / ref.scale, data.opportunities / 5), dim=-1)
        self.features = torch.cat((data.contexts[..., -48:], summary[:, None].expand(-1, 3, -1), data.orders,
                                   self.start[..., INDEX] / ref.scale[INDEX]), dim=-1)

    def future(self, model, rows):
        raw = self.start[rows].clone()
        raw[..., INDEX] += model(self.features[rows]) * self.scale
        return raw

    def loss(self, model, rows, labels, live, use_sign):
        raw = self.future(model, rows)[..., INDEX] / self.scale
        batch, slots = torch.arange(len(raw))[:, None, None], self.pair.slots[rows]
        first, second = raw[batch, slots].unbind(2)
        guess = (first - second)[live[rows]]
        a, b = labels[rows][live[rows]].unbind(-2)
        error = (guess - (a + b) / 2).square()
        if not use_sign:
            return error.mean()
        agree, oppose = (a * b > 0), (a * b < 0)
        weights = 1 + agree.float() - 0.5 * oppose.float()
        signed = F.softplus(-a.sign() * guess)
        return ((weights * error).sum() + 0.2 * (signed * agree).sum()) / weights.sum()


@torch.no_grad()
def measure(model, forks, critic):
    future = bounded(forks.future(model, slice(None)))
    values = score(critic, future, forks.data, forks.ref)
    rank = report_scores(values, panel(forks.data), from_logits=True)
    estimate = forks.pair.difference(future[..., INDEX]) / forks.scale
    error, control = (estimate - forks.truth).square(), (forks.prior - forks.truth).square()
    a, b = forks.target.unbind(-2)
    by_field = {}
    for i, name in enumerate(TARGETS):
        agreed = forks.live & (a[..., i] * b[..., i] > 0)
        actual = forks.truth[..., i]
        correct = (actual.sign() == estimate[..., i].sign())[agreed]
        e, baseline = error[..., i][forks.live].sum(), control[..., i][forks.live].sum()
        by_field[name] = {"agreed_pairs": int(agreed.sum()),
                          "sign_accuracy": float(correct.float().mean()) if len(correct) else None,
                          "gap_r2": float(1 - e / baseline) if baseline > 0 else None}
    result = {"rank": rank, "field_metrics": by_field, "live_pairs": int(forks.live.sum()),
              "gap_mse": float(error[forks.live].mean()),
              "gap_r2": float(1 - error[forks.live].sum() / control[forks.live].sum())}
    return result, values


def fit(arm, initial, train, valid, critic, source, live, args):
    started = time.monotonic()
    model = Correction(train.features.size(-1)).eval()
    model.load_state_dict(initial)
    rng = torch.Generator().manual_seed(941)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.08)
    labels = train.target
    if arm == "shuffled_board":
        labels = labels.flatten(0, 1)[source].reshape_as(labels)
    use_sign = arm != "gap_mse"
    candidates = torch.where(live.any(dim=1))[0]
    best, best_forecast, history = None, None, []
    for update in range(args.steps + 1):
        if update % 20 == 0 or update == args.steps:
            metrics, _ = measure(model, valid, critic)
            with torch.no_grad():
                loss = train.loss(model, slice(None), labels, live, use_sign)
                val_loss = valid.loss(model, slice(None), valid.target, valid.live, use_sign)
            history.append({"update": update, "train_loss": float(loss), "val_loss": float(val_loss), **metrics})
            key = (metrics["rank"]["regret"], metrics["gap_mse"])
            if best is None or key < best[0]:
                best = (key, update, {name: weight.clone() for name, weight in model.state_dict().items()})
            if best_forecast is None or key[::-1] < best_forecast[0]:
                best_forecast = (key[::-1], update, {name: weight.clone() for name, weight in model.state_dict().items()})
        if update == args.steps:
            break
        rows = candidates[torch.randint(len(candidates), (64,), generator=rng)]
        loss = train.loss(model, rows, labels, live, use_sign)
        if not torch.isfinite(loss):
            raise ValueError(f"{arm} produced a nonfinite loss at update {update}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    models, selections = {}, {}
    for kind, selection in (("rank", best), ("forecast", best_forecast)):
        path = args.output / f"{arm}_{kind}.pt"
        _, update, state = selection
        torch.save({"model": state, "update": update, "fields": TARGETS}, path)
        selected = Correction(train.features.size(-1)).eval().requires_grad_(False)
        selected.load_state_dict(state)
        models[kind] = selected
        selections[kind] = {"update": update, "checkpoint": checkpoint_identity(path)}
    record = {"selections": selections, "history": history, "seconds": time.monotonic() - started}
    print({"arm": arm, "update": best[1], "validation_regret": best[0][0], "val_gap_mse": best[0][1]}, flush=True)
    return models, record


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
    if args.steps < 1 or args.lr <= 0:
        parser.error("training updates and learning rate must be positive")
    started = time.monotonic()
    torch.set_num_threads(4)
    meta = read_json(args.spatial_fit / "report.json")
    source_path = Path(meta["identities"]["checkpoint"]["path"])
    if checkpoint_identity(source_path) != meta["identities"]["checkpoint"]:
        raise ValueError("the fixed hierarchy changed")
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
    train_data = combine(old_train, load("train", args.extra_train))
    validation = load("validation", args.validation)
    train_seeds = set(train_data.seeds) | set(source["train_seeds"])
    val_seeds = set(validation.seeds) | set(source["validation_seeds"])
    if train_seeds & val_seeds:
        raise ValueError("training and validation maps overlap")
    ref = reference(old_train, pairs(old_train))
    locked, previous, critic = load_locked(args.fitted, old_train, source_path)
    base = previous["shared_regions"]
    train, valid = (Forks(dataset, ref, base) for dataset in (train_data, validation))
    torch.manual_seed(127)
    initial = Correction(train.features.size(-1)).eval().requires_grad_(False)
    if not torch.equal(bounded(valid.future(initial, slice(None))), valid.start):
        raise ValueError("the zero-initialized correction changed the starting forecast")
    indices, live = shuffle_pairs(train.pair.names, train_data.seeds, train.live)
    baseline, _ = measure(initial, valid, critic)
    report = {"fields": TARGETS, "steps": args.steps, "learning_rate": args.lr,
              "base": locked["training"]["shared_regions"]["checkpoint"], "critic": locked["critic"]["checkpoint"],
              "train": {"roots": len(train_data.seeds), "maps": len(set(train_data.seeds)), "pairs": int(live.sum())},
              "initial_validation": baseline, "training": {}}
    args.output.mkdir(parents=True, exist_ok=False)
    models = {"initial": initial}
    for arm in ARMS:
        selected, report["training"][arm] = fit(arm, initial.state_dict(), train, valid, critic, indices, live, args)
        models[arm] = selected["rank"]
        models[f"{arm}_forecast"] = selected["forecast"]
    log_json(args.output / "locked_validation.json", report)

    seen = {seed for path in args.seen_test for seed in read_json(path)["splits"]["test"]["seeds"]}
    used = train_seeds | val_seeds | seen | set(params["train_seeds"]) | set(params.get("validation_seeds", ()))
    test_data = load("test", args.test)
    if set(test_data.seeds) & used:
        raise ValueError("test seeds overlap earlier maps")
    test = Forks(test_data, ref, base)
    metrics, scores = {}, {}
    for arm, model in models.items():
        metrics[arm], scores[arm] = measure(model, test, critic)
        if not torch.equal(bounded(test.future(model, slice(None)))[..., UNTOUCHED], test.start[..., UNTOUCHED]):
            raise ValueError("a field outside the intervention changed")
    exact = test_data.replies.mean(1)
    oracle = test.start.clone()
    oracle[..., INDEX] = (test.start[..., INDEX].mean(1, keepdim=True)
                          + (exact - exact.mean(1, keepdim=True))[..., INDEX])
    for arm, future in (("exact_mean", exact), ("target_fields_oracle", bounded(oracle))):
        scores[arm] = score(critic, future, test_data, ref)
        metrics[arm] = {"rank": report_scores(scores[arm], panel(test_data), from_logits=True)}
    report["test"] = metrics
    report["paired"] = {f"{new}_vs_{old}": compare(scores[new], scores[old], panel(test_data)) for new, old in (
        ("signed", "initial"), ("signed", "gap_mse"), ("signed", "shuffled_board"), ("gap_mse", "initial"),
        ("shuffled_board", "initial"), ("exact_mean", "initial"), ("target_fields_oracle", "initial"),
    )}
    report["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", report)
    print({name: row["rank"]["regret"] for name, row in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()
