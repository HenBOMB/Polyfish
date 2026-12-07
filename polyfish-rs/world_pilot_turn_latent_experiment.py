"""Compare a learned whole-turn latent with the frozen strategic encoding."""

import argparse
import copy
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_bottom_up import ARM, Readout, load_checkpoint
from world_pilot_fast_experiment import SpatialRoutes, load_fast
from world_pilot_graph import BOARD
from world_pilot_graph_data import Corpus, stack
from world_pilot_graph_input import make_model
from world_pilot_sigreg import SlowObjective
from world_pilot_slow_eval import paired_interval


@dataclass
class Forks:
    keys: list
    before: torch.Tensor
    after: torch.Tensor
    goal: torch.Tensor
    context: torch.Tensor
    label: torch.Tensor
    root: torch.Tensor
    padded: torch.Tensor
    pairs: torch.Tensor

    @classmethod
    @torch.no_grad()
    def encode(cls, model, groups, device, *, endpoint="pre"):
        source, target, context = [], [], []
        rows = [row for group in groups for row in group]
        counts = torch.tensor([len(group) for group in groups])
        roots = torch.arange(len(groups)).repeat_interleave(counts)
        goals = torch.tensor([row["goal"] for row in rows])
        for i in range(0, len(groups), 64):
            batch = groups[i:i + 64]
            frames = stack([group[0]["states"][0] for group in batch], device)[0]
            h, z, _ = model.encode_packed(frames)
            source.append(z.cpu())
            mask = (roots >= i) & (roots < i + len(batch))
            context.append(model.local(h[(roots[mask] - i).to(device)], goals[mask, 1].to(device)).cpu())
        for i in range(0, len(rows), 64):
            frames = stack([row[endpoint] for row in rows[i:i + 64]], device)[0]
            target.append(model.encode_packed(frames)[1].cpu())
        labels = torch.tensor([row["result"] for row in rows], dtype=torch.float32)
        offsets = counts.cumsum(0) - counts
        columns = torch.arange(int(counts.max()))
        valid = columns < counts[:, None]
        padded = (offsets[:, None] + columns).masked_fill(~valid, 0)
        preferred = labels[padded, None] > labels[padded][:, None, :]
        pairs = preferred & valid[:, :, None] & valid[:, None, :]
        features = torch.cat((F.one_hot(goals[:, 0], 3), F.one_hot(goals[:, 1], BOARD + 1),
                              goals[:, 2:3] / 30), dim=1).float()
        keys = [(group[0]["seed"], group[0]["seat"], group[0]["root"]) for group in groups]
        return cls(keys, torch.cat(source), torch.cat(target), features, torch.cat(context),
                   labels, roots, padded, pairs)


class TurnModel(nn.Module):
    def __init__(self, data):
        super().__init__()
        width = data.after.shape[1]
        self.encoder = nn.Sequential(nn.Linear(width, 192), nn.GELU(), nn.Linear(192, width),
                                     nn.LayerNorm(width))
        self.value = nn.Sequential(nn.GELU(), nn.Linear(width, 1), nn.Flatten(0, -1))
        self.transition = nn.Sequential(
            nn.Linear(width + data.goal.shape[1] + data.context.shape[1], 192),
            nn.GELU(), nn.Linear(192, width))

    def exact(self, latent):
        return self.value(self.encoder(latent))

    def future(self, start, goals, context):
        return start + self.transition(torch.cat((start, goals, context), dim=1))


def ranking_loss(model, data, indices, roots):
    scores = model.exact(data.after[indices])
    inverse = torch.full((len(data.label),), -1, dtype=torch.long)
    inverse[indices] = torch.arange(len(indices))
    grouped = scores[inverse[data.padded[roots]]]
    gap = grouped[:, :, None] - grouped[:, None, :]
    mask = data.pairs[roots]
    per_root = (F.softplus(-gap) * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
    return F.mse_loss(scores.tanh(), data.label[indices]) + per_root.mean()


def measure(data, scores):
    rows = []
    scores = scores.detach().numpy()
    for i, (seed, seat, turn) in enumerate(data.keys):
        mask = data.root.numpy() == i
        labels = data.label.numpy()[mask]
        values = scores[mask]
        regret = (labels.max() - labels) / 2
        preferred = labels[:, None] > labels[None, :]
        gaps = (values[:, None] - values[None, :])[preferred]
        rows.append({"seed": seed, "seat": seat, "turn": turn, "rankable": bool(len(gaps)),
                     "regret": float(regret[values == values.max()].mean()),
                     "random": float(regret.mean()),
                     "pair_accuracy": float(((gaps > 0) + .5 * (gaps == 0)).mean()) if len(gaps) else None,
                     "labels": labels.tolist(), "scores": values.tolist()})
    return rows


def average(rows, key, *, by_map=False, distinct=False):
    maps = defaultdict(list)
    for row in rows:
        if (not distinct or row["rankable"]) and row[key] is not None:
            maps[row["seed"]].append(row[key])
    if not maps:
        raise ValueError(f"no scored roots for {key}")
    values = [np.mean(rows) for rows in maps.values()] if by_map else [
        value for rows in maps.values() for value in rows]
    return float(np.mean(values))


def batches(data, seed, updates):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(updates):
        roots = torch.randperm(len(data.keys), generator=generator)[:32]
        yield torch.nonzero(torch.isin(data.root, roots)).flatten(), roots


def fit_exact(model, train, valid, seed, updates, temporal):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    regularizer = SlowObjective(True, .1, seed, slices=32)
    history = []
    selected = None
    for step, (indices, roots) in enumerate(batches(train, seed, updates), 1):
        loss = ranking_loss(model, train, indices, roots)
        if temporal:
            start = model.encoder(train.before[train.root[indices]])
            actual = model.encoder(train.after[indices])
            predicted = model.future(start, train.goal[indices], train.context[indices])
            loss = loss + F.mse_loss(predicted, actual) + regularizer.penalty(start, actual)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == updates:
            with torch.no_grad():
                score = model.exact(valid.after)
                val = average(measure(valid, score), "regret", by_map=True)
            history.append({"step": step, "validation_map_regret": val, "loss": float(loss.detach())})
            if selected is None or val < selected["validation_map_regret"]:
                selected = {**history[-1], "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(selected.pop("state"))
    return {"selected": selected, "history": history}


def fit_forecast(model, initial, train, valid, seed, updates, temporal):
    model.requires_grad_(False)
    model.transition.load_state_dict(initial)
    model.transition.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.transition.parameters(), lr=.001)
    encode = model.encoder if temporal else nn.Identity()
    with torch.no_grad():
        before, after = encode(train.before), encode(train.after)
        val_before, val_after = encode(valid.before), encode(valid.after)
    best = float("inf")
    history = []
    for step, (indices, _) in enumerate(batches(train, seed, updates), 1):
        pred = model.future(before[train.root[indices]], train.goal[indices], train.context[indices])
        loss = F.mse_loss(pred, after[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == updates:
            with torch.no_grad():
                pred = model.future(val_before[valid.root], valid.goal, valid.context)
                error = float(F.mse_loss(pred, val_after))
            history.append({"step": step, "validation_mse": error})
            if error < best:
                best = error
                selected = {**history[-1], "state": copy.deepcopy(model.transition.state_dict())}
    model.transition.load_state_dict(selected.pop("state"))
    return {"selected": selected, "history": history}


@torch.no_grad()
def forecast(model, data, temporal):
    before = model.encoder(data.before) if temporal else data.before
    predicted = model.future(before[data.root], data.goal, data.context)
    return model.value(predicted) if temporal else model.exact(predicted)


def summarize(per_seed):
    rows = []
    for matched in zip(*per_seed, strict=True):
        seed, seat, turn = (matched[0][key] for key in ("seed", "seat", "turn"))
        row = dict(seed=seed, seat=seat, turn=turn, rankable=matched[0]["rankable"])
        for name in ("regret", "random", "pair_accuracy"):
            values = [item[name] for item in matched]
            row[name] = float(np.mean(values)) if values[0] is not None else None
        rows.append(row)
    return {"map_regret": average(rows, "regret", by_map=True), "root_regret": average(rows, "regret"),
            "distinct_root_regret": average(rows, "regret", distinct=True),
            "pair_accuracy": average(rows, "pair_accuracy"), "random_regret": average(rows, "random", by_map=True),
            "roots_data": rows, "per_seed": per_seed}


def signature(*modules):
    digest = hashlib.sha256()
    for module in modules:
        for name, value in module.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "split", "representation", "fast", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("updates must be positive")
    torch.set_num_threads(4)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    lower = make_model(ARM, "own").to(args.device).eval()
    readout, routes = Readout().to(args.device).eval(), SpatialRoutes().to(args.device).eval()
    load_checkpoint(args.representation, lower, readout, args.device)
    load_fast(args.fast, lower, readout, routes, args.device, allow_late_spatial=True)
    for module in (lower, readout, routes):
        module.requires_grad_(False)
    frozen = signature(lower, readout, routes)
    corpus = Corpus(sorted(args.panel.glob("*.jsonl.gz")), args.split)
    train, valid, test = [Forks.encode(lower, corpus.parts(part)[2], args.device)
                          for part in ("train", "validation", "test")]
    del corpus
    report = {"configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "panel_seconds": time.monotonic() - started,
              "splits": {name: {"maps": len({key[0] for key in data.keys}), "roots": len(data.keys),
                               "branches": len(data.label),
                               "distinct_roots": int(data.pairs.any(2).any(1).sum())}
                         for name, data in zip(("train", "validation", "test"), (train, valid, test))}}
    print(json.dumps({key: report[key] for key in ("panel_seconds", "splits")}), flush=True)
    arms = ("current", "learned")
    seeds = (48206, 72518, 90457)
    models, transitions, fits = {}, {}, {}
    for seed in seeds:
        torch.manual_seed(seed)
        initial = TurnModel(train)
        transitions[seed] = copy.deepcopy(initial.transition.state_dict())
        for arm in arms:
            model = copy.deepcopy(initial)
            fits[arm, seed] = fit_exact(model, train, valid, seed, args.updates, arm == "learned")
            models[arm, seed] = model
            print(json.dumps({"arm": arm, "seed": seed, **fits[arm, seed]["selected"]}), flush=True)
    report["exact_training"] = {name: [fits[name, seed] for seed in seeds] for name in arms}
    with torch.no_grad():
        for name, data in (("validation_exact", valid), ("test_exact", test)):
            report[name] = {arm: summarize([measure(data, models[arm, seed].exact(data.after))
                                           for seed in seeds]) for arm in arms}
    test_arms = report["test_exact"]
    report["exact_delta"] = paired_interval(test_arms["learned"], test_arms["current"], "regret")
    report["exact_distinct_delta"] = paired_interval(
        test_arms["learned"], test_arms["current"], "regret", distinct=True)
    report["forecast_gate_passed"] = report["exact_delta"]["map_mean_delta"] < 0
    print(json.dumps({"exact_delta": report["exact_delta"],
                      "forecast_gate_passed": report["forecast_gate_passed"]}), flush=True)
    if report["forecast_gate_passed"]:
        report["forecast_training"] = {arm: [
            fit_forecast(models[arm, seed], transitions[seed], train, valid, seed, args.updates, arm == "learned")
            for seed in seeds] for arm in arms}
        report["test_forecast"] = {arm: summarize([
            measure(test, forecast(models[arm, seed], test, arm == "learned")) for seed in seeds]) for arm in arms}
        future_arms = report["test_forecast"]
        report["forecast_delta"] = paired_interval(future_arms["learned"], future_arms["current"], "regret")
    if signature(lower, readout, routes) != frozen:
        raise RuntimeError("frozen lower model changed")
    report["frozen_sha256"] = frozen
    report["elapsed_seconds"] = time.monotonic() - started
    torch.save({arm: {seed: models[arm, seed].state_dict() for seed in seeds} for arm in arms},
               args.output / "turn_models.pt")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("elapsed_seconds", "frozen_sha256")}), flush=True)


if __name__ == "__main__":
    main()
