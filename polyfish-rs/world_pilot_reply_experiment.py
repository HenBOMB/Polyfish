"""Compare frozen-model forecasts before and after the opponent's reply."""

import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_turn_latent_experiment import (
    ARM, Corpus, Forks, Readout, SpatialRoutes, TurnModel, fit_exact,
    fit_forecast, load_checkpoint, load_fast, make_model, measure, signature, summarize,
)
from world_pilot_slow_eval import _pairwise_errors, paired_interval

SEEDS = (48206, 72518, 90457)
COUNTERS = ("stars", "income", "cities", "units")
SCALE = torch.tensor([30, 20, 10, 20])


@torch.no_grad()
def prediction(model, data):
    return model.future(data.before[data.root], data.goal, data.context)


def counter_readout(train, counters):
    features = torch.cat((train.after, torch.ones(len(train.after), 1)), 1).double()
    covariance = features.T @ features
    ridge = torch.eye(features.shape[1], dtype=features.dtype) * .01
    weights = torch.linalg.solve(covariance + ridge, features.T @ counters.double()).float()
    return lambda z: (z @ weights[:-1] + weights[-1]) * SCALE


def effects(data, pred, truth, *, no_reply=None):
    pred, truth = pred.detach().numpy(), truth.detach().numpy()
    if no_reply is not None:
        no_reply = no_reply.detach().numpy()
    errors = []
    for i in range(len(data.keys)):
        mask = data.root.numpy() == i
        n = int(mask.sum())
        a, b = np.triu_indices(n, 1)
        # Every alternative is substituted for each branch exactly once.
        shuffled = [np.roll(np.arange(n), shift) for shift in range(1, n)]
        row = list(_pairwise_errors(pred[mask], truth[mask], shuffled, a, b))
        if no_reply is not None:
            base, target = no_reply[mask], truth[mask]
            row.append(np.square((base[a] - base[b]) - (target[a] - target[b])).mean())
        errors.append(row)
    names = ("predicted", "zero_effect", "shuffled", "without_reply")
    return dict(zip(names, np.mean(errors, axis=0).tolist()))


def fit_horizon(data, counters, updates, *, seed, own_prediction=None, decode_counters=None):
    train, valid, test = data
    torch.manual_seed(seed)
    started = time.monotonic()
    model = TurnModel(train)
    initial = copy.deepcopy(model.transition.state_dict())
    critic = fit_exact(model, train, valid, seed, updates, temporal=False)
    forecast = fit_forecast(model, initial, train, valid, seed, updates, temporal=False)
    with torch.no_grad():
        initial_state = test.before[test.root]
        predicted = prediction(model, test)
        read = decode_counters if decode_counters is not None else counter_readout(train, counters[0])
        pred_counters, true_counters = read(predicted), counters[-1] * SCALE
        latent_effect = effects(test, predicted, test.after, no_reply=own_prediction)
        counter_effect = effects(test, pred_counters, true_counters,
                                 no_reply=read(own_prediction) if own_prediction is not None else None)
        exact_rows = measure(test, model.exact(test.after))
        forecast_rows = measure(test, model.exact(predicted))
        return model, predicted, {
            "critic": critic, "forecast": forecast, "training_seconds": time.monotonic() - started,
            "latent_effect": latent_effect, "counter_effect": counter_effect,
            "counter_mae": dict(zip(COUNTERS, (pred_counters - true_counters).abs().mean(0).tolist())),
            "latent_mse": float(F.mse_loss(predicted, test.after)),
            "persistence_mse": float(F.mse_loss(initial_state, test.after)),
            "exact_rows": exact_rows, "forecast_rows": forecast_rows,
        }


class TurnCodec(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 192), nn.GELU(), nn.Linear(192, 128), nn.Tanh())
        self.decode = nn.Sequential(nn.Linear(128, 192), nn.GELU(), nn.Linear(192, width + 4))


def fit_codec(data, counters, updates):
    """Pretrain on exact observed states, independently of goals and outcomes."""
    torch.manual_seed(48206)
    model = TurnCodec(data[0].after.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    train, valid = data[:2]
    width = train.after.shape[1]
    generator = torch.Generator().manual_seed(72518)
    starts = torch.cat((train.before, train.after))
    labels = torch.cat(counters[0])
    valid_starts = torch.cat((valid.before, valid.after))
    valid_labels = torch.cat(counters[1])
    best = float("inf")
    for step in range(1, updates + 1):
        indices = torch.randint(len(starts), (128,), generator=generator)
        z = starts[indices]
        pred = model.decode(model.encode(z))
        loss = F.mse_loss(pred[:, :width], z) + 3 * F.mse_loss(pred[:, width:], labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == updates:
            with torch.no_grad():
                pred = model.decode(model.encode(valid_starts))
                metric = float(F.mse_loss(pred[:, :width], valid_starts)
                               + 3 * F.mse_loss(pred[:, width:], valid_labels))
            if metric < best:
                best, chosen, weights = metric, step, copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        abstract = [replace(f, before=model.encode(f.before), after=model.encode(f.after)) for f in data]
        pred = model.decode(abstract[-1].after)
        counter_error = (pred[:, width:] - counters[-1][1]).abs().mean(0) * SCALE
        report = {"step": chosen, "validation_loss": best,
                  "latent_reconstruction_mse": float(F.mse_loss(pred[:, :width], data[-1].after)),
                  "exact_counter_mae": dict(zip(COUNTERS, counter_error.tolist()))}
    return model, abstract, report


def summarize_fits(runs):
    fields = ("latent_effect", "counter_effect", "counter_mae")
    return {**{key: {name: float(np.mean([run[key][name] for run in runs])) for name in runs[0][key]}
               for key in fields},
            **{key: float(np.mean([run[key] for run in runs]))
               for key in ("latent_mse", "persistence_mse", "training_seconds")},
            "exact": summarize([row["exact_rows"] for row in runs]),
            "predicted": summarize([row["forecast_rows"] for row in runs]),
            "fits": [{k: v for k, v in row.items() if not k.endswith("_rows")} for row in runs]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "split", "representation", "fast", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=600)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("updates must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    started = time.monotonic()
    model = make_model(ARM, "own").to(device).eval().requires_grad_(False)
    readout, routes = Readout().to(device), SpatialRoutes().to(device)
    load_checkpoint(args.representation, model, readout, device)
    load_fast(args.fast, model, readout, routes, device, allow_late_spatial=True)
    frozen = signature(model, readout, routes)
    corpus = Corpus(sorted(args.panel.glob("*.jsonl.gz")), args.split)
    groups = [corpus.parts(part)[2] for part in ("train", "validation", "test")]
    datasets = {endpoint: [Forks.encode(model, rows, device, endpoint=endpoint) for rows in groups]
                for endpoint in ("pre", "reply")}
    counters = {endpoint: [
        torch.from_numpy(np.stack([row[endpoint][1] for root in roots for row in root]))
        for roots in groups] for endpoint in datasets}
    source_counters = [torch.from_numpy(np.stack([root[0]["states"][0][1] for root in roots]))
                       for roots in groups]
    report = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "device": device, "frozen_fingerprint": frozen, "seeds": SEEDS,
              "counts": [{"roots": len(d.keys), "branches": len(d.label),
                          "maps": len({key[0] for key in d.keys})} for d in datasets["pre"]],
              "cache_seconds": time.monotonic() - started}
    print(json.dumps(report), flush=True)
    del corpus, groups
    weights = {}
    results = {"pre": [], "reply": []}
    for seed in SEEDS:
        own, own_forecast, a = fit_horizon(datasets["pre"], counters["pre"], args.updates, seed=seed)
        reply, _, b = fit_horizon(datasets["reply"], counters["reply"], args.updates, seed=seed,
                                  own_prediction=own_forecast)
        weights[seed] = {"pre": own.state_dict(), "reply": reply.state_dict()}
        results["pre"].append(a)
        results["reply"].append(b)
        print(json.dumps({"seed": seed, "pre_effect": a["latent_effect"],
                          "reply_effect": b["latent_effect"]}), flush=True)
    report.update({name: summarize_fits(runs) for name, runs in results.items()})
    report["reply_vs_pre"] = paired_interval(report["reply"]["predicted"], report["pre"]["predicted"], "regret")
    post = report["reply"]["predicted"]
    chance = {"roots_data": [{**row, "regret": row["random"]} for row in post["roots_data"]]}
    report["reply_vs_random"] = paired_interval(post, chance, "regret")
    report["reply_effect_passes"] = all(
        report["reply"][measure]["predicted"] < report["reply"][measure][control]
        for measure in ("latent_effect", "counter_effect") for control in ("zero_effect", "shuffled"))
    if not report["reply_effect_passes"] or report["reply_vs_random"]["ci95"][1] >= 0:
        codec, data, staged = fit_codec(datasets["reply"], list(zip(source_counters, counters["reply"])),
                                        args.updates)
        frozen_codec = signature(codec)
        def decode_counters(z):
            return codec.decode(z)[:, -len(COUNTERS):] * SCALE

        trained, _, fit = fit_horizon(data, counters["reply"], args.updates, seed=SEEDS[0],
                                      decode_counters=decode_counters)
        if signature(codec) != frozen_codec:
            raise RuntimeError("staged turn codec changed during goal conditioning")
        weights["staged"] = {"codec": codec.state_dict(), "reply": trained.state_dict()}
        report["staged"] = {"reconstruction": staged, **summarize_fits([fit])}
        report["staged"]["vs_matched_reply"] = paired_interval(
            report["staged"]["predicted"], {"roots_data": results["reply"][0]["forecast_rows"]}, "regret")
    if signature(model, readout, routes) != frozen:
        raise RuntimeError("frozen fast stack changed")
    report["elapsed_seconds"] = time.monotonic() - started
    torch.save(weights, args.output / "forecast_models.pt")
    (args.output / "reply_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"reply_vs_pre": report["reply_vs_pre"], "reply_vs_random": report["reply_vs_random"],
                      "staged": "staged" in report, "seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
