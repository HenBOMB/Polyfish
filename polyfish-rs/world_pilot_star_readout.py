"""Train a dedicated star readout on frozen Polyfish embeddings."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from world_pilot_fast_experiment import (
    ARM, Panel, Readout, SpatialRoutes, batches, load_checkpoint, load_fast, load_part,
    make_model, predict, split_seeds, stack,
)
from world_pilot_graph_train import checked_loss_value
from world_pilot_star_head import STAR_SCALE, StarReadout


@torch.no_grad()
def cache_training(model, roots, device):
    started = time.monotonic()
    xs, ys = [], []
    source = (frame for root in roots for frame in (root.before, *root.after))
    while frames := tuple(itertools.islice(source, 96)):
        x, economy, _ = stack(frames, device)
        _, z, _ = model.encode_packed(x)
        xs.append(z)
        ys.append((economy[:, 0] * STAR_SCALE).round())
    if not xs:
        raise ValueError("empty training corpus")
    x, y = torch.cat(xs), torch.cat(ys)
    print(json.dumps({"cached_rows": len(y), "seconds": time.monotonic() - started,
                      "max_balance": y.max().item()}), flush=True)
    return x, y


@torch.no_grad()
def cache_eval(model, routes, args, seeds):
    panel = Panel(model, load_part(args.forks, seeds), args.device, paired=True)
    futures = []
    for ids in batches(torch.arange(len(panel.codes), device=args.device), 96):
        owner = panel.owners[ids]
        _, z = predict(model, routes, panel.start[0][owner], panel.start[1][owner], panel.codes[ids])
        futures.append(z)
    return {"counts": panel.count(), "map_seeds": panel.seeds[panel.groups],
            "start": (panel.start[1], (panel.before.economy[:, 0] * STAR_SCALE).round()),
            "exact": (panel.end[1], (panel.after.economy[:, 0] * STAR_SCALE).round()),
            "forecast": (torch.cat(futures), (panel.after.economy[:, 0] * STAR_SCALE).round())}


@torch.no_grad()
def measure(readout, panel):
    out = {}
    for field in ("start", "exact", "forecast"):
        z, goal = panel[field]
        estimate = readout(z)
        rounded = estimate.round().clamp_min(0)
        out[field] = {"mae": (estimate - goal).abs().mean().item(),
                      "rounded_mae": (rounded - goal).abs().mean().item(),
                      "rounded_accuracy": (rounded == goal).float().mean().item(),
                      "max_balance": int(goal.max().item())}
    return out


def intervals(readout, baseline, panel):
    rng = np.random.default_rng(14812)
    seeds = panel["map_seeds"]
    maps = np.unique(seeds)
    groups = [np.flatnonzero(seeds == seed) for seed in maps]
    indices = rng.integers(0, len(maps), size=(2000, len(maps)))
    counts = np.array([len(g) for g in groups])[indices].sum(1)
    out = {}
    with torch.no_grad():
        for field in ("exact", "forecast"):
            z, actual = panel[field]
            candidate = (readout(z) - actual).abs()
            old = (baseline(z) - actual).abs()
            for key, values in (("mae", candidate), ("delta_vs_warm", candidate - old)):
                rows = values.cpu().numpy()
                sums = np.array([rows[g].sum() for g in groups])
                out[f"{field}_{key}"] = np.quantile(sums[indices].sum(1) / counts, [.025, .975]).tolist()
    return out


def fit(args, warm, original, fresh, validation, max_stars, kind, expanded):
    torch.manual_seed(34561)
    head = StarReadout(warm, max_stars, kind).to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=.000015)
    generator = torch.Generator().manual_seed(58017)
    history = []
    best = float("inf")
    selected = None
    started = time.monotonic()
    for step in range(1, args.updates + 1):
        old_rows = args.batch // 4 if expanded else args.batch
        ids = torch.randint(len(original[1]), (old_rows,), generator=generator).to(args.device)
        z, target = original[0][ids], original[1][ids]
        if expanded:
            extra = torch.randint(len(fresh[1]), (args.batch - old_rows,), generator=generator).to(args.device)
            z = torch.cat((z, fresh[0][extra]))
            target = torch.cat((target, fresh[1][extra]))
        loss = head.loss(z, target)
        train_loss = checked_loss_value(loss, step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % args.eval_every and step != args.updates:
            continue
        report = measure(head, validation)
        summary = {"updates": step, "validation": report, "seconds": time.monotonic() - started,
                   "train_loss": train_loss}
        history.append(summary)
        if report["exact"]["mae"] < best:
            best = report["exact"]["mae"]
            selected = {"updates": step, "state": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
        print(json.dumps({"kind": kind, "expanded": expanded, **summary}), flush=True)
    head.load_state_dict(selected["state"])
    name = f"{kind}_{'expanded' if expanded else 'original'}"
    torch.save({"schema": "polyfish-star-readout-v1", "kind": kind, "max_stars": max_stars,
                **selected}, args.output / f"{name}.pt")
    return name, head, {"selected_updates": selected["updates"], "history": history}


def directory_seeds(path):
    return sorted(int(p.name.split(".", 1)[0]) for p in path.glob("*.jsonl.gz"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--forks", type=Path, required=True)
    p.add_argument("--fresh-forks", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--representation", type=Path, required=True)
    p.add_argument("--fast", type=Path, required=True)
    p.add_argument("--warm-economy", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=2400)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    if min(args.updates, args.eval_every) < 1 or args.batch < 4:
        p.error("update and check intervals must be positive and batch must be at least four")
    args.output.mkdir(parents=True, exist_ok=False)
    seeds = split_seeds(args.split)
    fresh_seeds = directory_seeds(args.fresh_forks)
    if not fresh_seeds or set(fresh_seeds) & set(itertools.chain.from_iterable(seeds.values())):
        raise ValueError("fresh maps must be nonempty and disjoint from the original split")
    model, readout = make_model(ARM, "own").to(args.device).eval(), Readout().to(args.device).eval()
    load_checkpoint(args.representation, model, readout, args.device)
    routes = SpatialRoutes().to(args.device).eval()
    load_fast(args.fast, model, readout, routes, args.device)
    warm = model.economy_decoder
    initial = torch.load(args.warm_economy, weights_only=True, map_location=args.device)
    warm.load_state_dict(initial["state"])

    started = time.monotonic()
    original = cache_training(model, load_part(args.forks, seeds["train"]), args.device)
    fresh = cache_training(model, load_part(args.fresh_forks, fresh_seeds), args.device)
    max_stars = max(128, int(max(original[1].max().item(), fresh[1].max().item())))
    validation = cache_eval(model, routes, args, seeds["validation"])

    def baseline(z):
        return warm(z)[:, 0] * STAR_SCALE

    arms = {}
    for kind, expanded in itertools.product(("regression", "discrete"), (False, True)):
        name, head, log = fit(args, warm, original, fresh, validation, max_stars, kind, expanded)
        arms[name] = head, log
    winner = min(arms, key=lambda name: measure(arms[name][0], validation)["exact"]["mae"])
    test = cache_eval(model, routes, args, seeds["test"])
    result = {"original_training_states": len(original[1]), "fresh_training_states": len(fresh[1]),
              "fresh_maps": len(fresh_seeds), "validation": validation["counts"], "test": test["counts"],
              "selected": winner, "warm_test": measure(baseline, test), "seconds": time.monotonic() - started,
              "arms": {name: {**log, "test": measure(head, test), "intervals_95": intervals(head, baseline, test)}
                       for name, (head, log) in arms.items()}}
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"selected": winner, "test": result["arms"][winner]["test"],
                      "intervals_95": result["arms"][winner]["intervals_95"]}), flush=True)


if __name__ == "__main__":
    main()
