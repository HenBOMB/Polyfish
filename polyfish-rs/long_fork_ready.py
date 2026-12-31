"""CPU-only readiness ablation with separate fit and held-out evaluation."""

import argparse
import json
from pathlib import Path

import torch

from long_continuation_targets import digest, require
from long_ready_value import SETTINGS, Residual, dataset, evaluate, fit_arm, frozen_head


def load(paths):
    rows = {}
    source = {}
    for path in paths:
        path = Path(path)
        shard = torch.load(path, map_location="cpu", weights_only=True)
        ids, x, y = shard["ids"], shard["x"], shard["y"]
        require(
            ids.ndim == 2
            and ids.shape[1] == 4
            and x.shape == (len(ids), 28)
            and y.shape == (len(ids),),
            "invalid readiness tensor shapes",
        )
        require(
            not ids.is_floating_point()
            and torch.isfinite(x).all().item()
            and torch.isfinite(y).all().item()
            and torch.isin(y, torch.tensor([-1.0, 0.0, 1.0])).all().item(),
            "invalid readiness data",
        )
        for uid, features, outcome in zip(ids.tolist(), x.tolist(), y.tolist()):
            uid = tuple(uid)
            require(uid not in rows and uid[1] in (1, 2), "duplicate or invalid root")
            rows[uid] = (features, outcome)
        source[str(path)] = digest(path)
    seeds = sorted({uid[0] for uid in rows})
    require(seeds, "empty data")
    outcomes = {}
    for uid, (_, outcome) in rows.items():
        require(
            outcomes.setdefault(uid[:2], outcome) == outcome,
            "inconsistent game outcome",
        )
    return dataset(rows, seeds), seeds, source


def fit(train, valid, output):
    torch.set_num_threads(1)
    torch.manual_seed(SETTINGS["seed"])
    output = Path(output)
    require(not output.exists(), "output exists")
    fit_data, fit_seeds, fit_source = load(train)
    stop, stop_seeds, stop_source = load(valid)
    require(set(fit_seeds).isdisjoint(stop_seeds), "train/validation map overlap")
    base = frozen_head()
    metadata = {
        "settings": SETTINGS,
        "fit": fit_seeds,
        "stop": stop_seeds,
        "fit_sources": fit_source,
        "stop_sources": stop_source,
        "weighting": "equal games, equal turns within game, equal roots within turn",
    }
    output.mkdir(parents=True)
    results = {}
    with (output / "fit.jsonl").open("x") as log:
        for name in ("state", "ready"):
            _, results[name] = fit_arm(
                name, base, fit_data, stop, output, log, metadata
            )
    with (output / "manifest.json").open("x") as out:
        json.dump(
            {
                "metadata": metadata,
                "arms": results,
                "fit_counts": fit_data["counts"],
                "valid_counts": stop["counts"],
            },
            out,
            indent=2,
            allow_nan=False,
        )
    return results


def score(paths, folder, output):
    torch.set_num_threads(1)
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    data, seeds, source = load(paths)
    metadata = manifest["metadata"]
    require(
        set(seeds).isdisjoint(metadata["fit"])
        and set(seeds).isdisjoint(metadata["stop"]),
        "held-out map overlap",
    )
    base = frozen_head()
    models = {}
    for name in ("state", "ready"):
        path = folder / f"{name}.pt"
        require(
            digest(path) == manifest["arms"][name]["sha256"], "model checksum mismatch"
        )
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(saved["metadata"] == metadata, "model metadata mismatch")
        model = Residual(base, data, name == "ready")
        model.load_state_dict(saved["model"])
        models[name] = model
    result = {
        "seeds": seeds,
        "sources": source,
        "counts": data["counts"],
        **evaluate(base, models, data),
    }
    with Path(output).open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--valid", nargs="+", required=True)
    p.add_argument("--output", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "fit":
        print(json.dumps(fit(args.train, args.valid, args.output), indent=2))
    else:
        result = score(args.data, args.model, args.output)
        print(
            json.dumps({k: result[k] for k in ("counts", "scores", "paired")}, indent=2)
        )


if __name__ == "__main__":
    main()
