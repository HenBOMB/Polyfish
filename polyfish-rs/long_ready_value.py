"""CPU-only, paired readiness ablation on complete teacher games."""

import json
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from goal_executor_train import OUT, SCALE, Actor, V
from long_continuation_targets import digest, require, vector

ROOT = OUT / "long/continuation_targets"
SEED = 98701000
SETTINGS = {
    "epochs": 60,
    "lr": 0.015,
    "penalty": 0.02,
    "min_gain": 1e-5,
    "bootstrap": 20000,
    "seed": SEED,
}


def partition(seeds):
    maps = np.random.default_rng(SEED).permutation(sorted(seeds))
    require(len(maps) == len(set(maps)) == 72, "expected 72 distinct training maps")
    return sorted(maps[16:].tolist()), sorted(maps[:16].tolist())


def samples(path, split):
    require(digest(path) == split["output_sha256"], "prepared data checksum mismatch")
    rows = {}
    outcomes = {}
    games = {(seed, seat) for seed in split["seeds"] for seat in (1, 2)}
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            uid = tuple(row["id"])
            y = row["targets"]["value"]
            require(
                uid not in rows and uid[:2] in games and len(uid) == 4,
                "invalid root identity",
            )
            require(
                y in (-1, 0, 1, None) and outcomes.setdefault(uid[:2], y) == y,
                "inconsistent outcome",
            )
            x = row["input"]
            rows[uid] = (vector(x["state"], V) + vector(x["ready"], 16), y)
    require(
        len(rows) == split["counts"]["rows"] and outcomes.keys() == games,
        "missing roots",
    )
    observed = {uid: pair for uid, pair in rows.items() if pair[1] is not None}
    require(
        len(observed) == split["counts"]["observed_outcomes"], "outcome count mismatch"
    )
    return observed


def dataset(rows, seeds):
    seeds = set(seeds)
    ids = sorted(uid for uid in rows if uid[0] in seeds)
    turns = Counter(uid[:3] for uid in ids)
    games = Counter(turn[:2] for turn in turns)
    require(len(games) == len(seeds) * 2, "paired terminal outcomes required")
    require(all(0 <= u[3] < turns[u[:3]] for u in ids), "incomplete turn")
    weights = [1 / (len(games) * games[u[:2]] * turns[u[:3]]) for u in ids]
    return {
        "x": torch.tensor([rows[u][0] for u in ids], dtype=torch.float32),
        "y": torch.tensor([(rows[u][1] + 1) / 2 for u in ids], dtype=torch.float32),
        "w": torch.tensor(weights, dtype=torch.float64),
        "map_index": np.unique([u[0] for u in ids], return_inverse=True)[1],
        "counts": {
            "maps": len(seeds),
            "games": len(games),
            "turns": len(turns),
            "roots": len(ids),
        },
    }


def frozen_head():
    actor = Actor()
    actor.load_state_dict(
        torch.load(OUT / "actor.pt", map_location="cpu", weights_only=True)["model"]
    )
    offset = sum(
        layer.numel()
        for layer in (
            actor.first.weight,
            actor.first.bias,
            actor.code.weight,
            actor.out.weight,
            actor.out.bias,
        )
    )
    binary = np.fromfile(OUT / "actor.f32", dtype="<f4")
    require(
        np.array_equal(
            binary[offset : offset + V], actor.value.weight.detach().numpy()[0]
        ),
        "anchor mismatch",
    )
    return actor.value.requires_grad_(False)


class Residual(nn.Module):
    def __init__(self, base, fit, ready):
        super().__init__()
        self.anchor = base
        self.register_buffer("scale", torch.from_numpy(SCALE.copy()))
        mean = (fit["x"] * fit["w"][:, None]).sum(0)
        variance = ((fit["x"] - mean).square() * fit["w"][:, None]).sum(0)
        self.register_buffer("center", mean.float())
        self.register_buffer("spread", variance.sqrt().clamp_min(0.1).float())
        self.register_buffer("mask", torch.tensor([1.0] * V + [float(ready)] * 16))
        self.head = nn.Linear(V + 16, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        z = ((x - self.center) / self.spread).clamp(-5, 5) * self.mask
        return (self.anchor(x[:, :V] / self.scale) + self.head(z)).flatten()


def losses(logits, data):
    x, y = logits.double(), data["y"].double()
    return {
        "logloss": F.binary_cross_entropy_with_logits(x, y, reduction="none"),
        "brier": (x.sigmoid() - y).square(),
    }


@torch.no_grad()
def metrics(model, data):
    return {
        k: (v * data["w"]).sum().item()
        for k, v in losses(model(data["x"]), data).items()
    }


def fit_arm(name, base, fit, stop, folder, log, metadata):
    model = Residual(base, fit, name == "ready")
    opt = torch.optim.Adam(model.head.parameters(), lr=SETTINGS["lr"])
    best = float("inf")
    path = folder / f"{name}.pt"
    reason = "budget"
    for epoch in range(SETTINGS["epochs"] + 1):
        if epoch:
            opt.zero_grad()
            loss = losses(model(fit["x"]), fit)["logloss"].dot(fit["w"])
            objective = loss + SETTINGS["penalty"] * model.head.weight.square().sum()
            objective.backward()
            opt.step()
        else:
            frozen = base(fit["x"][:, :V] / model.scale).flatten()
            require(torch.equal(frozen, model(fit["x"])), "initial value mismatch")
        row = {
            "arm": name,
            "epoch": epoch,
            "fit": metrics(model, fit),
            "stop": metrics(model, stop),
        }
        print(json.dumps(row, allow_nan=False), file=log, flush=True)
        score = row["stop"]["logloss"]
        if best - score < SETTINGS["min_gain"]:
            reason = "regression" if score > best else "stall"
            break
        best = score
        selected = row
        torch.save(
            {"model": model.state_dict(), "selected": row, "metadata": metadata}, path
        )
    restored = Residual(base, fit, name == "ready")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored.load_state_dict(saved["model"])
    require(
        metrics(restored, stop) == selected["stop"] and saved["metadata"] == metadata,
        "reload mismatch",
    )
    return restored, {
        "selected": selected,
        "reason": reason,
        "last_epoch": epoch,
        "sha256": digest(path),
    }


def compare(values, draws):
    report = {}
    for left, right in (("state", "base"), ("ready", "base"), ("ready", "state")):
        row = {}
        for metric, scores in values[left].items():
            diff = scores - values[right][metric]
            low, high = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
            row[metric] = {
                "delta": float(diff.mean()),
                "ci95": [float(low), float(high)],
            }
        report[f"{left}_minus_{right}"] = row
    return report


@torch.no_grad()
def evaluate(base, models, data):
    logits = {"base": base(data["x"][:, :V] / torch.from_numpy(SCALE)).flatten()}
    logits.update({k: m(data["x"]) for k, m in models.items()})
    n = data["counts"]["maps"]
    values = {}
    for name, preds in logits.items():
        values[name] = {
            k: n * np.bincount(data["map_index"], weights=(v * data["w"]).numpy())
            for k, v in losses(preds, data).items()
        }
    draws = np.random.default_rng(SEED).integers(n, size=(SETTINGS["bootstrap"], n))
    return {
        "scores": {
            name: {k: float(v.mean()) for k, v in arm.items()}
            for name, arm in values.items()
        },
        "paired": compare(values, draws),
        "per_map": {
            name: {k: v.tolist() for k, v in arm.items()}
            for name, arm in values.items()
        },
    }


def run():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    source, folder = ROOT / "prepared", ROOT / "value"
    manifest = json.loads((source / "manifest.json").read_text())
    require(manifest["schema"] == 1, "unsupported manifest")
    require(
        manifest["teacher"]["model_sha256"]["actor.f32"] == digest(OUT / "actor.f32"),
        "wrong actor",
    )
    train, valid = (manifest["splits"][k] for k in ("train", "valid"))
    fit_seeds, stop_seeds = partition(train["seeds"])
    test_seeds = sorted(valid["seeds"])
    require(
        len(set(test_seeds)) == 24 and set(test_seeds).isdisjoint(train["seeds"]),
        "invalid held-out maps",
    )
    rows = samples(source / "train.jsonl", train)
    fit, stop = dataset(rows, fit_seeds), dataset(rows, stop_seeds)
    base = frozen_head()
    metadata = {
        "settings": SETTINGS,
        "fit": fit_seeds,
        "stop": stop_seeds,
        "held_out": test_seeds,
        "manifest_sha256": digest(source / "manifest.json"),
        "actor_sha256": digest(OUT / "actor.pt"),
        "weighting": "equal games, equal own turns within game, equal roots within turn",
        "selection": "first stop logloss increase or improvement below min_gain, retain previous epoch",
    }
    folder.mkdir(exist_ok=True)
    models, results = {}, {}
    with (folder / "fit.jsonl").open("x") as log:
        for name in ("state", "ready"):
            models[name], results[name] = fit_arm(
                name, base, fit, stop, folder, log, metadata
            )
    test = dataset(samples(source / "valid.jsonl", valid), test_seeds)
    report = dict(
        metadata=metadata,
        arms=results,
        counts={
            "fit": fit["counts"],
            "stop": stop["counts"],
            "held_out": test["counts"],
        },
        **evaluate(base, models, test),
    )
    with (folder / "report.json").open("x") as out:
        print(json.dumps(report, indent=2, allow_nan=False), file=out)
    print(
        json.dumps(
            {k: report[k] for k in ("counts", "arms", "scores", "paired")}, indent=2
        )
    )


if __name__ == "__main__":
    run()
