"""Calibrate strength changes from recursive forecasts, with games held out by seed."""

import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import load_seed_file
from .executor import RUN


def read_rows(split):
    path = RUN / split / "base_panel.jsonl"
    assert path.with_suffix(".json").exists()
    with path.open() as fp:
        for line in fp:
            row = json.loads(line)
            if "packed" in row:
                yield row


def cache(split):
    file = RUN / split / "latent.pt"
    if file.exists():
        return torch.load(file, weights_only=True)
    from .spatial import Spatial

    s = Spatial()
    start = time.perf_counter()
    pending = []
    values = []
    y = []
    lengths = []
    seeds = []

    def flush():
        values.append(s.features(pending).cpu())
        pending.clear()

    for r in read_rows(split):
        pending.append(r)
        lengths.append(r["tie"])
        seeds.append(r["id"][0])
        for a in r["lines"][: r["tie"]]:
            exact = a["real"]
            valid = exact["used"] == len(a["path"]) and exact["key"] == a["key"]
            y.append(
                [
                    a["n"],
                    a["base"],
                    a["score"],
                    exact["prefix"] if exact["prefix"] is not None else float("nan"),
                    exact["value"] if valid else float("nan"),
                ]
            )
        if len(pending) >= 64:
            flush()
    if pending:
        flush()
    x = torch.cat(values)
    assert x.isfinite().all() and len(x) == len(y)
    data = {
        "x": x,
        "y": torch.tensor(y),
        "lengths": torch.tensor(lengths),
        "seeds": torch.tensor(seeds),
        "steps": dict(s.steps),
        "kinds": dict(s.kinds),
    }
    torch.save(data, file)
    print(split, x.shape, len(lengths), dict(s.steps), dict(s.kinds), time.perf_counter() - start, flush=True)
    return data


def prepare(data):
    n, old, score, truth, exact = data["y"].T
    groups = torch.repeat_interleave(torch.arange(len(data["lengths"])), data["lengths"])
    roots = torch.cumsum(data["lengths"], 0) - data["lengths"]
    eligible = torch.isfinite(exact) & torch.isfinite(truth)
    valid = torch.isfinite(truth) & (n > 0)
    return dict(
        data,
        groups=groups,
        roots=roots,
        valid=valid,
        n=n,
        score=score,
        old=old,
        truth=truth,
        exact=exact,
        eligible=eligible,
    )


def stats(data, pred):
    n, targets, ok = data["n"], data["truth"], data["valid"]
    result = {}
    for name, mask in [("all", ok), ("multi", ok & (n >= 2)), ("deep", ok & (n >= 5))]:
        result[name] = [int(mask.sum()), float((pred[mask] - targets[mask]).abs().mean())]
    scores = data["score"] + pred - data["old"]
    # Only judge within a common true and predicted goal tier, with legal, complete replays.
    best = []
    regret = []
    unique = []
    for i, k in zip(data["roots"].tolist(), data["lengths"].tolist(), strict=True):
        group = slice(i, i + k)
        valid = data["eligible"][group]
        if valid.sum() < 2:
            continue
        values = data["exact"][group][valid]
        if values.max() - values.min() < 1.0e-5:
            continue
        s = scores[group][valid]
        gap = float(values.max() - values[s.argmax()])
        best.append(gap < 1.0e-5)
        regret.append(gap)
        unique.append(float(values.max() - values.min()))
    result.update(
        decisive=len(best),
        best=float(np.mean(best)),
        regret=float(np.mean(regret)),
        spread=float(np.mean(unique)),
    )
    return result


def regressor(width):
    return nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))


def features(data, scale):
    return (data["x"] / scale).clamp(-8, 8)


def train():
    torch.set_num_threads(4)
    torch.manual_seed(4043)
    train, valid = [prepare(cache(s)) for s in ("panel", "hold")]
    fitting, selection = (set(panel["seeds"].tolist()) for panel in (train, valid))
    if fitting & selection:
        raise ValueError("ranking panels share training and validation seeds")
    if (fitting | selection) & load_seed_file():
        raise ValueError("ranking panels contain reserved evaluation seeds")
    scale = train["x"].square().mean(0).sqrt().clamp_min(0.002)
    x, v = features(train, scale), features(valid, scale)
    net = regressor(len(scale))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.005)
    ids = torch.where(train["valid"])[0]
    print("compact", stats(valid, valid["old"]), flush=True)
    if not len(ids) or not valid["valid"].any():
        raise ValueError("each panel needs a scored, nonempty prefix")
    best = float("inf")
    saved = -1
    with (RUN / "readout.jsonl").open("x") as log:
        for epoch in range(25):
            if epoch == 10:
                opt.param_groups[0]["lr"] = 0.0005
            fit = []
            for idx in ids[torch.randperm(len(ids))].split(512):
                # Compare changes to another prediction from the same observation.
                g = train["groups"][idx]
                j = train["roots"][g] + (torch.rand(len(g)) * train["lengths"][g]).long()
                j = torch.where(train["valid"][j], j, idx)
                a, b = (net(x[part]).flatten() for part in (idx, j))
                ya, yb = (train["truth"][part] for part in (idx, j))
                loss = F.smooth_l1_loss(a, ya, beta=0.03) + F.smooth_l1_loss(a - b, ya - yb, beta=0.03)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                fit.append(loss.item())
            with torch.no_grad():
                guess = net(v).flatten() * (valid["n"] > 0)
                val = stats(valid, guess)
                err = float(
                    F.smooth_l1_loss(guess[valid["valid"]], valid["truth"][valid["valid"]], beta=0.03)
                )
            row = {"epoch": epoch, "train": float(np.mean(fit)), "valid": err, "metrics": val}
            print(json.dumps(row), file=log, flush=True)
            print(epoch, row["train"], err, val["all"][1], val["best"], val["regret"], flush=True)
            objective = val["regret"] + 0.1 * err
            if objective < best - 0.00001:
                saved = epoch
                best = objective
                torch.save(
                    {
                        "scale": scale,
                        "model": net.state_dict(),
                        "row": row,
                        "source": "long1",
                        "split": "panel",
                    },
                    RUN / "readout.pt",
                )
            elif epoch - saved >= 5:
                break
    if saved < 0:
        raise ValueError("validation needs distinct complete replays under at least one root")
    print("selected", saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", choices=("panel", "hold"), help="only encode this panel")
    args = parser.parse_args()
    if args.cache:
        cache(args.cache)
    else:
        train()
