"""Learn branch legality from the Metal prefix features and observed engine continuations."""

import argparse
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from long_executor import RUN, SPLITS

OUT = RUN / "generator"
H = 16


def load(split, label):
    base, n = SPLITS[split]
    path = RUN / split / label
    meta = json.loads(path.with_suffix(".json").read_bytes())
    config = meta["config"]
    assert meta["base"] == base and meta["maps"] == n and config["refresh"] == 9 and config["envelope"]
    assert config.get("transitions", False) == (label in ("v2", "v3"))
    assert config.get("reach", False) == (label == "v3")
    assert config["teach"] == str(path.with_suffix(".bin")) and "generator" not in config
    assert [(g["seed"], g["seat"]) for g in meta["games"]] == [
        (s, p) for s in range(base, base + n) for p in (1, 2)
    ]
    raw = np.memmap(config["teach"], "<u8", mode="r")
    unique, count = np.unique(raw, return_counts=True)
    words = unique.astype(np.uint32)
    info = (unique >> 32).astype(np.int32)
    depth = info & 15
    label = (info >> 4) & 1
    group = info >> 5
    assert depth.min() == 1 and depth.max() == 9 and group.max() == 3
    assert (label[group == 3] == 1).all()
    assert ((words & 15) <= 10).all()
    return np.stack((words, depth, label, group, count), axis=1).astype(np.int64)


def encode(words):
    kinds = np.eye(16, dtype=np.float32)[words & 15]
    fields = ((words[:, None] >> np.arange(4, 32)) & 1).astype(np.float32)
    return torch.from_numpy(np.concatenate([kinds, fields], axis=1))


def dataset(rows):
    # Identical feature words give identical logits. Collapse them while retaining both label counts.
    words, _, labels, _groups, counts = rows[rows[:, 3] != 3].T
    ids, inv = np.unique(words, return_inverse=True)

    def bins(weight):
        return torch.from_numpy(np.bincount(inv, weight, minlength=len(ids))).float()

    neg = bins(counts * (1 - labels))
    pos = bins(counts * labels)
    return encode(ids), neg, pos


def bce(logit, neg, pos):
    return (F.softplus(logit) * neg + F.softplus(-logit) * pos).sum() / (pos + neg).sum()


def network():
    return nn.Sequential(nn.Linear(44, H), nn.ReLU(), nn.Linear(H, 1))


@torch.no_grad()
def table(model, threshold=0.5):
    first, _, last = model
    weights = first.weight.T
    indexes = torch.arange(256)
    bits = ((indexes[:, None] >> torch.arange(8)) & 1).float()
    tables = [weights[indexes & 15] + bits[:, 4:] @ weights[16:20] + first.bias]
    for off in (20, 28, 36):
        tables.append(bits @ weights[off : off + 8])
    bias = float(last.bias.item()) - math.log(threshold / (1.0 - threshold))
    return np.concatenate(
        [
            torch.cat(tables).numpy().ravel(),
            last.weight.numpy().ravel(),
            np.array([bias, 0.0, 0.0, 0.0], dtype=np.float32),
        ]
    ).astype("<f4")


def lookup(data, words):
    assert data.shape == (16404,)
    w = data[:16384].reshape(4, 256, H)
    hidden = sum(w[i, (words >> (8 * i)) & 255] for i in range(4))
    return np.maximum(hidden, 0) @ data[16384:16400] + data[16400]


def metrics(rows, selected):
    words, depth, y, group, count = rows.T
    predicted = (group != 3) & selected

    def score(sub):
        correct = int(count[sub & predicted & (y == 1)].sum())
        positive = int(count[sub & (y == 1)].sum())
        proposed = int(count[sub & predicted].sum())
        covered = int(count[sub & (y == 1) & (group != 3)].sum())
        return {
            "legal": positive,
            "represented": covered,
            "predicted": proposed,
            "true_positive": correct,
            "recall": correct / max(positive, 1),
            "precision": correct / max(proposed, 1),
            "ceiling": covered / max(positive, 1),
        }

    return {
        "all": score(depth > 0),
        "unlocks": score(group != 0),
        "extended": score(group >= 2),
        "root": score(group == 0),
        "by_depth": {i: score((depth == i) & (group != 0)) for i in range(1, 10)},
        "by_kind": {i: score(((words & 15) == i) & (group != 0)) for i in range(1, 11)},
    }


@torch.no_grad()
def evaluate(model, rows, threshold):
    words = rows[:, 0]
    logits = lookup(table(model, threshold), words)
    expected = model(encode(words)).flatten().numpy() - math.log(threshold / (1 - threshold))
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=5e-5)
    return metrics(rows, logits >= 0)


def errors(args):
    out = OUT / args.run
    config = json.loads((out / "training.json").read_text())
    rows = load("genval", config["data"])
    words, _, labels, groups, counts = rows.T
    logits = lookup(np.fromfile(out / "p50.f32", "<f4"), words)
    mistakes = (groups != 3) & ((logits >= 0) != labels)
    for subset in (groups == 0, groups != 0):
        bins, inv = np.unique(words, return_inverse=True)
        wrong = np.bincount(inv, mistakes * subset * counts, minlength=len(bins))
        for i in np.argsort(-wrong)[:8]:
            hit = (words == bins[i]) & subset
            f = [b for b in range(4, 32) if (bins[i] >> b) & 1]
            print(
                int(bins[i] & 15),
                f,
                int(counts[hit & (labels > 0)].sum()),
                int(counts[hit].sum()),
                round(float(logits[hit][0]), 3),
            )
        print()


def train(args):
    torch.manual_seed(1943)
    torch.set_num_threads(2)
    out = OUT / args.run
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    train_sets = ["genfit"] + (["genmore"] if args.more else [])
    reserved = set()
    for split in [
        *train_sets,
        "genval",
        "gentest",
        "hold",
        "final",
        "verify",
        "repeat",
        "catalog",
        "pruning",
        "genplay",
        "genprobe",
    ]:
        start, n = SPLITS[split]
        seeds = set(range(start, start + n))
        assert not reserved.intersection(seeds)
        reserved.update(seeds)
    train_rows = np.concatenate([load(s, args.data) for s in train_sets])
    val_rows = load("genval", args.data)
    x, neg, pos = dataset(train_rows)
    vx, vneg, vpos = dataset(val_rows)
    model = network()
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=True))
    print("data", len(x), len(vx), int(neg.sum() + pos.sum()), int(vneg.sum() + vpos.sum()), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    best = float("inf")
    for epoch in range(args.epochs + 1):
        if epoch:
            opt.zero_grad()
            logits = model(x).flatten()
            loss = bce(logits, neg, pos)
            loss.backward()
            opt.step()
        if epoch % 50 == 0 or epoch == args.epochs:
            with torch.no_grad():
                tr = float(bce(model(x).flatten(), neg, pos))
                vl = float(bce(model(vx).flatten(), vneg, vpos))
            val = evaluate(model, val_rows, 0.5)
            entry = {
                "epoch": epoch,
                "train_loss": tr,
                "val_loss": vl,
                "all": val["all"],
                "unlocks": val["unlocks"],
            }
            history.append(entry)
            if vl < best:
                torch.save(model.state_dict(), out / "best.pt")
                best = vl
                picked = epoch
            if epoch % 200 == 0 or epoch == args.epochs:
                print(
                    epoch,
                    round(tr, 6),
                    round(vl, 6),
                    round(val["unlocks"]["recall"], 5),
                    round(val["unlocks"]["precision"], 5),
                    flush=True,
                )
            if epoch - picked >= 300:
                break
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    reports = {}
    for pct in (25, 50, 65, 80, 90, 95, 99):
        threshold = pct / 100
        val = evaluate(model, val_rows, threshold)
        reports[pct] = val
        table(model, threshold).tofile(out / f"p{pct}.f32")
        print(
            pct, *(round(val[key][name], 5) for key in ("all", "unlocks") for name in ("recall", "precision"))
        )
    report = {
        "data": args.data,
        "splits": train_sets,
        "steps": args.epochs,
        "lr": args.lr,
        "resume": args.resume,
        "picked": picked,
        "history": history,
        "validation": reports,
    }
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def test(args):
    out = OUT / args.run
    config = json.loads((out / "training.json").read_text())
    rows = load("gentest", config["data"])
    model = network()
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    rep = evaluate(model, rows, args.test / 100)
    assert np.array_equal(table(model, args.test / 100), np.fromfile(out / f"p{args.test}.f32", "<f4"))
    x, neg, pos = dataset(rows)
    with torch.no_grad():
        rep["loss"] = float(bce(model(x).flatten(), neg, pos))
    print(rep["loss"], rep["all"], rep["unlocks"], rep["extended"])
    (out / f"test{args.test}.json").write_text(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--data", choices=("v1", "v2", "v3"), default="v1")
    p.add_argument("--epochs", type=int, default=1200)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--resume")
    p.add_argument("--more", action="store_true")
    p.add_argument("--test", type=int)
    p.add_argument("--errors", action="store_true")
    args = p.parse_args()
    if args.errors:
        errors(args)
    elif args.test:
        test(args)
    else:
        train(args)
