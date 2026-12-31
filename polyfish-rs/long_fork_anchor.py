"""Anchor policy updates to the previous student on complete legal sets."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from goal_executor_train import OUT, export
from long_continuation_targets import digest, prepare, require, roots
from long_fork_policy import actor_load, batch, evaluate, frozen_hash, merge


def cache(shard, actor_path, output):
    torch.set_num_threads(2)
    shard, output = Path(shard), Path(output)
    require(not output.exists(), "output exists")
    teacher, panel = shard / "teacher.json", shard / "follow.jsonl"
    data = json.loads(teacher.read_text())
    cfg, usage = data["config"], data["usage"]
    require(
        cfg["kind"] == "metal"
        and cfg["burst"] == 1
        and cfg["full_strategist"]
        and cfg["might"]
        and cfg["rerank"]
        and usage["source"] == "long1"
        and usage["device"] == "mps",
        "invalid teacher",
    )
    require(
        data["sha256"]["actor.f32"] == digest(OUT / "actor.f32"),
        "teacher actor mismatch",
    )
    if (shard / "replay.json").exists():
        replay = json.loads((shard / "replay.json").read_text())
        require(
            replay["source_sha256"] == digest(teacher)
            and replay["panel_sha256"] == digest(panel),
            "replay mismatch",
        )
    else:
        replay = None
    remaining, seeds = roots(data["games"])
    actor = actor_load(actor_path)
    require(
        frozen_hash(actor) == frozen_hash(actor_load(OUT / "actor.pt")),
        "actor mismatch",
    )
    features, options, starts, lengths, ids, counts = [], [], [], [], [], Counter()
    with panel.open() as f:
        for raw in f:
            row = json.loads(raw)
            uid = tuple(row["id"])
            require(uid in remaining, "duplicate or unmatched root")
            plan, outcome = remaining.pop(uid)
            inp = prepare(row, plan, outcome, counts)["input"]
            starts.append(len(features))
            lengths.append(len(inp["legal"]))
            ids.append(uid)
            features.extend(inp["features"])
            options.extend(a[3] for a in inp["legal"])
    require(not remaining and features, "incomplete or empty panel")
    if replay:
        require(
            counts["rows"] == replay["rows"]
            and counts["rows"] - counts["not_rerank_eligible"] == replay["ranked"],
            "replay counts mismatch",
        )
    x, op = (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(options, dtype=torch.long),
    )
    require(
        torch.isfinite(x).all().item()
        and (op >= 0).all().item()
        and (op < actor.code.num_embeddings).all().item(),
        "invalid legal input",
    )
    with torch.no_grad():
        hidden = torch.cat(
            [
                F.relu(actor.first(xx) + actor.code(oo))
                for xx, oo in zip(x.split(8192), op.split(8192))
            ]
        )
    payload = {
        "schema": 1,
        "ids": torch.tensor(ids, dtype=torch.long),
        "hidden": hidden,
        "start": torch.tensor(starts),
        "length": torch.tensor(lengths),
        "seeds": sorted(seeds),
        "frozen_hash": frozen_hash(actor),
        "teacher": {
            "model_sha256": data["sha256"],
            "binary_sha256": data["binary_sha256"],
        },
        "panel_sha256": digest(panel),
        "teacher_sha256": digest(teacher),
        "counts": dict(counts),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        torch.save(payload, f)


def load(paths, actor):
    result = []
    seeds = set()
    teacher = None
    hashes = set()
    for path in paths:
        c = torch.load(path, map_location="cpu", weights_only=True)
        require(
            c["schema"] == 1 and c["frozen_hash"] == frozen_hash(actor),
            "anchor cache mismatch",
        )
        require(
            not seeds.intersection(c["seeds"]) and c["panel_sha256"] not in hashes,
            "overlapping anchor shards",
        )
        require(teacher is None or teacher == c["teacher"], "anchor teacher mismatch")
        seeds.update(c["seeds"])
        hashes.add(c["panel_sha256"])
        teacher = c["teacher"]
        result.append(c)
    require(result, "empty anchor split")
    starts = []
    offset = 0
    for c in result:
        starts.append(c["start"] + offset)
        offset += len(c["hidden"])
    return {
        "ids": torch.cat([c["ids"] for c in result]),
        "start": torch.cat(starts),
        "length": torch.cat([c["length"] for c in result]),
        "hidden": torch.cat([c["hidden"] for c in result]),
        "seeds": seeds,
        "teacher": teacher,
        "hashes": hashes,
    }


def terms(data, ids, reference, weight):
    col = torch.arange(int(data["length"][ids].max()))
    mask = col[None, :] < data["length"][ids, None]
    ix = (data["start"][ids, None] + col).masked_fill(~mask, 0)
    h = data["hidden"][ix]
    old = (h @ reference).masked_fill(~mask, -1e9)
    new = (h @ weight).masked_fill(~mask, -1e9)
    logp = F.log_softmax(old, dim=1)
    logq = F.log_softmax(new, dim=1)
    p = logp.exp()
    q = logq.exp()
    return (
        (p * (logp - logq)).sum(1),
        (p - q).abs().sum(1) * 0.5,
        (old.argmax(1) != new.argmax(1)).float(),
    )


def drift(data, reference, weight):
    totals = {}
    with torch.no_grad():
        for ids in torch.arange(len(data["ids"])).split(512):
            values = torch.stack(terms(data, ids, reference, weight), 1)
            seeds = data["ids"][ids, 0]
            for seed in seeds.unique().tolist():
                v = values[seeds == seed]
                prev, n = totals.get(seed, (torch.zeros(3), 0))
                totals[seed] = (prev + v.sum(0), n + len(v))
    maps = {str(seed): (s / n).tolist() for seed, (s, n) in totals.items()}
    mean = np.mean(list(maps.values()), axis=0)
    return {
        "kl": float(mean[0]),
        "tv": float(mean[1]),
        "argmax_change": float(mean[2]),
        "by_map": maps,
    }


def fit(
    train,
    valid,
    anchor_train,
    anchor_valid,
    actor_path,
    output,
    epochs,
    lr,
    patience,
    kl_weight,
    max_tv,
):
    require(
        epochs >= 0 and lr > 0 and patience > 0 and kl_weight >= 0 and max_tv >= 0,
        "invalid parameters",
    )
    torch.set_num_threads(2)
    torch.manual_seed(87431)
    output = Path(output)
    require(not output.exists(), "output exists")
    actor = actor_load(actor_path)
    reference = actor.out.weight[0].detach().clone()
    tr, ts, tt = merge(train, frozen_hash(actor))
    va, vs, vt = merge(valid, frozen_hash(actor))
    at = load(anchor_train, actor)
    av = load(anchor_valid, actor)
    require(
        ts == at["seeds"] and vs == av["seeds"] and not ts.intersection(vs),
        "split mismatch",
    )
    require(tt == vt == at["teacher"] == av["teacher"], "teacher mismatch")
    train_hashes = {
        torch.load(p, map_location="cpu", weights_only=True)["source"]["panel_sha256"]
        for p in train
    }
    valid_hashes = {
        torch.load(p, map_location="cpu", weights_only=True)["source"]["panel_sha256"]
        for p in valid
    }
    require(
        train_hashes == at["hashes"] and valid_hashes == av["hashes"],
        "anchor panel mismatch",
    )
    output.mkdir(parents=True)
    weight = torch.nn.Parameter(reference.clone())
    opt = torch.optim.Adam([weight], lr=lr)
    best = float("inf")
    best_epoch = -1
    chosen = None
    with (output / "metrics.jsonl").open("x") as log:
        for epoch in range(epochs + 1):
            if epoch:
                for ids in torch.randperm(len(tr["seed"])).split(256):
                    ai = torch.randint(len(at["ids"]), (len(ids),))
                    loss = (
                        batch(tr, ids, weight)[0].mean()
                        + kl_weight * terms(at, ai, reference, weight)[0].mean()
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            train_metrics = evaluate(tr, weight)
            valid_metrics = evaluate(va, weight)
            shift = drift(av, reference, weight)
            if shift["tv"] <= max_tv and valid_metrics["regret"] < best - 1e-5:
                best = valid_metrics["regret"]
                best_epoch = epoch
                chosen = weight.detach().clone()
                with torch.no_grad():
                    actor.out.weight[0].copy_(chosen)
                torch.save(
                    {
                        "model": actor.state_dict(),
                        "selection": {
                            "epoch": epoch,
                            "validation_regret": best,
                            "validation_kl": shift["kl"],
                        },
                    },
                    output / "actor.pt",
                )
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "train": train_metrics,
                        "valid": valid_metrics,
                        "drift": shift,
                        "best_epoch": best_epoch,
                    },
                    allow_nan=False,
                ),
                file=log,
                flush=True,
            )
            print(epoch, valid_metrics["regret"], shift["kl"], flush=True)
            if epoch - best_epoch >= patience:
                break
    require(chosen is not None, "no checkpoint met drift bound")
    with torch.no_grad():
        actor.out.weight[0].copy_(chosen)
    export(actor, directory=output)
    original = np.fromfile(OUT / "actor.f32", dtype="<f4")
    result = np.fromfile(output / "actor.f32", dtype="<f4")
    require(
        original.shape == result.shape
        and np.array_equal(original[:7744], result[:7744])
        and np.array_equal(original[7776:], result[7776:]),
        "export changed frozen floats",
    )
    with (output / "manifest.json").open("x") as f:
        json.dump(
            {
                "actor_sha256": digest(Path(actor_path)),
                "train": train,
                "valid": valid,
                "anchor_train": anchor_train,
                "anchor_valid": anchor_valid,
                "kl_weight": kl_weight,
                "max_tv": max_tv,
                "selected_epoch": best_epoch,
                "validation_regret": best,
            },
            f,
            indent=2,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--shard", required=True)
    c.add_argument("--actor", required=True)
    c.add_argument("--output", required=True)
    f = sub.add_parser("fit")
    for k in ("train", "valid", "anchor-train", "anchor-valid"):
        f.add_argument("--" + k, nargs="+", required=True)
    f.add_argument("--actor", required=True)
    f.add_argument("--output", required=True)
    f.add_argument("--epochs", type=int, default=20)
    f.add_argument("--lr", type=float, default=0.001)
    f.add_argument("--patience", type=int, default=4)
    f.add_argument("--kl-weight", type=float, required=True)
    f.add_argument("--max-tv", type=float, required=True)
    a = p.parse_args()
    if a.command == "cache":
        cache(a.shard, a.actor, a.output)
    else:
        fit(
            a.train,
            a.valid,
            a.anchor_train,
            a.anchor_valid,
            a.actor,
            a.output,
            a.epochs,
            a.lr,
            a.patience,
            a.kl_weight,
            a.max_tv,
        )


if __name__ == "__main__":
    main()
