"""CPU-only, map-validated continuation policy distillation on replay shards."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from goal_executor_train import OUT, Actor, export
from long_continuation_targets import GAP, digest, prepare, require, roots


def actor_load(path):
    source = torch.load(path, map_location="cpu", weights_only=True)
    actor = Actor()
    actor.load_state_dict(source["model"], strict=True)
    actor.requires_grad_(False)
    return actor


def frozen_hash(actor):
    h = hashlib.sha256()
    for key, value in sorted(actor.state_dict().items()):
        data = value.detach().cpu().contiguous().numpy()
        if key == "out.weight":
            data = data[1:]
        h.update(key.encode())
        h.update(data.tobytes())
    return h.hexdigest()


def cache(shard, actor_path, output):
    torch.set_num_threads(2)
    shard, output = Path(shard), Path(output)
    require(not output.exists(), f"cache exists: {output}")
    teacher_path, panel_path = shard / "teacher.json", shard / "follow.jsonl"
    data = json.loads(teacher_path.read_text())
    cfg, usage = data["config"], data["usage"]
    require(
        cfg["kind"] == "metal"
        and cfg["burst"] == 1
        and cfg["full_strategist"]
        and cfg["might"]
        and cfg["rerank"]
        and usage["source"] == "long1"
        and usage["device"] == "mps",
        "invalid teacher provenance",
    )
    require(
        data["sha256"]["actor.f32"] == digest(OUT / "actor.f32"),
        "teacher actor provenance mismatch",
    )
    replay_path = shard / "replay.json"
    if replay_path.exists():
        replay = json.loads(replay_path.read_text())
        require(
            replay["source_sha256"] == digest(teacher_path)
            and replay["panel_sha256"] == digest(panel_path),
            "replay digest mismatch",
        )
    else:
        replay = None
    remaining, seeds = roots(data["games"])
    counts = Counter()
    items, features, options = [], [], []
    with panel_path.open() as panel:
        for raw in panel:
            row = json.loads(raw)
            uid = tuple(row["id"])
            require(uid in remaining, f"unmatched or duplicate root {uid}")
            plan, outcome = remaining.pop(uid)
            prepared = prepare(row, plan, outcome, counts)
            target = prepared["targets"]["policy"]
            if target is None:
                continue
            inp = prepared["input"]
            start = len(features)
            # Run the hidden layer on the real complete legal set before selecting support.
            features.extend(inp["features"])
            options.extend(a[3] for a in inp["legal"])
            items.append((uid[0], start, len(inp["legal"]), target))
    require(not remaining, f"{len(remaining)} missing panel roots")
    if replay is not None:
        require(
            counts["rows"] == replay["rows"]
            and counts["rows"] - counts["not_rerank_eligible"] == replay["ranked"],
            "replay counts mismatch",
        )
    require(items, "no eligible preferences")
    actor = actor_load(actor_path)
    require(
        frozen_hash(actor) == frozen_hash(actor_load(OUT / "actor.pt")),
        "actor frozen parameters mismatch",
    )
    x = torch.tensor(features, dtype=torch.float32)
    op = torch.tensor(options, dtype=torch.long)
    require(
        torch.isfinite(x).all().item()
        and (op >= 0).all().item()
        and (op < actor.code.num_embeddings).all().item(),
        "invalid features or action options",
    )
    with torch.no_grad():
        hidden = torch.cat(
            [
                F.relu(actor.first(xx) + actor.code(oo))
                for xx, oo in zip(x.split(8192), op.split(8192))
            ]
        )
    groups = []
    for seed, start, length, target in items:
        indices = torch.tensor(target["indices"], dtype=torch.long)
        require((indices < length).all().item(), "support outside legal set")
        groups.append(
            (
                seed,
                hidden[start + indices],
                torch.tensor(target["probabilities"]),
                torch.tensor(target["scores"]),
            )
        )
    packed = pack(groups)
    packed.update(
        schema=1,
        seeds=sorted(seeds),
        counts=dict(counts),
        frozen_hash=frozen_hash(actor),
        teacher={
            "model_sha256": data["sha256"],
            "binary_sha256": data["binary_sha256"],
        },
        source={
            "teacher_sha256": digest(teacher_path),
            "panel_sha256": digest(panel_path),
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        torch.save(packed, f)
    return packed


def pack(groups):
    lengths = torch.tensor([len(g[1]) for g in groups], dtype=torch.long)
    require(len(lengths) > 0 and (lengths >= 2).all().item(), "invalid support")
    starts = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]))
    return {
        "seed": torch.tensor([g[0] for g in groups], dtype=torch.long),
        "start": starts,
        "length": lengths,
        "hidden": torch.cat([g[1] for g in groups]),
        "prob": torch.cat([g[2] for g in groups]),
        "score": torch.cat([g[3] for g in groups]),
    }


def batch(data, ids, weight):
    n = int(data["length"][ids].max())
    col = torch.arange(n)
    mask = col[None, :] < data["length"][ids, None]
    ix = (data["start"][ids, None] + col).masked_fill(~mask, 0)
    logits = (data["hidden"][ix] @ weight).masked_fill(~mask, -1e9)
    prob = data["prob"][ix].masked_fill(~mask, 0)
    scores = data["score"][ix].masked_fill(~mask, -1e9)
    loss = -(prob * F.log_softmax(logits, dim=1)).sum(dim=1)
    best = scores.max(dim=1).values
    chosen = scores.gather(1, logits.argmax(dim=1, keepdim=True)).squeeze(1)
    return loss, (chosen >= best - GAP).float(), best - chosen


def evaluate(data, weight):
    by_map = {}
    with torch.no_grad():
        for ids in torch.arange(len(data["seed"])).split(1024):
            metrics = torch.stack(batch(data, ids, weight), dim=1)
            for seed in data["seed"][ids].unique().tolist():
                values = metrics[data["seed"][ids] == seed]
                total, count = by_map.get(seed, (torch.zeros(3), 0))
                by_map[seed] = (total + values.sum(dim=0), count + len(values))
    per_map = {str(k): (v / n).tolist() for k, (v, n) in by_map.items()}
    mean = np.mean(list(per_map.values()), axis=0)
    return {
        "loss": float(mean[0]),
        "match": float(mean[1]),
        "regret": float(mean[2]),
        "maps": len(per_map),
        "groups": len(data["seed"]),
        "by_map": per_map,
    }


def merge(paths, expected_hash):
    caches = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    require(caches, "empty split")
    seeds, sources, groups = set(), set(), []
    for c in caches:
        require(
            c["schema"] == 1 and c["frozen_hash"] == expected_hash,
            "cache actor mismatch",
        )
        require(not seeds.intersection(c["seeds"]), "overlapping maps in split")
        require(c["source"]["panel_sha256"] not in sources, "duplicate shard")
        seeds.update(c["seeds"])
        sources.add(c["source"]["panel_sha256"])
        for seed, start, length in zip(
            c["seed"].tolist(), c["start"].tolist(), c["length"].tolist()
        ):
            groups.append(
                (
                    seed,
                    c["hidden"][start : start + length],
                    c["prob"][start : start + length],
                    c["score"][start : start + length],
                )
            )
    require(
        all(c["teacher"] == caches[0]["teacher"] for c in caches), "teacher mismatch"
    )
    return pack(groups), seeds, caches[0]["teacher"]


def fit(train_paths, valid_paths, actor_path, output, epochs=20, lr=0.001, patience=4):
    require(epochs >= 0 and lr > 0 and patience > 0, "invalid fit parameters")
    torch.set_num_threads(2)
    torch.manual_seed(87431)
    output = Path(output)
    require(not output.exists(), "output exists")
    actor = actor_load(actor_path)
    train, tr_seeds, tr_teacher = merge(train_paths, frozen_hash(actor))
    valid, va_seeds, va_teacher = merge(valid_paths, frozen_hash(actor))
    require(not tr_seeds.intersection(va_seeds), "train/validation map overlap")
    require(tr_teacher == va_teacher, "teacher mismatch between splits")
    output.mkdir(parents=True)
    weight = torch.nn.Parameter(actor.out.weight[0].detach().clone())
    optimizer = torch.optim.Adam([weight], lr=lr)
    best, best_epoch, best_weight = float("inf"), -1, None
    best_regret, regret_epoch = float("inf"), -1
    with (output / "metrics.jsonl").open("x") as log:
        for epoch in range(epochs + 1):
            if epoch:
                for ids in torch.randperm(len(train["seed"])).split(256):
                    loss = batch(train, ids, weight)[0].mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            tr, va = evaluate(train, weight), evaluate(valid, weight)
            if va["regret"] < best_regret - GAP:
                best_regret, regret_epoch = va["regret"], epoch
            if va["loss"] < best - GAP:
                best, best_epoch, best_weight = (
                    va["loss"],
                    epoch,
                    weight.detach().clone(),
                )
                with torch.no_grad():
                    actor.out.weight[0].copy_(best_weight)
                torch.save(
                    {
                        "model": actor.state_dict(),
                        "selection": {"epoch": epoch, "validation_loss": best},
                    },
                    output / "actor.pt",
                )
            record = {
                "epoch": epoch,
                "train": tr,
                "valid": va,
                "best_epoch": best_epoch,
                "best_validation_regret": best_regret,
                "best_regret_epoch": regret_epoch,
            }
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(epoch, va["loss"], va["match"], va["regret"], flush=True)
            if epoch - best_epoch >= patience or (
                epoch - regret_epoch >= 2 and va["regret"] > best_regret + GAP
            ):
                break
    with torch.no_grad():
        actor.out.weight[0].copy_(best_weight)
    export(actor, directory=output)
    anchor = np.fromfile(OUT / "actor.f32", dtype="<f4")
    exported = np.fromfile(output / "actor.f32", dtype="<f4")
    require(
        anchor.shape == exported.shape
        and np.array_equal(anchor[:7744], exported[:7744])
        and np.array_equal(anchor[7776:], exported[7776:]),
        "export modified frozen floats",
    )
    original = actor_load(actor_path)
    for key, value in original.state_dict().items():
        actual = actor.state_dict()[key]
        require(
            torch.equal(
                value[1:] if key == "out.weight" else value,
                actual[1:] if key == "out.weight" else actual,
            ),
            f"modified frozen parameter {key}",
        )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "actor_sha256": digest(Path(actor_path)),
                "train": [str(p) for p in train_paths],
                "valid": [str(p) for p in valid_paths],
                "teacher": tr_teacher,
                "selected_epoch": best_epoch,
                "validation_loss": best,
            },
            indent=2,
        )
        + "\n"
    )
    return best_epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--shard", required=True)
    c.add_argument("--actor", required=True)
    c.add_argument("--output", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--train", nargs="+", required=True)
    f.add_argument("--valid", nargs="+", required=True)
    f.add_argument("--actor", required=True)
    f.add_argument("--output", required=True)
    f.add_argument("--epochs", type=int, default=20)
    f.add_argument("--lr", type=float, default=0.001)
    f.add_argument("--patience", type=int, default=4)
    e = sub.add_parser("evaluate")
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--actor", required=True)
    e.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "evaluate":
        actor = actor_load(args.actor)
        data, seeds, teacher = merge(args.data, frozen_hash(actor))
        result = evaluate(data, actor.out.weight[0].detach())
        result.update(
            actor_sha256=digest(Path(args.actor)), seeds=sorted(seeds), teacher=teacher
        )
        with Path(args.output).open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
        print(
            json.dumps({k: v for k, v in result.items() if k != "by_map"}), flush=True
        )
    elif args.command == "cache":
        cache(args.shard, args.actor, args.output)
    else:
        fit(
            args.train,
            args.valid,
            args.actor,
            args.output,
            args.epochs,
            args.lr,
            args.patience,
        )


if __name__ == "__main__":
    main()
