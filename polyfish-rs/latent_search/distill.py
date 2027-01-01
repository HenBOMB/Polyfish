"""Fit the compact proposal row on replayed teacher choices under a search work limit."""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from .actor import Actor, export
from .executor import OUT, RUN
from .spatial import check_actor
from .targets import GAP, digest, prepare, require, roots

STUDY = RUN / "fork_study"
BUDGET = RUN / "dual/budget"
TRAIN = [f"train{i:02}" for i in range(1, 10)]
PARENT = STUDY / "anchored/policy"
BASE = OUT / "actor.pt"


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
        for seed, start, length in zip(c["seed"].tolist(), c["start"].tolist(), c["length"].tolist()):
            groups.append(
                (
                    seed,
                    c["hidden"][start : start + length],
                    c["prob"][start : start + length],
                    c["score"][start : start + length],
                )
            )
    require(all(c["teacher"] == caches[0]["teacher"] for c in caches), "teacher mismatch")
    return pack(groups), seeds, caches[0]["teacher"]


def anchor_path(name):
    for folder in ("anchored", "extended"):
        path = STUDY / folder / "cache" / (name + ".pt")
        if path.exists():
            return path
    return BUDGET / "anchor" / (name + ".pt")


def edges(row):
    tier = row["lines"][: row["tie"]]
    if not any(x["path"][:3] != tier[0]["path"][:3] for x in tier):
        return 0
    return len({tuple(tuple(a) for a in line["path"][:j]) for line in tier for j in range(1, line["n"] + 1)})


def metadata(name):
    folder = STUDY / name
    target = BUDGET / "metadata" / (name + ".npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = torch.load(anchor_path(name), map_location="cpu", weights_only=True)
    if not target.exists():
        panel = folder / "follow.jsonl"
        require(data["panel_sha256"] == digest(panel), "legal panel mismatch")
        actions, costs = bytearray(), []
        with panel.open("rb") as stream:
            for uid, size, raw in zip(data["ids"].tolist(), data["length"].tolist(), stream, strict=True):
                row = json.loads(raw)
                legal = row["training"]["legal"]
                require(row["id"] == uid and len(legal) == size, "legal row mismatch")
                actions.extend(a[0] for a in legal)
                costs.append(edges(row))
        with target.open("xb") as file:
            np.savez(
                file,
                kind=np.frombuffer(actions, dtype=np.uint8),
                edges=costs,
                panel=data["panel_sha256"],
            )
    with np.load(target, allow_pickle=False) as cache:
        require(cache["panel"].item() == data["panel_sha256"], "budget panel mismatch")
        return torch.from_numpy(cache["kind"]), torch.from_numpy(cache["edges"])


def cache(name, actor):
    """Build the preference and legal-set caches together from a replay shard."""
    shard = STUDY / name
    output = shard / "policy.pt"
    anchor = anchor_path(name)
    require(not output.exists() and not anchor.exists(), "incomplete cache pair")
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
            replay["source_sha256"] == digest(teacher_path) and replay["panel_sha256"] == digest(panel_path),
            "replay digest mismatch",
        )
    else:
        replay = None
    remaining, seeds = roots(data["games"])
    counts = Counter()
    items, features, options = [], [], []
    ids, starts, lengths = [], [], []
    with panel_path.open() as panel:
        for raw in panel:
            row = json.loads(raw)
            uid = tuple(row["id"])
            require(uid in remaining, f"unmatched or duplicate root {uid}")
            plan, outcome = remaining.pop(uid)
            prepared = prepare(row, plan, outcome, counts)
            target = prepared["targets"]["policy"]
            inp = prepared["input"]
            start = len(features)
            ids.append(uid)
            starts.append(start)
            lengths.append(len(inp["legal"]))
            features.extend(inp["features"])
            options.extend(a[3] for a in inp["legal"])
            if target is not None:
                items.append((uid[0], start, len(inp["legal"]), target))
    require(not remaining, f"{len(remaining)} missing panel roots")
    if replay is not None:
        require(
            counts["rows"] == replay["rows"]
            and counts["rows"] - counts["not_rerank_eligible"] == replay["ranked"],
            "replay counts mismatch",
        )
    require(items, "no eligible preferences")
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
            [F.relu(actor.first(xx) + actor.code(oo)) for xx, oo in zip(x.split(8192), op.split(8192))]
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
    legal = {
        "schema": 1,
        "ids": torch.tensor(ids, dtype=torch.long),
        "hidden": hidden,
        "start": torch.tensor(starts),
        "length": torch.tensor(lengths),
        "seeds": packed["seeds"],
        "frozen_hash": packed["frozen_hash"],
        "teacher": packed["teacher"],
        **packed["source"],
    }
    anchor.parent.mkdir(parents=True, exist_ok=True)
    with anchor.open("xb") as f:
        torch.save(legal, f)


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


def checkpoint(path):
    check_actor(path.parent)
    actor = actor_load(path)
    require(
        np.array_equal(
            actor.out.weight[0].detach().numpy(),
            np.fromfile(path.parent / "actor.f32", "<f4")[7744:7776],
        ),
        "PyTorch and live row disagree",
    )
    return actor


def split(names, actor):
    paths = [STUDY / n / "policy.pt" for n in names]
    for name, path in zip(names, paths, strict=True):
        if not path.exists():
            cache(name, actor)
    teacher, maps, source = merge(paths, frozen_hash(actor))
    data = load([anchor_path(n) for n in names], actor)
    panels = {torch.load(p, map_location="cpu", weights_only=True)["source"]["panel_sha256"] for p in paths}
    require(
        maps == data["seeds"] and source == data["teacher"] and panels == data["hashes"],
        "legal and teacher split mismatch",
    )
    kind, work = zip(*(metadata(n) for n in names))
    data.update(kind=torch.cat(kind), edges=torch.cat(work))
    require(
        len(data["kind"]) == len(data["hidden"]) and len(data["edges"]) == len(data["ids"]),
        "legal metadata mismatch",
    )
    return teacher, data


def proposals(logits, mask, margin=0.75):
    """Approximate equal-goal proposals before the beam using non-handoff logits."""
    scores = logits.masked_fill(~mask, -1e9)
    top = scores.max(1, keepdim=True).values
    delta = (scores - top + margin).masked_fill(~mask, -1e9)
    soft = torch.sigmoid(delta / 0.12).sum(1).clamp_max(12)
    hard = (delta >= 0).sum(1).clamp_max(12)
    return soft, hard


def terms(data, ids, weight, parent, base):
    mask = torch.arange(int(data["length"][ids].max())) < data["length"][ids, None]
    ix = (data["start"][ids, None] + torch.arange(mask.shape[1])).masked_fill(~mask, 0)
    h = data["hidden"][ix]
    old = (h @ parent).masked_fill(~mask, -1e9)
    original = (h @ base).masked_fill(~mask, -1e9)
    new = (h @ weight).masked_fill(~mask, -1e9)
    logp, logq = old.log_softmax(1), new.log_softmax(1)
    p, q = logp.exp(), logq.exp()
    kind = data["kind"][ix]
    move = mask & (kind != 10)
    soft, hard = proposals(new, move)
    soft_base, _ = proposals(original, move)
    end = mask & (kind == 10)
    end_shift = ((q - p) * end).sum(1)
    return {
        "kl": (p * (logp - logq)).sum(1),
        "tv": (p - q).abs().sum(1) / 2,
        "change": (old.argmax(1) != new.argmax(1)).float(),
        "fan": hard.float(),
        "soft": soft,
        "excess": (soft - soft_base).relu(),
        "end_shift": end_shift,
        "end_mse": end_shift.square(),
    }


@torch.no_grad()
def measure(data, weight, parent, base):
    rows = [terms(data, ix, weight, parent, base) for ix in torch.arange(len(data["ids"])).split(512)]
    values = {k: torch.cat([v[k] for v in rows]) for k in rows[0]}
    result = {k: v.mean().item() for k, v in values.items()}
    turns = data["ids"][:, :3].unique(dim=0, return_inverse=True)[1]
    work = torch.bincount(turns, weights=data["edges"].float())
    fan = torch.bincount(turns, weights=values["fan"])
    result.update(
        turns=len(fan),
        fan_per_turn=fan.mean().item(),
        teacher_edges_per_turn=work.mean().item(),
        correlation=torch.corrcoef(torch.stack([fan, work]))[0, 1].item(),
    )
    counts = torch.bincount(turns).float()
    fixed = torch.stack([torch.ones_like(counts), counts], 1)
    obs = torch.stack([fan, work], 1)
    residuals = obs - fixed @ torch.linalg.lstsq(fixed, obs).solution
    result["partial_correlation"] = torch.corrcoef(residuals.T)[0, 1].item()
    return result


def summarize(teacher, data, weight, parent, base):
    metrics = evaluate(teacher, weight)
    metrics.update(measure(data, weight, parent, base))
    return metrics


def save(folder, actor, weight, record):
    folder.mkdir(parents=True)
    with torch.no_grad():
        actor.out.weight[0].copy_(weight)
    torch.save({"model": actor.state_dict(), "selection": record}, folder / "actor.pt")
    export(actor, directory=folder)
    check_actor(folder)


def score(metrics, base, parent, ratio, max_tv):
    if (
        metrics["tv"] > max_tv
        or abs(metrics["end_shift"]) > 0.002
        or metrics["fan"] > base["fan"] * ratio
        or metrics["regret"] > parent["regret"] * 1.05
    ):
        return float("inf")
    return metrics["regret"]


def fit(args):
    require(
        args.name.isalnum()
        and min(args.epochs, args.lr, args.ratio) > 0
        and min(args.kl, args.end, args.penalty, args.max_tv) >= 0,
        "invalid fit arguments",
    )
    torch.manual_seed(73351)
    actor = checkpoint(PARENT / "actor.pt")
    parent = actor.out.weight[0].detach().clone()
    baseline = checkpoint(BASE)
    require(frozen_hash(actor) == frozen_hash(baseline), "frozen actor mismatch")
    base = baseline.out.weight[0].detach()
    valid, legal = split(["valid"], actor)
    train, anchors = split(TRAIN, actor)
    require(
        not legal["seeds"].intersection(anchors["seeds"]) and legal["teacher"] == anchors["teacher"],
        "train/valid mismatch",
    )
    folder = BUDGET / args.name
    folder.mkdir(parents=True)
    plan = dict(
        vars(args),
        blocks=len(TRAIN),
        parent_path=str(PARENT),
        parent_sha256=digest(PARENT / "actor.pt"),
        baseline=digest(BASE),
        train_panels=sorted(anchors["hashes"]),
        valid_panels=sorted(legal["hashes"]),
    )
    (folder / "plan.json").write_text(json.dumps(plan, indent=2))
    weight = torch.nn.Parameter(parent.clone())
    opt = torch.optim.Adam([weight], lr=args.lr)
    choice = None
    best = float("inf")
    with (folder / "metrics.jsonl").open("x") as log:

        def record(epoch, w):
            row = {
                "epoch": epoch,
                "train": evaluate(train, w),
                "valid": summarize(valid, legal, w, parent, base),
            }
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(epoch, {k: round(v, 6) for k, v in row["valid"].items()}, flush=True)
            return row

        reference = record("base", base)["valid"]
        start = record(0, parent)["valid"]
        for epoch in range(1, args.epochs + 1):
            for ids in torch.randperm(len(train["seed"])).split(384):
                samples = torch.randint(len(anchors["ids"]), (len(ids),))
                t = terms(anchors, samples, weight, parent, base)
                loss = (
                    batch(train, ids, weight)[0]
                    + args.kl * t["kl"]
                    + args.penalty * (t["soft"] + t["excess"])
                    + args.end * t["end_mse"]
                ).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            row = record(epoch, weight.detach())
            value = score(row["valid"], reference, start, args.ratio, args.max_tv)
            if value < best - 1e-5:
                best = value
                choice = weight.detach().clone(), row
            if choice and epoch - choice[1]["epoch"] >= 2:
                break
    if choice is None:
        raise ValueError("no checkpoint met the validation limits")
    save(folder / "policy", actor, *choice)
    print("selected", choice[1]["epoch"], folder / "policy", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--penalty", type=float, default=0.18)
    parser.add_argument("--ratio", type=float, default=0.92)
    parser.add_argument("--max-tv", type=float, default=0.125)
    parser.add_argument("--kl", type=float, default=0.3)
    parser.add_argument("--end", type=float, default=4.0)
    torch.set_num_threads(2)
    fit(parser.parse_args())
