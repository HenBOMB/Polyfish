"""Fit one compact row against teacher choices with a forecast fan-out penalty."""

import argparse
import json

import numpy as np
import torch

from goal_executor_train import OUT, export
from long_budget_data import BUDGET, STUDY, TRAIN, anchor_path, metadata
from long_continuation_targets import digest, require
from long_fork_anchor import load
from long_fork_policy import actor_load, batch, evaluate, frozen_hash, merge
from long_spatial import check_actor

PARENT = STUDY / "anchored/policy"
BASE = OUT / "actor.pt"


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
    teacher, maps, source = merge(paths, frozen_hash(actor))
    data = load([anchor_path(n) for n in names], actor)
    panels = {
        torch.load(p, map_location="cpu", weights_only=True)["source"]["panel_sha256"]
        for p in paths
    }
    require(
        maps == data["seeds"]
        and source == data["teacher"]
        and panels == data["hashes"],
        "legal and teacher split mismatch",
    )
    kind, work = zip(*(metadata(n) for n in names))
    data.update(kind=torch.cat(kind), edges=torch.cat(work))
    require(
        len(data["kind"]) == len(data["hidden"])
        and len(data["edges"]) == len(data["ids"]),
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
    rank_loss = (
        new.max(1).values - new.gather(1, old.argmax(1, keepdim=True)).flatten()
    ).clamp_min(0)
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
        "rank_loss": rank_loss,
    }


@torch.no_grad()
def measure(data, weight, parent, base):
    rows = [
        terms(data, ix, weight, parent, base)
        for ix in torch.arange(len(data["ids"])).split(512)
    ]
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
    metrics.pop("by_map")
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
        and min(args.epochs, args.lr, args.scale, args.ratio) > 0
        and min(args.kl, args.end, args.rank, args.penalty, args.max_tv) >= 0
        and 0 <= args.focus <= 1,
        "invalid fit arguments",
    )
    torch.manual_seed(73351)
    init = PARENT if args.parent == "anchored" else BUDGET / args.parent / "policy"
    actor = checkpoint(init / "actor.pt")
    parent = actor.out.weight[0].detach().clone()
    baseline = checkpoint(BASE)
    require(frozen_hash(actor) == frozen_hash(baseline), "frozen actor mismatch")
    base = baseline.out.weight[0].detach()
    valid, legal = split(["valid"], actor)
    train, anchors = split(TRAIN[: args.blocks], actor)
    require(
        not legal["seeds"].intersection(anchors["seeds"])
        and legal["teacher"] == anchors["teacher"],
        "train/valid mismatch",
    )
    folder = BUDGET / args.name
    folder.mkdir(parents=True)
    plan = dict(
        vars(args),
        parent_path=str(init),
        parent_sha256=digest(init / "actor.pt"),
        baseline=digest(BASE),
        train_panels=sorted(anchors["hashes"]),
        valid_panels=sorted(legal["hashes"]),
    )
    (folder / "plan.json").write_text(json.dumps(plan, indent=2))
    weight = torch.nn.Parameter(parent * args.scale)
    opt = torch.optim.Adam([weight], lr=args.lr)
    choice = None
    best = float("inf")
    with (folder / "metrics.jsonl").open("x") as log:

        def record(epoch, w):
            row = {
                "epoch": epoch,
                "train": {k: v for k, v in evaluate(train, w).items() if k != "by_map"},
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
                cost = (anchors["edges"][samples] / 24).clamp_max(2)
                pressure = (1 - args.focus) + args.focus * cost
                loss = (
                    batch(train, ids, weight)[0]
                    + args.kl * t["kl"]
                    + args.penalty * pressure * (t["soft"] + t["excess"])
                    + args.rank * t["rank_loss"]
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
    if choice:
        save(folder / "policy", actor, *choice)
        print("selected", choice[1]["epoch"], folder / "policy", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--parent", choices=["anchored", "fan4"], default="anchored")
    parser.add_argument("--blocks", type=int, default=18, choices=range(1, 19))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--penalty", type=float, default=0.02)
    parser.add_argument("--ratio", type=float, default=1.0)
    parser.add_argument("--max-tv", type=float, default=0.1)
    parser.add_argument("--kl", type=float, default=2.0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--focus", type=float, default=0.0)
    parser.add_argument("--rank", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=4.0)
    torch.set_num_threads(2)
    fit(parser.parse_args())
