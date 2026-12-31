"""Keep action-level mass for ready, active, unfulfilled orders."""

import argparse
import json

import numpy as np
import torch

from long_budget import BASE, PARENT, checkpoint, save, split, summarize, terms
from long_budget_data import BUDGET, STUDY, TRAIN, anchor_path, loads
from long_continuation_targets import digest, require
from long_fork_policy import batch, evaluate


def slots(features):
    # features.rs sets 42 only for an active unmet order, with one-based inverse slot in 43.
    return bytes(round(1 / v[43]) if v[42] else 0 for v in features)


def ready(name):
    target = BUDGET / "ready" / (name + ".npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = torch.load(anchor_path(name), map_location="cpu", weights_only=True)
    if not target.exists():
        panel = STUDY / name / "follow.jsonl"
        require(data["panel_sha256"] == digest(panel), "wrong panel")
        bits = bytearray()
        with panel.open("rb") as f:
            for uid, size, raw in zip(
                data["ids"].tolist(), data["length"].tolist(), f, strict=True
            ):
                row = loads(raw)
                feats = row["training"]["features"]
                require(row["id"] == uid and len(feats) == size, "wrong legal set")
                bits.extend(slots(feats))
        with target.open("xb") as file:
            np.savez(
                file,
                ready=np.frombuffer(bits, dtype=np.uint8),
                panel=data["panel_sha256"],
            )
    with np.load(target, allow_pickle=False) as cache:
        require(cache["panel"].item() == data["panel_sha256"], "wrong panel")
        return torch.from_numpy(cache["ready"])


def protected(data, ids, w, parent):
    col = torch.arange(int(data["length"][ids].max()))
    mask = col < data["length"][ids, None]
    ix = (data["start"][ids, None] + col).masked_fill(~mask, 0)
    held = data["ready"][ix].masked_fill(~mask, 0)
    action = held > 0
    active = action.any(1)
    multi = held.max(1).values != held.masked_fill(~action, 8).min(1).values
    multi &= active
    step = (action & (data["kind"][ix] == 2)).any(1)
    h = data["hidden"][ix]
    ref = (h @ parent).masked_fill(~mask, -1e9).log_softmax(1)
    new = (h @ w).masked_fill(~mask, -1e9).log_softmax(1)
    p, q = ref.exp(), new.exp()
    diff = ((q - p) * action).sum(1)
    preserve = (p * (new - ref).square() * action).sum(1) + 2 * diff.square()
    return {
        "active": active,
        "multi": multi,
        "step": step,
        "shift": diff,
        "tv": (p - q).abs().sum(1) * 0.5,
        "cost": preserve,
    }


@torch.no_grad()
def validate(data, w, parent):
    rows = [
        protected(data, i, w, parent) for i in torch.arange(len(data["ids"])).split(512)
    ]
    m = {k: torch.cat([row[k] for row in rows]) for k in rows[0]}
    results = {}
    for key in ["active", "multi", "step"]:
        take = m[key]
        results[key] = {
            "n": int(take.sum()),
            "mean": m["shift"][take].mean().item(),
            "mae": m["shift"][take].abs().mean().item(),
            "tv": m["tv"][take].mean().item(),
        }
    return results


def pilot(name, end, mean_end):
    require(name.isalnum() and min(end, mean_end) >= 0, "invalid pilot settings")
    torch.manual_seed(73351)
    torch.set_num_threads(2)
    actor = checkpoint(PARENT / "actor.pt")
    parent = actor.out.weight[0].detach().clone()
    base = checkpoint(BASE).out.weight[0].detach()
    vt, va = split(["valid"], actor)
    tr, at = split(TRAIN[:9], actor)
    require(
        not va["seeds"].intersection(at["seeds"]) and va["teacher"] == at["teacher"],
        "split",
    )
    at["ready"] = torch.cat([ready(n) for n in TRAIN[:9]])
    va["ready"] = ready("valid")
    folder = BUDGET / name
    folder.mkdir()
    with (folder / "plan.json").open("x") as out:
        json.dump(
            {
                "name": name,
                "blocks": 9,
                "epochs": 6,
                "seed": 73351,
                "lr": 0.0015,
                "end": end,
                "mean_end": mean_end,
                "parent": "anchored",
                "parent_sha256": digest(PARENT / "actor.pt"),
                "baseline": digest(BASE),
                "train_panels": sorted(at["hashes"]),
                "valid_panels": sorted(va["hashes"]),
            },
            out,
            indent=2,
        )
    w = torch.nn.Parameter(parent.clone())
    opt = torch.optim.Adam([w], lr=0.0015)
    best = float("inf")
    choice = None
    with (folder / "metrics.jsonl").open("x") as f:
        for epoch in range(7):
            if epoch:
                for ids in torch.randperm(len(tr["seed"])).split(384):
                    ai = torch.randint(len(at["ids"]), (len(ids),))
                    t = terms(at, ai, w, parent, base)
                    g = protected(at, ai, w, parent)
                    pressure = (~g["active"]).float()
                    preserve = (1 + 2 * g["multi"].float() + g["step"].float()) * g[
                        "cost"
                    ]
                    loss = (
                        batch(tr, ids, w)[0]
                        + 0.30 * t["kl"]
                        + 0.26 * pressure * (t["soft"] + t["excess"])
                        + 2.5 * preserve
                        + end * t["end_mse"]
                        + mean_end * t["end_shift"].mean().square()
                    ).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            v = summarize(vt, va, w.detach(), parent, base)
            diag = validate(va, w.detach(), parent)
            train = evaluate(tr, w.detach())
            train.pop("by_map")
            row = {"epoch": epoch, "train": train, "valid": v, "groups": diag}
            print(json.dumps(row), file=f, flush=True)
            print(epoch, v["match"], v["regret"], v["fan_per_turn"], diag, flush=True)
            if not epoch:
                start = v
                continue
            enough = (
                v["regret"] < start["regret"] * 1.05
                and v["fan_per_turn"] < 20.22
                and abs(v["end_shift"]) < 0.002
                and v["tv"] < 0.125
                and all(d["mean"] >= -0.004 and d["mae"] < 0.025 for d in diag.values())
            )
            if enough and v["regret"] < best - 1.0e-5:
                choice = (w.detach().clone(), row)
                best = v["regret"]
            if choice and epoch - choice[1]["epoch"] >= 2:
                break
    if choice:
        save(folder / "policy", actor, *choice)
        print("selected", choice[1]["epoch"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--end", type=float, default=40)
    parser.add_argument("--mean-end", type=float, default=40)
    args = parser.parse_args()
    pilot(args.name, args.end, args.mean_end)
