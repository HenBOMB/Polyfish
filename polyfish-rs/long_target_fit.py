"""Train on exact winner disputes, scoring every new validation winner without a label mask."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from long_fork_value import (
    EPS,
    Objective,
    Panel,
    check_split,
    digest,
    dump,
    load,
    readout,
)
from long_target_cache import HEADS, ROOT, checked, require, select


def dataset(splits, scale, *, fitting):
    shards = []
    seen = set()
    for split in splits:
        if fitting:
            require(split in {f"train{i:02}" for i in range(1, 19)}, "reserved shard")
        folder = ROOT / split
        meta = json.loads((folder / "manifest.json").read_bytes())
        require(
            meta["split"] == split and meta["panel"] == digest(folder / "panel.pt"),
            "invalid target cache",
        )
        require(
            meta["heads"] == {k: digest(v) for k, v in HEADS.items()},
            "challengers changed",
        )
        if not fitting:
            require(meta["exhaustive"], "need every validation finalist")
        source = checked(split, "value")
        require(meta["source"] == digest(source), "feature hash mismatch")
        data = load(source)
        target = load(folder / "panel.pt")
        require(torch.equal(data["ids"], target["ids"]), "wrong label order")
        require(
            torch.equal(target["reply"].isfinite(), target["done"] >= 0),
            "invalid realized goals",
        )
        require(torch.equal(data["ids"][:, 0], data["seeds"]), "wrong map order")
        maps = set(data["seeds"].tolist())
        require(maps.isdisjoint(seen), "duplicate training maps")
        seen.update(maps)
        data["old_reply"] = data["reply"]
        data.update(target)
        shards.append(data)
    combined = {key: torch.cat([d[key] for d in shards]) for key in shards[0]}
    view = Panel(combined, scale)
    view.alias = combined["alias"] + view.offset[view.groups]
    view.selected = combined["selected"] + view.offset[:, None]
    view.done = combined["done"]
    view.ids = combined["ids"]
    view.turns = view.ids[:, :3]
    view.prefix = combined["paths"][:, :3].contiguous()
    view.old_reply = combined["old_reply"]
    return view


def comparable(panel, indices):
    done = panel.done[indices]
    return (done >= 0).all(1) & (done == done[:, :1]).all(1)


class Target(Objective):
    def __init__(self, panel, model, anchor):
        self.panel = panel
        self.original = panel.predict(model)
        self.anchor = anchor
        disagreements = (panel.selected != panel.selected[:, :1]).any(1)
        self.rows = torch.where(disagreements & comparable(panel, panel.selected))[0]
        self.valid = (panel.index[:, :, None] == panel.selected[:, None, :]).any(
            2
        ) & panel.present
        self.target = panel.labels["reply"][panel.index].nan_to_num()
        require(len(self.rows) > 0, "no verified disagreements")
        self.rows = self.rows[
            (self.valid[self.rows] & panel.active[panel.index[self.rows]]).any(1)
        ]

    def loss(self, pred, rows):
        p = self.panel
        idx = p.index[rows]
        score = p.score[idx] + torch.where(p.active[idx], pred - p.base[idx], 0.0)
        mask = self.valid[rows]
        residual = (score - self.target[rows]).masked_fill(~mask, 0)
        centered = residual - residual.sum(1, keepdim=True) / mask.sum(1, keepdim=True)
        pair = F.smooth_l1_loss(
            centered, torch.zeros_like(centered), reduction="none", beta=0.03
        )
        drift = F.smooth_l1_loss(pred, self.original[idx], reduction="none", beta=0.02)
        return (pair * mask).sum(1) / mask.sum(1) + self.anchor * (
            drift * p.present[rows]
        ).sum(1) / p.lengths[rows]

    @torch.no_grad()
    def metrics(self, model):
        p = self.panel
        pred = p.predict(model.eval())
        loss = self.loss(pred[p.index[self.rows]], self.rows)
        return {
            "loss": float(loss.mean()),
            "roots": len(loss),
            "maps": len(p.maps),
            "drift": float((pred - self.original).abs().mean()),
        }


def delta(panel, before, after):
    changed = before != after
    valid = changed & comparable(panel, torch.stack([before, after], 1))
    gain = panel.labels["reply"][after[valid]] - panel.labels["reply"][before[valid]]
    same = (panel.first[before] == panel.first[after]).all(1)
    per_map = {}
    for seed in panel.maps:
        values = gain[panel.seeds[valid] == seed]
        per_map[seed] = float(values.double().sum() / int((panel.seeds == seed).sum()))
    return {
        "changed": int(changed.sum()),
        "both": int(valid.sum()),
        "unsupported": int((changed & ~valid).sum()),
        "coverage": float(valid.sum() / changed.sum()) if changed.any() else None,
        "same_opening": int((changed & same).sum()),
        "better": int((gain > EPS).sum()),
        "worse": int((gain < -EPS).sum()),
        "net": float(gain.double().sum()),
        "per_root": sum(per_map.values()) / len(per_map),
        "by_map": per_map,
    }


def assess(panel, model, reference=1):
    current = panel.alias[panel.offset + select(panel, model)]
    before = panel.selected[:, reference]
    result = delta(panel, before, current)
    result["novel"] = int((panel.selected != current[:, None]).all(1).sum())
    result["own"] = panel.metrics(panel.predict(model), "own")["plan"]
    return result


def fit(args):
    started = perf_counter()
    torch.manual_seed(6751)
    output = ROOT / args.name
    model, state = readout(args.parent)
    reference = (
        0 if args.reference == "base" or args.parent.samefile(HEADS["base"]) else 1
    )
    train_names = [f"train{i:02}" for i in range(1, args.blocks + 1)]
    train = dataset(train_names, state["scale"], fitting=True)
    valid = dataset(["valid"], state["scale"], fitting=False)
    check_split(state, train.maps, valid.maps)
    check_split({}, state.get("valid_maps", []), train.maps)
    output.mkdir(exist_ok=False)
    train_obj, valid_obj = [Target(p, model, args.anchor) for p in (train, valid)]
    meta = {
        "parent": str(args.parent),
        "reference": list(HEADS)[reference],
        "parent_sha256": digest(args.parent),
        "train": train_names,
        "valid": ["valid"],
        "fit_maps": sorted(set(train.maps) | set(state.get("fit_maps", []))),
        "valid_maps": sorted(set(valid.maps) | set(state.get("valid_maps", []))),
        "seed": 6751,
        "lr": args.lr,
        "anchor": args.anchor,
        "batch": 128,
        "epochs": args.epochs,
    }
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.005)
    best = -float("inf")
    with (output / "metrics.jsonl").open("x") as log:
        for epoch in range(args.epochs + 1):
            if epoch:
                train_obj.update(model, opt, 128)
            tr = train_obj.metrics(model)
            val = valid_obj.metrics(model)
            exact = assess(valid, model, reference)
            row = {
                "epoch": epoch,
                "train": tr,
                "valid": val,
                "choices": exact,
                "elapsed_s": perf_counter() - started,
            }
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                epoch,
                tr["loss"],
                val["loss"],
                exact["per_root"],
                exact["changed"],
                exact["unsupported"],
                flush=True,
            )
            if epoch == 0:
                baseline = row
            if epoch == 0 or (
                val["drift"] <= 0.03
                and (exact["coverage"] or 0) >= 0.65
                and exact["own"]["regret"]
                <= baseline["choices"]["own"]["regret"] + 0.0002
                and exact["per_root"] > best + 1e-7
            ):
                best = exact["per_root"]
                selected = row
                torch.save(
                    dict(
                        meta,
                        source="long1",
                        scale=state["scale"],
                        model=model.state_dict(),
                        row=row,
                    ),
                    output / "readout.pt",
                )
            elif epoch - selected["epoch"] >= 3:
                break
    saved, head = readout(output / "readout.pt")
    require(
        head["row"] == selected
        and assess(valid, saved, reference) == selected["choices"],
        "reload discrepancy",
    )
    dump(
        output / "summary.json",
        dict(
            meta,
            baseline=baseline,
            selected=selected,
            last_epoch=epoch,
            sha256=digest(output / "readout.pt"),
        ),
    )
    print("selected", selected["epoch"], output / "readout.pt", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("blocks", type=int, choices=range(1, 19))
    p.add_argument("--anchor", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.00005)
    p.add_argument("--parent", type=Path, default=HEADS["c4_own"])
    p.add_argument("--reference", choices=("base", "c4_own"))
    torch.set_num_threads(2)
    fit(p.parse_args())
