"""Fit one long1 value readout on supported, equal-depth prefixes of verified reply forks."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from long_fork_cache import supported
from long_fork_data import STUDY
from long_fork_halving import CHECKPOINT, cache, prefixes, starts
from long_fork_value import (
    EPS,
    Objective,
    Panel,
    check_split,
    combine,
    digest,
    dump,
    load,
    map_weights,
    readout,
)


def backup(row, index, counts):
    lines = row["lines"][: row["tie"]]
    if len({line["key"] for line in lines}) != 1:
        raise ValueError("mixed predicted priority")
    verified = {}
    for branch in row["downstream"]["branches"]:
        if not branch["legal"] or branch["terminal"]:
            continue
        line = lines[branch["line"]]
        if not supported(line):
            continue
        path = line["path"]
        if branch["used"] != len(path) or branch["own"] != path:
            raise ValueError("expected exactly the completed branch")
        if not math.isfinite(branch["value"]):
            raise ValueError("bad reply target")
        key = branch["key"]
        plan = tuple(map(tuple, path[:-1]))
        verified[plan] = max((key, branch["value"]), verified.get(plan, (-math.inf, 0)))

    if not verified:
        return []
    goal = max(k for k, _ in verified.values())
    observed = {p: v for p, (k, v) in verified.items() if k == goal and p}
    if len({p[0] for p in observed}) < 2:
        return []
    counts["starts_with_forks"] += 1
    counts["labels"] += len(observed)
    counts["repeated_openings"] += len(observed) - len({p[0] for p in observed})
    # Maximize over sampled completions only. Unobserved branches have no labels.
    groups = defaultdict(dict)
    for path, y in observed.items():
        for depth in range(1, len(path)):
            p = path[:depth]
            if p in observed:
                continue
            groups[depth][p] = max(groups[depth].get(p, -math.inf), y)
    result = []
    for depth, values in groups.items():
        if len(values) < 2:
            continue
        counts["depth_" + str(depth)] += 1
        counts["distinct"] += max(values.values()) - min(values.values()) > EPS
        result.append((row["id"][0], depth, [index[p] for p in values], list(values.values())))
    return result


def reply_comparison(source, replay, output):
    observed = {}
    with replay.open() as stream:
        for row, choice in zip(starts(source, Counter()), map(json.loads, stream), strict=True):
            if row["id"] != choice["id"]:
                raise ValueError("unmatched turn identity")
            groups = backup(row, {p: p for p in prefixes(row)}, Counter())
            forecasts = {
                plan: y
                for _, depth, plans, values in groups
                if depth == 1
                for plan, y in zip(plans, values, strict=True)
            }
            if not forecasts or max(forecasts.values()) - min(forecasts.values()) <= EPS:
                continue
            for name, modes in choice["arms"].items():
                for mode, item in modes.items():
                    plan = item["plan"]
                    opening = tuple(map(tuple, plan[:1])) if plan is not None else None
                    value = forecasts.get(opening)
                    gap = max(forecasts.values()) - value if value is not None else None
                    observed.setdefault((name, mode), {})[tuple(row["id"])] = gap
    valid_sets = [{k for k, v in group.items() if v is not None} for group in observed.values()]
    shared = set.intersection(*valid_sets) if valid_sets else set()
    report = {"shared": len(shared), "shared_maps": len({k[0] for k in shared}), "arms": {}}
    for (name, mode), group in observed.items():
        paired = [group[k] for k in sorted(shared)]
        report["arms"].setdefault(name, {})[mode] = {
            "decisive": len(group),
            "rated": sum(v is not None for v in group.values()),
            "paired_hits": sum(gap <= EPS for gap in paired),
            "paired_regret": mean(paired) if paired else None,
        }
    dump(output, report)
    return report


def examples(folder, counts):
    source = folder / "starts.jsonl"
    path = folder / "prefixes.pt"
    if not path.exists():
        cache(source, path, 2)
    data = load(path)
    if data["info"]["panel"] != digest(source) or data["info"]["trunk"] != digest(CHECKPOINT):
        raise ValueError("stale forecast cache")
    offset, rows = 0, []
    checks = Counter()
    frames = starts(source, checks)
    for row, uid, size in zip(frames, data["ids"], data["sizes"], strict=True):
        if row["id"] != uid:
            raise ValueError("prefix identity mismatch")
        index = dict(zip(prefixes(row), range(offset, offset + size), strict=True))
        rows.extend(backup(row, index, counts))
        offset += size
    if offset != len(data["x"]) or checks != data["info"]["counts"]:
        raise ValueError("mismatched forecasts")
    counts["frames"] += len(data["ids"])
    return rows, data["x"]


class Backup:
    def __init__(self, folders, scale):
        stats = Counter()
        index, labels, depths, seeds, features = [], [], [], [], []
        offset = 0
        for folder in folders:
            rows, x = examples(folder, stats)
            for seed, depth, ids, y in rows:
                index.append(torch.tensor(ids) + offset)
                labels.append(torch.tensor(y))
                depths.append(depth)
                seeds.append(seed)
            features.append(x)
            offset += len(x)
        if not index:
            raise ValueError("no matched openings")
        self.raw = (torch.cat(features) / scale).clamp_(-8, 8)
        self.index = pad_sequence(index, batch_first=True, padding_value=-1)
        self.mask = self.index >= 0
        self.labels = pad_sequence(labels, batch_first=True)
        self.depth = torch.tensor(depths)
        self.seeds = torch.tensor(seeds)
        self.rows = torch.arange(len(self.depth))
        self.stats = dict(stats)

    def loss(self, pred, rows):
        mask = self.mask[rows]
        gap = (pred - self.labels[rows]).masked_fill(~mask, 0)
        centered = gap - gap.sum(1, keepdim=True) / mask.sum(1, keepdim=True)
        loss = F.smooth_l1_loss(centered, torch.zeros_like(gap), beta=0.03, reduction="none")
        return (loss * mask).sum(1) / mask.sum(1)

    @torch.no_grad()
    def metrics(self, model):
        estimate = model(self.raw).flatten()
        pred = estimate[self.index]
        y = self.labels.masked_fill(~self.mask, -torch.inf)
        best = y.amax(1)
        decisive = best - y.masked_fill(~self.mask, torch.inf).amin(1) > EPS
        pick = pred.masked_fill(~self.mask, -torch.inf).argmax(1)
        gap = best - y[self.rows, pick]
        result = {"loss": float(self.loss(pred, self.rows).mean())}
        for key, keep in [
            ("opening", decisive & (self.depth == 1)),
            ("middle", decisive & (self.depth > 1)),
        ]:
            seeds = self.seeds[keep]
            weights = map_weights(seeds)
            result[key] = {
                "groups": len(seeds),
                "maps": int(seeds.unique().numel()),
                "hit": float(weights @ (gap[keep] <= EPS).double()) if len(seeds) else None,
                "regret": float(weights @ gap[keep].double()) if len(seeds) else None,
            }
        return result


class Fit:
    def __init__(self, folders, scale):
        self.prefix = Backup(folders, scale)
        self.panel = Panel(combine([p / "value.pt" for p in folders]), scale)
        self.final = Objective(self.panel, "reply")
        self.visible = torch.where(self.panel.active & self.panel.labels["own"].isfinite())[0]
        if not set(self.prefix.seeds.tolist()).issubset(self.panel.maps):
            raise ValueError("unknown turn starts")

    def update(self, model, opt, batch, weight):
        model.train()
        order = self.final.rows[torch.randperm(len(self.final.rows))]
        for rows in order.split(batch):
            present = self.panel.present[rows]
            index = self.panel.index[rows][present]
            prefix = self.prefix
            subset = torch.randint(len(prefix.rows), (len(rows),))
            active = prefix.mask[subset]
            partial = prefix.index[subset][active]
            anchor = self.visible[torch.randint(len(self.visible), (len(rows),))]
            x = torch.cat((self.panel.x[index], prefix.raw[partial], self.panel.x[anchor]))
            end, step, own = model(x).flatten().split([len(index), len(partial), len(anchor)])
            final = end.new_zeros(present.shape).masked_scatter_(present, end)
            segment = step.new_zeros(active.shape).masked_scatter_(active, step)
            calibration = F.smooth_l1_loss(own, self.panel.labels["own"][anchor], beta=0.03)
            loss = (
                self.final.loss(final, rows).mean() + weight * prefix.loss(segment, subset).mean()
            )
            opt.zero_grad(set_to_none=True)
            (loss + 0.1 * calibration).backward()
            opt.step()

    @torch.no_grad()
    def assess(self, model):
        final = self.final.assess(model)
        own = self.panel.labels["own"][self.visible]
        pred = self.panel.predict(model)[self.visible]
        final["own_mae"] = float((pred - own).abs().mean())
        final["prefix"] = self.prefix.metrics(model)
        return final


def ranking(pred, labels, mask):
    # Each observed winner/loser pair pays its outcome gap when reversed.
    margins = pred[:, :, None] - pred[:, None, :]
    gaps = labels[:, :, None] - labels[:, None, :]
    pairs = mask[:, :, None] & mask[:, None, :] & (gaps > EPS)
    cost = gaps.clamp(0, 0.5) * 0.03 * F.softplus(-margins / 0.03)
    return (cost * pairs).sum((1, 2)) / pairs.sum((1, 2)).clamp_min(1)


class FinalRow(Fit):
    def __init__(self, folders, scale, model):
        super().__init__(folders, scale)
        end = []
        for folder in folders:
            data = torch.load(folder / "value.pt", map_location="cpu", weights_only=True, mmap=True)
            n = data["n"]
            used = data["paths"][torch.arange(len(n)), n.clamp_max(9), 0]
            end.append((n < 10) & (used == 10))
        completed = torch.cat(end)
        self.endpoints = self.visible[completed[self.visible]]
        if not len(self.endpoints):
            raise ValueError("no visible turn endpoints")
        del data
        trunk = model[:-1].eval()
        with torch.no_grad():
            self.panel.x, self.prefix.raw = [
                torch.cat([trunk(batch) for batch in x.split(4096)])
                for x in (self.panel.x, self.prefix.raw)
            ]
        self.parent = model[-1].weight.detach().clone()
        prefix = self.prefix
        upper = prefix.labels.masked_fill(~prefix.mask, -torch.inf).amax(1)
        lower = prefix.labels.masked_fill(~prefix.mask, torch.inf).amin(1)
        self.contests = torch.where(upper - lower > EPS)[0]
        if not len(self.contests):
            raise ValueError("no decisive segments")

    def update(self, model, opt, batch, weight):
        head = model[-1]
        prefix = self.prefix
        order = self.contests[torch.randperm(len(self.contests))]
        for rows in order.split(batch):
            idx = prefix.index[rows]
            values = head(prefix.raw[idx]).squeeze(-1)
            regret = ranking(values, prefix.labels[rows], prefix.mask[rows])
            sample = torch.randint(len(self.final.rows), (4 * len(rows),))
            root = self.final.rows[sample]
            forecast = head(self.panel.x[self.panel.index[root]]).squeeze(-1)
            calibration = self.final.loss(forecast, root).mean()
            sample = torch.randint(len(self.endpoints), (len(rows),))
            own = self.endpoints[sample]
            end = head(self.panel.x[own]).flatten()
            absolute = F.smooth_l1_loss(end, self.panel.labels["own"][own], beta=0.03)
            penalty = (head.weight - self.parent).square().sum()
            loss = weight * regret.mean() + calibration + 0.1 * absolute + 0.02 * penalty
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    @torch.no_grad()
    def assess(self, model):
        head = model[-1]
        result = super().assess(head)
        est = head(self.prefix.raw).flatten()
        r = self.contests
        value = ranking(est[self.prefix.index[r]], self.prefix.labels[r], self.prefix.mask[r])
        result["prefix"]["rank_loss"] = float(value.mean())
        result["head_shift"] = float((head.weight - self.parent).norm())
        chosen = self.endpoints
        own = self.panel.labels["own"][chosen]
        end = head(self.panel.x[chosen]).flatten()
        result["endpoints"] = len(chosen)
        result["endpoint_mae"] = float((end - own).abs().mean())
        return result


def selection(row):
    # Equal weight on choosing the opening, retaining partial plans, and the final reply gap.
    return (
        sum(
            (
                row["prefix"]["opening"]["regret"],
                row["prefix"]["middle"]["regret"],
                row["reply"]["opening"]["regret"],
            )
        )
        / 3
    )


def run(args):
    started = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model, state = readout(args.parent)
    folders = [STUDY / f"train{i:02d}" for i in range(1, args.blocks + 1)]

    def dataset(parts):
        if args.final_row:
            return FinalRow(parts, state["scale"], model)
        return Fit(parts, state["scale"])

    if args.final_row:
        model.requires_grad_(False)
        model[-1].weight.requires_grad_(True)
    train = dataset(folders)
    valid = dataset([STUDY / "valid"])
    check_split(state, train.panel.maps, valid.panel.maps)
    check_split({}, state.get("valid_maps", []), train.panel.maps)
    meta = {
        "parent": str(args.parent),
        "parent_sha256": digest(args.parent),
        "fit_maps": sorted(set(state["fit_maps"]) | set(train.panel.maps)),
        "valid_maps": sorted(set(state["valid_maps"]) | set(valid.panel.maps)),
        "target": "backup",
        "final_row": args.final_row,
        "seed": args.seed,
        "lr": args.lr,
        "prefix_weight": args.weight,
        "blocks": args.blocks,
        "counts": {"train": train.prefix.stats, "valid": valid.prefix.stats},
    }
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.005)
    best = float("inf")
    with (out / "metrics.jsonl").open("x") as log:
        for epoch in range(args.epochs + 1):
            if epoch:
                train.update(model, opt, 128, args.weight)
            train_stats = train.assess(model)
            valid_stats = valid.assess(model)
            metric = selection(valid_stats)
            row = {
                "epoch": epoch,
                "train": train_stats,
                "valid": valid_stats,
                "objective": metric,
                "elapsed_s": perf_counter() - started,
            }
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(epoch, metric, valid_stats["reply"]["opening"], valid_stats["prefix"], flush=True)
            if epoch == 0:
                baseline = row
            improved = not args.final_row or (
                valid_stats["prefix"]["opening"]["regret"]
                < baseline["valid"]["prefix"]["opening"]["regret"] - 1e-6
            )
            if metric < best - 1e-6 and (epoch == 0 or improved):
                best = metric
                selected = row
                torch.save(
                    dict(
                        meta,
                        model=model.state_dict(),
                        source="long1",
                        scale=state["scale"],
                        row=row,
                    ),
                    out / "readout.pt",
                )
            elif epoch - selected["epoch"] >= 3:
                break
    restored, checkpoint = readout(out / "readout.pt")
    if checkpoint["row"] != selected or valid.assess(restored) != selected["valid"]:
        raise ValueError("readout failed reload check")
    report = dict(
        meta,
        baseline=baseline,
        selected=selected,
        last_epoch=epoch,
        sha256=digest(out / "readout.pt"),
    )
    dump(out / "summary.json", report)
    print("selected", selected["epoch"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--blocks", choices=range(1, 13), type=int)
    parser.add_argument("--final-row", action="store_true")
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=48930)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=0.00006)
    parser.add_argument("--weight", type=float, default=0.25)
    args = parser.parse_args()
    if args.compare:
        if not args.source or args.blocks or args.parent or args.output:
            parser.error("--compare requires --source alone")
        previous = json.loads((args.compare / "summary.json").read_text())
        if previous["info"]["panel"] != digest(args.source):
            raise ValueError("unmatched reply panel")
        report = reply_comparison(
            args.source, args.compare / "choices.jsonl", args.compare / "opening.json"
        )
        print(json.dumps(report, allow_nan=False))
    else:
        if not args.blocks or not args.parent or not args.output or args.source:
            parser.error("fit requires --blocks, --parent and --output")
        run(args)


if __name__ == "__main__":
    main()
