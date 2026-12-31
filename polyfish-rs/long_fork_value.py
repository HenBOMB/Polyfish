"""Fit one long1 readout to same-start differences on visible, goal-equivalent lines."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from long_rank_train import RUN, regressor

EPS = 1e-5
DEFAULT = RUN / "readout.pt"


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readout(path):
    data = load(path)
    scale = data["scale"]
    if (
        data["source"] != "long1"
        or not torch.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("invalid long1 checkpoint")
    model = regressor(len(scale))
    model.load_state_dict(data["model"])
    return model.eval(), data


def combine(paths):
    chunks = [load(p) for p in paths]
    ids = torch.cat([d["ids"] for d in chunks])
    if ids.shape[1:] != (4,) or ids.unique(dim=0).size(0) != len(ids):
        raise ValueError("duplicate or malformed root IDs")
    keys = ("lengths", "seeds", "x", "n", "base", "score", "first", "y", "reply", "key")
    result = {k: torch.cat([d[k] for d in chunks]) for k in keys}
    if not torch.equal(ids[:, 0], result["seeds"]):
        raise ValueError("seed mismatch")
    return result


def map_weights(seeds):
    _, group, counts = seeds.unique(return_inverse=True, return_counts=True)
    return 1.0 / (counts[group].double() * len(counts))


class Panel:
    def __init__(self, data, scale):
        sizes = data["lengths"].long()
        self.seeds = data["seeds"].long()
        self.maps = sorted(set(self.seeds.tolist()))
        if sizes.shape != self.seeds.shape or not len(sizes) or sizes.min() < 1:
            raise ValueError("invalid root lengths")
        count = int(sizes.sum())
        for key in ("n", "base", "score", "y", "reply", "key"):
            if data[key].shape != (count,):
                raise ValueError(f"invalid {key} shape")
        if data["x"].shape != (count, len(scale)) or data["first"].shape != (count, 4):
            raise ValueError("invalid feature or opening shape")
        if not all(data[k].isfinite().all() for k in ("x", "base", "score")):
            raise ValueError("nonfinite model inputs")
        self.x = (data["x"].float() / scale).clamp_(-8, 8)
        self.lengths = sizes
        self.n = data["n"]
        self.score = data["score"].float()
        self.base = data["base"].float()
        self.first = data["first"]
        self.groups = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
        self.offset = sizes.cumsum(0) - sizes
        if not torch.equal(data["key"], data["key"][self.offset][self.groups]):
            raise ValueError("mixed goal keys at same start")
        self.labels = {"own": data["y"].float(), "reply": data["reply"].float()}
        self.index = self.offset[:, None] + torch.arange(int(sizes.max()))
        self.present = self.index < (self.offset + sizes)[:, None]
        self.index.masked_fill_(~self.present, 0)
        self.masks = {
            k: self.present & y[self.index].isfinite() for k, y in self.labels.items()
        }
        self.opening = self.first[self.index]
        same = (self.opening[:, None] == self.opening[:, :, None]).all(3)
        self.openings = {}
        for name, mask in self.masks.items():
            y = self.labels[name][self.index].masked_fill(~mask, -torch.inf)
            self.openings[name] = y[:, None].masked_fill(~same, -torch.inf).amax(2)
        self.active = self.n > 0

    def scores(self, prediction):
        return self.score + torch.where(self.active, prediction - self.base, 0.0)

    @torch.no_grad()
    def predict(self, model):
        return torch.cat([model(x).flatten() for x in self.x.split(4096)])

    def metrics(self, pred, name, *, by_map=None):
        if not torch.isfinite(pred).all():
            raise ValueError("nonfinite forecast")
        mask = self.masks[name]
        y = self.labels[name][self.index]
        truth = y.masked_fill(~mask, -torch.inf)
        best = truth.amax(1)
        decisive = best - y.masked_fill(~mask, torch.inf).amin(1) > EPS
        scores = self.scores(pred)[self.index].masked_fill(~mask, -torch.inf)
        pick = scores.argmax(1)
        rows = torch.arange(len(mask))
        opening = self.openings[name]
        opening_best = opening[rows, pick]
        contested = decisive & (
            best - opening.masked_fill(~mask, torch.inf).amin(1) > EPS
        )
        result = {
            "labels": int(mask.sum()),
            "multi": int((mask.sum(1) >= 2).sum()),
            "complete": int((decisive & (mask == self.present).all(1)).sum()),
        }
        for kind, keep, chosen in (
            ("plan", decisive, truth[rows, pick]),
            ("opening", contested, opening_best),
        ):
            seeds = self.seeds[keep]
            gap = best[keep] - chosen[keep]
            weights = map_weights(seeds)
            if by_map is not None and len(gap):
                by_map[name + "_" + kind] = {
                    seed: float(gap[seeds == seed].double().mean())
                    for seed in seeds.unique().tolist()
                }
            result[kind] = {
                "roots": len(gap),
                "maps": int(seeds.unique().numel()),
                "hit": float(weights @ (gap <= EPS).double()) if len(gap) else None,
                "regret": float(weights @ gap.double()) if len(gap) else None,
            }
        return result


class Objective:
    def __init__(self, panel, target):
        self.panel = panel
        self.valid = panel.masks[target]
        self.target = panel.labels[target][panel.index].nan_to_num()
        self.anchor = panel.labels["own"][panel.index].nan_to_num()
        self.anchor_mask = self.valid & panel.masks["own"] & panel.active[panel.index]
        self.rows = torch.where(
            (self.valid.sum(1) >= 2) & (panel.active[panel.index] & self.valid).any(1)
        )[0]
        if not len(self.rows):
            raise ValueError("no valid forks")

    def loss(self, pred, rows):
        idx = self.panel.index[rows]
        score = self.panel.score[idx] + torch.where(
            self.panel.active[idx], pred - self.panel.base[idx], 0.0
        )
        # Compare gaps at the same start, cancelling any shared cost of the reply.
        mask = self.valid[rows]
        residual = (score - self.target[rows]).masked_fill(~mask, 0)
        centered = residual - residual.sum(1, keepdim=True) / mask.sum(1, keepdim=True)
        pair = F.smooth_l1_loss(
            centered, torch.zeros_like(centered), reduction="none", beta=0.03
        )
        pair = (pair * mask).sum(1) / mask.sum(1)
        anchor = F.smooth_l1_loss(pred, self.anchor[rows], reduction="none", beta=0.03)
        observed = self.anchor_mask[rows]
        absolute = (anchor * observed).sum(1) / observed.sum(1).clamp_min(1)
        return pair + 0.2 * absolute

    @torch.no_grad()
    def mistake_weights(self, model):
        rows = self.rows
        parent = self.panel.scores(self.panel.predict(model))
        scores = parent[self.panel.index[rows]].masked_fill(
            ~self.valid[rows], -torch.inf
        )
        truth = self.target[rows].masked_fill(~self.valid[rows], -torch.inf)
        chosen = truth.gather(1, scores.argmax(1, keepdim=True)).squeeze(1)
        gap = truth.amax(1) - chosen
        errors = gap[gap > EPS]
        cutoff = float(errors.quantile(0.75)) if len(errors) else 1.0
        weights = torch.ones(len(self.panel.seeds))
        weights[rows] += 3 * torch.where(gap > EPS, (gap / cutoff).clamp_max(1), 0.0)
        weights[rows] /= weights[rows].mean()
        return weights, {
            "positive": len(errors),
            "roots": len(rows),
            "q75": cutoff,
            "boost_limit": 4,
        }

    def update(self, model, opt, batch, weights=None):
        model.train()
        order = self.rows[torch.randperm(len(self.rows))]
        for rows in order.split(batch):
            present = self.panel.present[rows]
            index = self.panel.index[rows][present]
            value = model(self.panel.x[index]).flatten()
            pred = value.new_zeros(present.shape).masked_scatter_(present, value)
            opt.zero_grad(set_to_none=True)
            loss = self.loss(pred, rows)
            if weights is not None:
                loss = loss * weights[rows]
            loss.mean().backward()
            opt.step()

    @torch.no_grad()
    def assess(self, model):
        panel = self.panel
        pred = panel.predict(model.eval())
        loss = self.loss(pred[panel.index[self.rows]], self.rows)
        return {
            "loss": float(loss.mean()),
            "roots": len(self.rows),
            "maps": len(panel.maps),
            **{name: panel.metrics(pred, name) for name in panel.labels},
        }


def selection(metrics, target):
    plan = metrics[target]["plan"]["regret"]
    opening = metrics[target]["opening"]["regret"]
    if plan is None:
        raise ValueError("no decisive validation forks")
    return (plan + opening) / 2 if opening is not None else plan


def check_split(checkpoint, train_maps, heldout_maps):
    old = set(checkpoint.get("fit_maps", []))
    if (old | set(train_maps)).intersection(heldout_maps):
        raise ValueError("map overlap between fitting and held-out labels")


def dump(path, result):
    with path.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)


def paired(before, after):
    if before.keys() != after.keys():
        raise ValueError("unmatched map samples")
    results = {}
    rng = torch.Generator().manual_seed(4158)
    for metric, base in before.items():
        new = after[metric]
        if new.keys() != base.keys():
            raise ValueError("map identities differ")
        delta = torch.tensor([new[k] - base[k] for k in base], dtype=torch.float64)
        draws = torch.randint(len(delta), (10000, len(delta)), generator=rng)
        means = delta[draws].mean(1)
        results[metric] = {
            "maps": len(delta),
            "delta": float(delta.mean()),
            "ci95": means.quantile(means.new_tensor([0.025, 0.975])).tolist(),
        }
    return results


def evaluate(paths, caches, output):
    data = combine(caches)
    report = {}
    for i, path in enumerate(paths):
        model, state = readout(path)
        panel = Panel(data, state["scale"])
        check_split(state, state.get("valid_maps", []), panel.maps)
        pred = panel.predict(model)
        by_map = {}
        report[str(path)] = {
            "epoch": state["row"]["epoch"],
            "sha256": digest(path),
            "maps": panel.maps,
            **{key: panel.metrics(pred, key, by_map=by_map) for key in panel.labels},
        }
        if not i:
            baseline = by_map
        else:
            report[str(path)]["regret_vs_first"] = paired(baseline, by_map)
    dump(output / "test.json", report)
    print(json.dumps(report, allow_nan=False), flush=True)


def fit(args):
    started = perf_counter()
    torch.manual_seed(args.seed)
    model, state = readout(args.parent)
    train, valid = [
        Panel(combine(paths), state["scale"]) for paths in (args.train, args.valid)
    ]
    check_split(state, train.maps, valid.maps)
    check_split({}, state.get("valid_maps", []), train.maps)
    train_obj, valid_obj = [Objective(d, args.target) for d in (train, valid)]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.005)
    meta = {
        "parent": str(args.parent),
        "parent_sha256": digest(args.parent),
        "train": list(map(str, args.train)),
        "valid": list(map(str, args.valid)),
        "fit_maps": sorted(set(state.get("fit_maps", [])) | set(train.maps)),
        "valid_maps": sorted(set(state.get("valid_maps", [])) | set(valid.maps)),
        "target": args.target,
        "lr": args.lr,
        "seed": args.seed,
        "batch": args.batch,
        "patience": args.patience,
        "epochs": args.epochs,
    }
    boost = None
    if getattr(args, "mistakes", False):
        boost, meta["mistakes"] = train_obj.mistake_weights(model)
    output = args.output / "readout.pt"
    best = float("inf")
    reason = "budget"
    with (args.output / "metrics.jsonl").open("x") as log:
        for epoch in range(args.epochs + 1):
            if epoch:
                train_obj.update(model, opt, args.batch, boost)
            train_stats = train_obj.assess(model)
            valid_stats = valid_obj.assess(model)
            metric = selection(valid_stats, args.target)
            row = {
                "epoch": epoch,
                "train": train_stats,
                "valid": valid_stats,
                "objective": metric,
                "elapsed_s": perf_counter() - started,
            }
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(epoch, train_stats["loss"], valid_stats["loss"], metric, flush=True)
            if not epoch:
                baseline = row
            if metric < best - 1e-6:
                best = metric
                selected = row
                torch.save(
                    dict(
                        meta,
                        source="long1",
                        scale=state["scale"],
                        model=model.state_dict(),
                        row=row,
                    ),
                    output,
                )
            elif epoch - selected["epoch"] >= args.patience:
                reason = "stall" if metric == best else "regression"
                break
    restored, saved = readout(output)
    if saved["row"] != selected or valid_obj.assess(restored) != selected["valid"]:
        raise ValueError("checkpoint failed reload check")
    summary = dict(
        meta,
        baseline=baseline,
        selected=selected,
        last_epoch=epoch,
        reason=reason,
        sha256=digest(output),
    )
    dump(args.output / "summary.json", summary)
    print("selected", selected["epoch"], output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path)
    parser.add_argument("--valid", nargs="+", type=Path)
    parser.add_argument("--test", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=DEFAULT)
    parser.add_argument("--target", choices=("own", "reply"), default="reply")
    parser.add_argument("--evaluate", type=Path, nargs="+")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=48930)
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument(
        "--mistakes",
        action="store_true",
        help="Upweight high-regret training choices by the parent.",
    )
    args = parser.parse_args()
    if args.evaluate and (not args.test or args.train or args.valid):
        parser.error("--evaluate requires --test alone")
    if not args.evaluate and not (args.train and args.valid):
        parser.error("fit requires --train and --valid")
    if min(args.epochs, args.patience, args.batch, args.threads) < 1 or args.lr <= 0:
        parser.error("positive training parameters required")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.evaluate:
        evaluate(args.evaluate, args.test, args.output)
    else:
        fit(args)
        if args.test:
            evaluate([args.parent, args.output / "readout.pt"], args.test, args.output)


if __name__ == "__main__":
    main()
