"""Conservative long1 ranking pilot on same-goal exchanges, using CPU only."""

import json
from time import perf_counter

import torch
from torch.nn import functional as F

from long_fork_value import (
    DEFAULT,
    EPS,
    RUN,
    Objective,
    Panel,
    check_split,
    combine,
    digest,
    dump,
    load,
    paired,
    readout,
)

STUDY = RUN / "fork_study"
TRAIN = [STUDY / f"train{i:02d}/value.pt" for i in range(1, 7)]
VALID = STUDY / "valid/value.pt"
C1 = STUDY / "c1/reply/readout.pt"
OUTPUT = STUDY / "r1/reply"
SETTINGS = {
    "seed": 48931,
    "lr": 5e-5,
    "batch": 256,
    "epochs": 10,
    "patience": 3,
    "weight_decay": 0.005,
    "temperature": 0.08,
    "cap": 0.6,
    "beta": 0.025,
    "unsupported_anchor": 1.5,
    "labelled_anchor": 0.2,
    "drift_limit": 0.07,
    "own_limit": 0.0005,
    "tolerance": EPS,
    "selection": "minimum equal-map reply opening regret within drift and own regret limits",
}


class Rank(Objective):
    def __init__(self, panel, original):
        self.panel = panel
        self.rows = torch.arange(len(panel.lengths))
        idx = panel.index
        self.original = original[idx]
        # Cache reply labels require a complete legal exchange and the best realized goal.
        eligible = panel.masks["reply"] & panel.masks["own"]
        reply = panel.labels["reply"][idx].masked_fill(~eligible, 0)
        distinct = (panel.opening[:, :, None] != panel.opening[:, None, :]).any(-1)
        gap = reply[:, :, None] - reply[:, None, :]
        use = distinct & eligible[:, :, None] & eligible[:, None, :] & (gap > EPS)
        self.weights = gap.clamp_max(SETTINGS["cap"]).masked_fill(~use, 0)
        self.count = use.sum((1, 2))
        if not self.count.any():
            raise ValueError("no decisive openings")
        self.anchor = torch.where(
            eligible, SETTINGS["labelled_anchor"], SETTINGS["unsupported_anchor"]
        ) * (panel.present & panel.active[idx])

    def loss(self, pred, rows):
        p = self.panel
        idx = p.index[rows]
        scores = p.score[idx] + torch.where(p.active[idx], pred - p.base[idx], 0.0)
        margins = scores[:, None, :] - scores[:, :, None]
        penalty = F.softplus(margins / SETTINGS["temperature"])
        ranking = (self.weights[rows] * penalty).sum((1, 2)) / self.count[
            rows
        ].clamp_min(1)
        deviation = F.smooth_l1_loss(
            pred, self.original[rows], reduction="none", beta=SETTINGS["beta"]
        )
        return ranking + (self.anchor[rows] * deviation).sum(1) / p.lengths[rows]

    @torch.no_grad()
    def training_loss(self, model):
        forecasts = self.panel.predict(model.eval())
        return float(self.loss(forecasts[self.panel.index], self.rows).mean())


def choices(panel, pred):
    scores = panel.scores(pred)[panel.index].masked_fill(~panel.present, -torch.inf)
    return panel.offset + scores.argmax(1)


def drift(panel, baseline, current, turns):
    switch = (panel.first[baseline] != panel.first[current]).any(1)
    y = panel.labels["reply"]
    known = y[baseline].isfinite() & y[current].isfinite()
    matched = switch & known
    delta = y[current[matched]] - y[baseline[matched]]
    delta[delta.abs() <= EPS] = 0
    return {
        "roots": len(switch),
        "changed": int(switch.sum()),
        "both_measured": int(matched.sum()),
        "unsupported": int((switch & ~known).sum()),
        "changed_turns": int(turns[switch].unique().numel()),
        "unsupported_turns": int(turns[switch & ~known].unique().numel()),
        "better": int((delta > 0).sum()),
        "worse": int((delta < 0).sum()),
        "tied": int((delta == 0).sum()),
        "net_reply_delta": float(delta.double().sum()),
        "net_per_common_root": float(delta.double().mean()) if len(delta) else None,
    }


def allowed(metrics, baseline):
    changes = metrics["drift"]
    return (
        changes["unsupported"] <= changes["roots"] * SETTINGS["drift_limit"]
        and metrics["own"]["opening"]["regret"]
        <= baseline["own"]["opening"]["regret"] + SETTINGS["own_limit"]
    )


def fit():
    torch.set_num_threads(2)
    torch.manual_seed(SETTINGS["seed"])
    model, state = readout(DEFAULT)
    other, previous = readout(C1)
    if not torch.equal(previous["scale"], state["scale"]):
        raise ValueError("incompatible feature scaling")
    valid = Panel(combine([VALID]), state["scale"])
    train = Panel(combine(TRAIN), state["scale"])
    check_split(state, train.maps, valid.maps)
    check_split({}, state.get("valid_maps", []), train.maps)
    check_split(previous, [], valid.maps)
    objective = Rank(train, train.predict(model))
    turns = load(VALID)["ids"][:, :3].unique(dim=0, return_inverse=True)[1]
    original = choices(valid, valid.predict(model))

    def evaluate(net):
        prediction = valid.predict(net.eval())
        by_map = {}
        metrics = {
            horizon: valid.metrics(prediction, horizon, by_map=by_map)
            for horizon in valid.labels
        }
        metrics["drift"] = drift(valid, original, choices(valid, prediction), turns)
        return metrics, by_map

    meta = {
        "settings": SETTINGS,
        "parent": str(DEFAULT),
        "parent_sha256": digest(DEFAULT),
        "comparator_sha256": digest(C1),
        "train": list(map(str, TRAIN)),
        "valid": [str(VALID)],
        "cache_sha256": {str(path): digest(path) for path in [*TRAIN, VALID]},
        "fit_maps": sorted(set(train.maps) | set(state.get("fit_maps", []))),
        "valid_maps": sorted(set(valid.maps) | set(state.get("valid_maps", []))),
        "target": "reply",
        "source": "long1",
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "training_roots": len(train.lengths),
        "training_pairs": int(objective.count.sum()),
        "decisive_training_roots": int((objective.count > 0).sum()),
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    dump(OUTPUT / "settings.json", meta)
    baseline, before = evaluate(model)
    prior, c1_maps = evaluate(other)
    best = float("inf")
    path = OUTPUT / "readout.pt"
    opt = torch.optim.AdamW(
        model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"]
    )
    started = perf_counter()
    with (OUTPUT / "metrics.jsonl").open("x") as log:
        for epoch in range(SETTINGS["epochs"] + 1):
            if epoch:
                objective.update(model, opt, SETTINGS["batch"])
            metrics, _ = evaluate(model)
            regret = metrics["reply"]["opening"]["regret"]
            row = {
                "epoch": epoch,
                "train": {"loss": objective.training_loss(model)},
                "valid": metrics,
                "objective": regret,
                "eligible": allowed(metrics, baseline),
                "elapsed_s": perf_counter() - started,
            }
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                epoch,
                row["train"]["loss"],
                regret,
                metrics["drift"]["unsupported"],
                flush=True,
            )
            if row["eligible"] and regret < best - 1e-6:
                best, selected = regret, row
                torch.save(
                    dict(meta, scale=state["scale"], model=model.state_dict(), row=row),
                    path,
                )
            elif epoch - selected["epoch"] >= SETTINGS["patience"]:
                break
    restored, saved = readout(path)
    after, fitted = evaluate(restored)
    if saved["row"] != selected or after != selected["valid"]:
        raise ValueError("checkpoint failed round trip")
    dump(
        OUTPUT / "summary.json",
        dict(
            meta,
            baseline=baseline,
            c1_reply=prior,
            selected=selected,
            last_epoch=epoch,
            vs_baseline=paired(before, fitted),
            vs_c1_reply=paired(c1_maps, fitted),
            sha256=digest(path),
        ),
    )
    print("selected", selected["epoch"], path, flush=True)


if __name__ == "__main__":
    fit()
