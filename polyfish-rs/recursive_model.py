"""Shared fit for the routed one-action model, frozen readouts and token transitions."""

from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from recursive_data import OUT, load
from recursive_pretrain import optimize
from world_pilot_bottom_up import ARM, Readout, load_checkpoint, weighted_mean
from world_pilot_fast_experiment import (
    FAST_MODULES,
    SpatialRoutes,
    decoded,
    predict,
    prepare,
    training_loss,
)
from world_pilot_graph_input import make_model
from world_pilot_settlement_experiment import train_on_batch
from world_pilot_settlements import SettlementTransition, encode_settlements
from world_pilot_star_head import StarReadout
from world_pilot_unit_experiment import attack_data, forward
from world_pilot_units import UnitTransition, unit_context

DEV = "mps"


def restore(modules, name):
    weights = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
    for m, w in zip(modules, weights, strict=True):
        m.load_state_dict(w)


class System:
    def __init__(self, dev=DEV):
        self.dev = dev
        self.model, self.read = make_model(ARM, "own"), Readout()
        load_checkpoint(OUT / "representation.pt", self.model, self.read, "cpu")
        self.routes = SpatialRoutes()
        self.stars = StarReadout(self.model.economy_decoder, 256, "discrete")
        self.city, self.units = SettlementTransition(), UnitTransition()
        self.modules = [self.model, self.read, self.routes, self.stars, self.city, self.units]
        self.fast = [getattr(self.model, name) for name in FAST_MODULES] + [self.routes]
        for m in self.modules:
            m.eval().to(dev).requires_grad_(False)

    def fitted(self, branch="baseline"):
        for layers, name in [
            ([self.stars], "stars"),
            (self.fast, "single"),
            ([self.city], "city"),
            ([self.units], "units"),
        ]:
            restore(layers, name)
        if branch != "baseline":
            restore(self.fast, branch)
        return self

    def enable(self, layers):
        for m in self.modules:
            m.requires_grad_(False)
        for m in layers:
            m.requires_grad_(True)


class Dataset:
    def __init__(self, sys, paths):
        dev = sys.dev
        self.paths = paths
        self.frames = [f for p in paths for f in p[4]]
        self.start_indices = np.cumsum([0] + [len(p[4]) for p in paths[:-1]])
        self.obs, (self.h, self.z) = prepare(sys.model, self.frames, dev)
        self.id = np.concatenate(
            [np.arange(start, start + len(p[5])) for start, p in zip(self.start_indices, paths)]
        )
        self.moves = torch.tensor([m for p in paths for m in p[5]], device=dev)
        self.idx = torch.tensor(self.id, device=dev)
        self.windows = {}
        for d in range(1, 11):
            self.windows[d] = np.asarray([i for i, p in enumerate(paths) if len(p[5]) >= d])
        self.by_frame = torch.zeros(len(self.frames), 4, device=dev, dtype=torch.long)
        self.by_frame[self.idx] = self.moves
        if not (torch.isfinite(self.h).all() and torch.isfinite(self.z).all()):
            raise ValueError("invalid encoder cache")

    def panel(self, rows):
        start = self.idx[rows]
        target = start + 1
        return SimpleNamespace(
            before=self.obs.at(start),
            after=self.obs.at(target),
            start=(self.h[start], self.z[start]),
            end=(self.h[target], self.z[target]),
            codes=self.moves[rows],
            owners=torch.arange(len(rows), device=self.h.device),
        )


def star_fit(s, train, val):
    s.enable([s.stars])

    def batch(data, ids):
        z = data.z[ids]
        truth = (data.obs.economy[ids, 0] * 30).round()
        return s.stars.loss(z, truth), (s.stars(z) - truth).abs().mean()

    rng = np.random.default_rng(952)
    ids = torch.tensor(rng.choice(len(val.z), 1024), device=s.dev)

    def score():
        loss, mae = batch(val, ids)
        return {"score": float(mae), "val": float(loss)}

    optimize(
        "stars",
        [s.stars],
        lambda: batch(train, torch.tensor(rng.choice(len(train.z), 128), device=s.dev))[0],
        score,
        1000,
        200,
        0.0005,
    )


def one_step(s, train, val):
    s.enable(s.fast)
    rng = np.random.default_rng(938)
    m, r = s.model, s.read

    def loss(panel, ids):
        return training_loss(
            m,
            r,
            s.routes,
            panel,
            ids,
            preserve=4.0,
            known_tiles_only=True,
            structure_preserve=1.0,
            star_readout=s.stars,
            star_weight=0.2,
            field_preserve=0.2,
        )

    panel = train.panel(torch.arange(len(train.idx), device=s.dev))
    check = val.panel(torch.tensor(rng.choice(len(val.idx), 768, replace=False), device=s.dev))

    def score():
        losses, exact, stars, hp = [], [], [], []
        for ids in torch.arange(len(check.codes), device=s.dev).split(128):
            losses.append(loss(check, ids))
            h, z = predict(m, s.routes, check.start[0][ids], check.start[1][ids], check.codes[ids])
            got = decoded(m, r, h, z, s.stars)
            want = check.after.at(ids)
            known = want.flags[:, 3] > 0.5
            right = (got.categories[2] == want.categories[2]) & (got.categories[3] == want.categories[3])
            exact.append((right | ~known).flatten(1).all(1).float().mean())
            stars.append((got.economy[:, 0] - want.economy[:, 0]).abs().mean() * 30)
            hp.append(weighted_mean((got.hp - want.hp).abs(), known & (want.categories[2] != 0)))
        val_loss, units, balance, health = [float(torch.stack(t).mean()) for t in (losses, exact, stars, hp)]
        return {"score": val_loss, "val": val_loss, "units": units, "stars": balance, "hp": health}

    optimize(
        "single",
        s.fast,
        lambda: loss(panel, torch.tensor(rng.choice(len(train.idx), 96), device=s.dev)),
        score,
        2400,
        300,
        0.001,
    )


def tokens(s, train, val):
    s.enable([s.city])

    def sample(data):
        cap = (data.moves[:, 0] == 3).nonzero().flatten()
        other = torch.arange(len(data.moves), device=s.dev)[::5]
        return data.panel(torch.cat([cap, other]).unique())

    a, b = sample(train), sample(val)

    def city(data, rows):
        return train_on_batch(s.city, s.model, s.routes, data, rows)

    def city_val():
        loss = torch.stack(
            [city(b, rows) for rows in torch.arange(len(b.codes), device=s.dev).split(256)]
        ).mean()
        h, _ = predict(s.model, s.routes, *b.start, b.codes)
        got = s.city(encode_settlements(b.before), b.start[0], h, b.codes).decode()
        change = b.before.categories[4] != b.after.categories[4]
        error = got != b.after.categories[4]
        return {
            "score": float((error & change).sum() * 10 + (error & ~change).sum()) + 0.01 * float(loss),
            "val": float(loss),
            "miss": int((error & change).sum()),
            "changes": int(change.sum()),
            "false_edits": int((error & ~change).sum()),
        }

    optimize(
        "city",
        [s.city],
        lambda: city(a, torch.randint(len(a.codes), (96,), device=s.dev)),
        city_val,
        800,
        100,
    )
    s.enable([s.units])

    def attacks(data):
        ids = (data.moves[:, 0] == 1).nonzero().flatten()
        frames = [data.frames[i] for i in data.id[ids.cpu().numpy()]]
        return attack_data(s.model, s.routes, data.panel(ids), unit_context(frames, s.dev))

    tr, va = attacks(train), attacks(val)
    print("attack counts", len(tr[1]), len(va[1]), flush=True)

    def objective(data, rows):
        logits, hp = forward(s.units, data[0], rows)
        loss = F.cross_entropy(logits, data[1][rows]) + 6 * F.smooth_l1_loss(hp, data[2][rows], beta=0.05)
        return loss, (logits.argmax(1) == data[1][rows]).float().mean()

    def unit_val():
        v, acc = objective(va, torch.arange(len(va[1]), device=s.dev))
        return {"score": 1 - float(acc) + 0.01 * float(v), "val": float(v), "combat": float(acc)}

    optimize(
        "units",
        [s.units],
        lambda: objective(tr, torch.randint(len(tr[1]), (128,), device=s.dev))[0],
        unit_val,
        1800,
        150,
        patience=4,
    )


if __name__ == "__main__":
    torch.manual_seed(427)
    s = System()
    train, val = [Dataset(s, load(part)) for part in ("train", "validation")]
    for stage, name, modules in [(star_fit, "stars", [s.stars]), (one_step, "single", s.fast)]:
        if (OUT / f"{name}.done").exists():
            restore(modules, name)
        else:
            stage(s, train, val)
            (OUT / f"{name}.done").touch()
    tokens(s, train, val)
