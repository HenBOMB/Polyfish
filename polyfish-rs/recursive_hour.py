"""Measured continuations of the action simulator in a separate checkpoint directory."""

import json
import math
import time
from collections import Counter
from functools import lru_cache

import numpy as np
import torch

from recursive_data import OUT, load
from recursive_eval import initial, next_step
from recursive_fit import objective, samples
from recursive_hour_data import RUN
from recursive_model import Dataset, System
from recursive_unit_rule_fit import update
from world_pilot_fast_experiment import ACTIONS

WEIGHT = 0.11335453660616941


@lru_cache(maxsize=1)
def previous_rules():
    selection = json.loads((OUT / "unit_memory/rule_fit.json").read_text())["selection"]
    return update(torch.tensor(selection))


def modules(s):
    return s.fast + [s.units]


def weights(s):
    return [layer.state_dict() for layer in modules(s)]


def apply(s, state):
    for layer, tensors in zip(modules(s), state, strict=True):
        layer.load_state_dict(tensors)
    return s


def system(dev="cpu", name="combined2"):
    s = System(dev).fitted("combined2")
    if name != "combined2":
        apply(s, torch.load(RUN / f"{name}.pt", map_location="cpu", weights_only=True))
    return s


def atomic_save(value, file):
    tmp = file.with_suffix(".writing")
    torch.save(value, tmp)
    tmp.replace(file)


def paths_for(name):
    if name == "base":
        return load("train")
    return load("train", RUN / name)


def heldout(s, folder=OUT, split="validation"):
    paths = sorted([p for p in load(split, folder) if len(p[5]) >= 5], key=lambda p: -len(p[5]))
    return Dataset(s, [(*p[:4], p[4][:11], p[5][:10], p[6][:11]) for p in paths])


def advance(s, state, code):
    result = next_step(s, state, code)
    previous_rules()(state[2], result[2], code)
    return result


def success(got, truth):
    known = truth.flags[:, 3] > 0.5
    fields = [((a == b) | ~known).flatten(1).all(1) for a, b in zip(got.categories, truth.categories)]
    road = (((got.flags[:, 0] > .5) == (truth.flags[:, 0] > .5)) | ~known).flatten(1).all(1)
    occupied = known & (truth.categories[2] != 0)
    return fields[2] & fields[3], torch.stack(fields).all(0) & road, occupied


@torch.no_grad()
def behavior(s, data, step=advance):
    result, failures = {}, Counter()
    for depth in (5, 10):
        roots = data.start_indices[data.windows[depth]]
        state = initial(data, roots)
        clean = torch.ones(len(roots), dtype=torch.bool)
        for t in range(depth):
            code = data.by_frame[roots + t]
            state = step(s, state, code)
            pred, truth = state[2], data.obs.at(roots + t + 1)
            exact, layout, occupied = success(pred, truth)
            if depth == 5:
                failures.update(ACTIONS[k] for k in code[clean & ~exact, 0].tolist())
                if not t:
                    result["d1"] = float(exact.float().mean())
            clean &= exact
        result.update({
            f"n{depth}": len(roots), f"d{depth}": float(exact.float().mean()),
            f"clean{depth}": float(clean.float().mean()), f"layout{depth}": float(layout.float().mean()),
            f"hp{depth}": float((pred.hp - truth.hp).abs()[occupied].mean()),
            f"stars{depth}": float((pred.economy[:, 0] - truth.economy[:, 0]).abs().mean() * 30),
            f"h{depth}": float((state[0] - data.h[roots + depth]).square().mean().sqrt()),
            f"z{depth}": float((state[1] - data.z[roots + depth]).square().mean().sqrt()),
        })
    result["misses"] = dict(failures)
    return result


def rank(m):
    return (0.50 * m["d5"] + 0.20 * m["clean5"] + 0.10 * m["d10"] + 0.10 * m["layout5"]
            + 0.05 * m["layout10"] + 0.05 * m["clean10"] - 0.1 * m["hp5"])


def batches(data):
    random = np.random.default_rng(86401)
    return [(d, samples(data, d, 32, random)) for d in (1, 3, 5, 10) for _ in range(2)]


def append(name, record):
    print(name, json.dumps(record, allow_nan=False), flush=True)
    with (RUN / f"{name}.jsonl").open("a") as out:
        print(json.dumps(record, allow_nan=False), file=out)


def measure(name, s, layers, loss, evaluate, lr, every, checks, patience, meta, save=None, budget=None):
    if (RUN / f"{name}.jsonl").exists():
        raise FileExistsError(name)
    params = [p for layer in layers for p in layer.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    sync = torch.mps.synchronize if s.dev == "mps" else lambda: None
    wall = time.time()
    active, best_score, last = 0., -math.inf, 0
    for check in range(checks + 1):
        train = None
        if check:
            losses = []
            sync()
            start = time.monotonic()
            for i in range(every):
                opt.zero_grad(set_to_none=True)
                value = loss()
                value.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                losses.append(value.detach())
            sync()
            active += time.monotonic() - start
            train = float(torch.stack(losses).mean())
            if not math.isfinite(train):
                raise ValueError(f"{name} nonfinite")
        with torch.no_grad():
            metrics = evaluate()
        score = rank(metrics)
        if not check:
            base = metrics
        guard = (metrics["d5"] >= base["d5"] - .005 and metrics["d1"] >= base["d1"] - .01
                 and metrics["clean5"] >= base["clean5"] - .01 and metrics["hp5"] <= base["hp5"] + .004)
        if score > best_score and guard:
            best_score, last = score, check
            atomic_save(save() if save else weights(s), RUN / f"{name}.pt")
        append(name, dict(step=check * every, best=last * every, lr=lr, train=train, active=active,
                          start=wall, end=time.time(), rank=score, guard=guard, **meta, **metrics))
        if budget is not None and active >= budget:
            break
        if check - last >= patience or (check > 1 and metrics["val"] > base["val"] * 1.08):
            break
    return last


def control(name, resume, sources, lr, every, checks, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    s, mirror = system("mps", resume), system()
    s.enable(s.fast)
    train = [Dataset(s, paths_for(k)) for k in sources]
    val, panel = Dataset(s, load("validation")), heldout(mirror)
    queries = batches(val)

    def loss():
        data = train[rng.integers(len(train))]
        d = int(rng.choice([1, 3, 5, 8, 10], p=[.15, .20, .25, .20, .20]))
        latent, field = objective(s, data, samples(data, d, 32, rng), d, True)
        return latent + WEIGHT * field

    def evaluate():
        apply(mirror, weights(s))
        l, b = torch.stack([torch.stack(objective(s, val, ids, d, True)) for d, ids in queries]).mean(0).tolist()
        return dict(val=l + WEIGHT * b, latent=l, board=b, **behavior(mirror, panel))

    return measure(name, s, s.fast, loss, evaluate, lr, every, checks, 3,
                   {"resume": resume, "sources": sources, "seed": seed})


if __name__ == "__main__":
    torch.set_num_threads(4)
    control("control", "combined2", ["base"], .00005, 200, 8, 1927)
    control("extra", "combined2", ["train0", "base"], .00005, 200, 8, 1927)
