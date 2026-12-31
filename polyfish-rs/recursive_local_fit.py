"""Train the combat part of the structured transition and validate recursive outputs."""

import sys
import time
from types import SimpleNamespace

import torch

from recursive_hour import measure
from recursive_hour_data import RUN, load
from recursive_local import Local, attacks, battle_loss, edits, fit_rules, view


def combine(shards):
    return [torch.cat(a) for a in zip(*shards)]


def prepare(names):
    for name in names:
        if name.startswith("train"):
            while not (RUN / name / "train_paths.json").exists():
                time.sleep(2)
        pair = edits(name)
        data = attacks(pair)
        print(name, len(pair[0]), len(data[0]), flush=True)
        torch.save(data, RUN / f"combat_{name}.pt")


def arrays(names):
    return combine([torch.load(RUN / f"combat_{k}.pt", map_location="cpu", weights_only=True) for k in names])


def panel(paths, d):
    paths = [p for p in paths if len(p[5]) >= d]
    def states(i):
        parts = []
        for j in range(0, len(paths), 256):
            frames = [p[4][i] for p in paths[j:j+256]]
            parts.append(view(frames))
        return torch.cat(parts)
    code = torch.tensor([p[5][:d] for p in paths])
    known = torch.tensor([p[4][0][0][38*121:39*121].tolist() for p in paths]) > .5
    return states(0), code, known, [states(i+1) for i in range(d)]


@torch.no_grad()
def metrics(model, block):
    start, code, known, labels = block
    current = start
    d = len(labels)
    result = {}
    clean = torch.ones(len(start), dtype=torch.bool)
    for i, truth in enumerate(labels):
        current = model(current, code[:, i])
        error = (current[:, :, :7] != truth[:, :, :7]) & known.unsqueeze(-1)
        exact = ~error[:, :, 2:4].flatten(1).any(1)
        if i == 0 and d == 5:
            result["d1"] = float(exact.float().mean())
        clean &= exact
    occupied = known & (truth[:, :, 2] != 0)
    return {**result, f"n{d}": len(code), f"d{d}": float(exact.float().mean()),
            f"clean{d}": float(clean.float().mean()), f"layout{d}": float((~error.flatten(1).any(1)).float().mean()),
            f"hp{d}": float((current[:, :, 7] - truth[:, :, 7]).abs()[occupied].mean())}


def fit(name, resume, sources, lr, every, checks, seed):
    torch.manual_seed(seed)
    train = arrays(sources)
    val = arrays(["validation"])
    if resume:
        model = Local.restore(RUN / f"{resume}.pt")
        model.net.requires_grad_(True)
    else:
        samples = combine([edits(k) for k in sources[:4]])
        model = Local(fit_rules(samples))
    paths = load("validation")
    va = [panel(paths, d) for d in (5, 10)]

    def loss():
        indices = torch.randint(len(train[0]), (384,))
        return battle_loss(model.net, [t[indices] for t in train])

    def evaluate():
        logits, hp = model.net(*val[:2])
        acc = float((logits.argmax(1) == val[2]).float().mean())
        return dict(val=float(battle_loss(model.net, val)), attack=acc,
                    **metrics(model, va[0]), **metrics(model, va[1]))

    return measure(name, SimpleNamespace(dev="cpu"), [model.net], loss, evaluate, lr, every, checks, 4,
                   {"resume": resume, "sources": sources, "seed": seed, "n_train": len(train[0])}, model.state_dict)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2:])
    elif sys.argv[1] == "fit":
        parent = None
        for j, rate in enumerate([.0015, .0008, .00035]):
            sources = ["base"] + [f"train{k}" for k in range(6 * (j + 1))]
            for source in sources:
                while not (RUN / f"combat_{source}.pt").exists():
                    time.sleep(2)
            name = f"battle{j}"
            step = fit(name, parent, sources, rate, 1000, 15, 578+j)
            if step:
                parent = name
            else:
                print("No gain", name)
                break
