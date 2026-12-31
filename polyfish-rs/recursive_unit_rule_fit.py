"""Fit a categorical unit update from replay transitions and test it inside frozen rollouts."""

import json

import numpy as np
import torch

from recursive_audit import ci
from recursive_data import OUT, load
from recursive_model import Dataset, System
from recursive_unit_memory import FRESH, records, run
from world_pilot_bottom_up import labels
from world_pilot_fast_experiment import ACTIONS
from world_pilot_graph import BOARD, VISIBILITY
from world_pilot_graph_data import stack
from world_pilot_graph_train import board

KEEP, CLEAR, COPY_SOURCE, DECODE = range(4)
ROLES = ("other", "source", "destination", "both")
OPS = ("keep", "clear", "copy_source", "decode")


def keys(code):
    tiles = torch.arange(BOARD)
    src, dst = code[:, 1:3].unbind(1)
    role = (src[:, None] == tiles).long() + 2 * (dst[:, None] == tiles)
    return code[:, :1] * len(ROLES) + role


def counts(split):
    paths = load(split)
    pairs = [(p[4][i], p[4][i + 1], a) for p in paths for i, a in enumerate(p[5])]
    total = torch.zeros(len(ACTIONS) * len(ROLES), len(OPS), dtype=torch.long)
    for start in range(0, len(pairs), 256):
        a, b, moves = zip(*pairs[start:start + 256])
        code = torch.tensor(moves)
        tiles = board(stack(a + b, "cpu")[0])
        kind, owner = labels(tiles)[2:4]
        before, after = torch.stack([kind, owner, tiles[:, 26]], 1).flatten(2).chunk(2)
        visible, future = (tiles[:, VISIBILITY].flatten(1) > 0.5).chunk(2)
        src = code[:, 1]
        idx = src.clamp(0, BOARD - 1)[:, None]
        record = before.gather(2, idx.unsqueeze(1).expand(-1, 3, 1))
        valid = ((src >= 0) & (src < BOARD))[:, None] & visible.gather(1, idx)

        label = torch.full_like(visible, DECODE, dtype=torch.long)
        label[valid & (after == record).all(1)] = COPY_SOURCE
        label[(after == 0).all(1)] = CLEAR
        label[(after == before).all(1)] = KEEP
        joint = (keys(code) * len(OPS) + label)[visible & future]
        total += torch.bincount(joint, minlength=total.numel()).view_as(total)
    return total, len(pairs)


def fit():
    train, steps = counts("train")
    probabilities = (train.double() + 1) / (train.sum(1, keepdim=True) + len(OPS))
    confidence, choice = probabilities.max(1)
    choice[confidence < 0.98] = DECODE
    validation, checks = counts("validation")

    def nll(samples):
        return float(-(samples * probabilities.log()).sum() / samples.sum())

    info = {
        "train_actions": steps, "validation_actions": checks,
        "train_nll": nll(train), "validation_nll": nll(validation),
        "counts": train.tolist(), "selection": choice.tolist(),
        "operations": {
            f"{ACTIONS[i // len(ROLES)]}/{ROLES[i % len(ROLES)]}": OPS[value]
            for i, value in enumerate(choice) if train[i].sum()
        },
    }
    path = FRESH / "rule_fit.json"
    path.write_text(json.dumps(info, indent=2))
    print({k: v for k, v in info.items() if k not in ("counts", "selection")}, flush=True)
    return torch.tensor(json.loads(path.read_text())["selection"])


def update(choice):
    def apply(before, after, code):
        op = choice[keys(code)]
        src = code[:, 1:2]
        idx = src.clamp(0, BOARD - 1)
        valid = (src >= 0) & (src < BOARD) & (before.flags[:, 3].flatten(1).gather(1, idx) > 0.5)
        for old, new in zip(records(before), records(after)):
            prev = old.flatten(1)
            use = torch.where(op == KEEP, prev, new.flatten(1))
            use = torch.where(op == CLEAR, 0, use)
            use = torch.where((op == COPY_SOURCE) & valid, prev.gather(1, idx), use)
            new.copy_(use.view_as(new))
    return apply


def evaluate(system, folder, split, depth, choice, control):
    paths = [p for p in load(split, folder) if len(p[5]) >= depth]
    seeds = np.array([p[0] for p in paths])
    data = Dataset(system, [(*p[:4], p[4][:depth + 1], p[5][:depth], p[6][:depth + 1]) for p in paths])
    base, ref, hidden = run(system, data, depth, "baseline")
    ref["unit_and_ci"] = ci(base, seeds)
    assert ref == control["baseline"] and len(paths) == control["n"]
    exact, result, recurrent = run(system, data, depth, update(choice))
    assert all(torch.equal(x, y) for x, y in zip(hidden, recurrent))
    result.update(n=len(paths), maps=len(np.unique(seeds)), unit_and_ci=ci(exact, seeds),
                  delta_and_ci=ci(exact.astype(int) - base, seeds),
                  fixed=int((exact & ~base).sum()), lost=int((base & ~exact).sum()))
    print(folder.name, split, depth, result, flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    reference = json.loads((FRESH / "results.json").read_text())
    rule = fit()
    system = System("cpu").fitted("combined2")
    scores = {"validation": evaluate(system, OUT, "validation", 5, rule, reference["validation"])}
    for folder in (FRESH, OUT / "confirmation", OUT):
        scores[folder.name] = {
            d: evaluate(system, folder, "test", d, rule, reference[folder.name][str(d)]) for d in (5, 10)
        }
    (FRESH / "rule_results.json").write_text(json.dumps(scores, indent=2))
