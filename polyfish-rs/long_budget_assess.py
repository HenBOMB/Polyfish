"""One frozen budget checkpoint and two references on fresh paired shards."""

import argparse
import json

import numpy as np
import torch

from long_budget import BASE, PARENT, checkpoint, measure, split
from long_budget_data import BUDGET, STUDY, anchor_path
from long_budget_goals import ready, validate
from long_continuation_targets import digest, require
from long_fork_anchor import cache
from long_fork_data import SHARDS
from long_fork_policy import evaluate, frozen_hash

HOLDOUT = ["train19", "train20"]


def paired(gaps):
    values = np.asarray(gaps)
    rng = np.random.default_rng(413485)
    samples = rng.choice(values, (10000, len(values)), replace=True)
    lo, hi = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi)}


def assess(name):
    folder = BUDGET / "assessment"
    folder.mkdir(exist_ok=True)
    models = {
        "base": BASE,
        "anchored": PARENT / "actor.pt",
        name: BUDGET / name / "policy/actor.pt",
    }
    plan = {
        "selected": name,
        "actors": {k: digest(v) for k, v in models.items()},
        "exports": {k: digest(v.parent / "actor.f32") for k, v in models.items()},
        "panels": {s: digest(STUDY / s / "policy.pt") for s in HOLDOUT},
    }
    selection = folder / "selection.json"
    if not selection.exists():
        with selection.open("x") as f:
            json.dump(plan, f, indent=2)
    require(json.loads(selection.read_bytes()) == plan, "changed held-out selection")
    require(not (folder / "results.json").exists(), "already assessed")
    parent = checkpoint(models["anchored"])
    seeds = set()
    for shard in HOLDOUT:
        first, size = SHARDS[shard]
        expected = set(range(first, first + size))
        require(not seeds.intersection(expected), "duplicate maps")
        seeds.update(expected)
        if not anchor_path(shard).exists():
            cache(STUDY / shard, models["anchored"], anchor_path(shard))
    teacher, legal = split(HOLDOUT, parent)
    legal["ready"] = torch.cat([ready(shard) for shard in HOLDOUT])
    require(legal["seeds"] == seeds, "unexpected holdout seeds")
    record = dict(plan, roots=len(legal["ids"]), arms={}, differences={})
    by_map = {}
    benchmark = checkpoint(BASE).out.weight[0].detach()
    for arm, path in models.items():
        actor = checkpoint(path)
        require(frozen_hash(actor) == frozen_hash(parent), "changed frozen parameters")
        weight = actor.out.weight[0].detach()
        metrics = evaluate(teacher, weight)
        by_map[arm] = metrics.pop("by_map")
        metrics.update(measure(legal, weight, parent.out.weight[0].detach(), benchmark))
        metrics["goal_states"] = validate(legal, weight, parent.out.weight[0].detach())
        print(arm, metrics, flush=True)
        record["arms"][arm] = metrics
    for ref in ("base", "anchored"):
        record["differences"][ref] = {
            label: paired(
                [row[i] - by_map[ref][key][i] for key, row in by_map[name].items()]
            )
            for i, label in enumerate(["loss", "match", "regret"])
        }
    with (folder / "results.json").open("x") as out:
        json.dump({**record, "by_map": by_map}, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["fan4", "fan6", "fan9", "fan10", "goal2"])
    torch.set_num_threads(2)
    assess(p.parse_args().name)
