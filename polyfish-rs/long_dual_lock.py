"""Freeze the experimental arms, fixtures and training histories before evaluation."""

import argparse
import json

import torch

from long_dual_arena import ROOT, arms_config, identity, paths, reserve_seeds, seeds
from long_fork_data import SHARDS, STUDY
from long_school import digest
from long_spatial import check_actor


def read(file):
    return json.loads(file.read_bytes())


def maps(split):
    start, size = SHARDS[split]
    return set(range(start, start + size))


def distillation(name, seen=()):
    if name in seen:
        raise ValueError("circular parent selection")
    path = ROOT / "budget" / name
    plan = read(path / "plan.json")
    n = plan["blocks"]
    if n < 1 or n > 18:
        raise ValueError("unexpected training blocks")
    train = [f"train{i:02}" for i in range(1, n + 1)]
    for key, names in (("train_panels", train), ("valid_panels", ["valid"])):
        if (
            sorted(read(STUDY / s / "replay.json")["panel_sha256"] for s in names)
            != plan[key]
        ):
            raise ValueError("unrecognized training histories")
    snapshots = [
        json.loads(row) for row in (path / "metrics.jsonl").read_text().splitlines()
    ]
    saved = torch.load(path / "policy/actor.pt", weights_only=True, map_location="cpu")
    selected = saved["selection"]
    if selected not in snapshots:
        raise ValueError("policy selection absent from training history")
    if "parent_sha256" not in plan or plan["parent"] == "anchored":
        parents = {}
        original = STUDY / "anchored/policy"
    else:
        parents = distillation(plan["parent"], (*seen, name))
        original = ROOT / "budget" / plan["parent"] / "policy"
    if plan.get("parent_sha256", plan["parent"]) != digest(original / "actor.pt"):
        raise ValueError("different initial policy")
    return parents | {
        name: {"selected": selected, "last": snapshots[-1]["epoch"], "settings": plan}
    }


def check_head(path):
    head = torch.load(path, weights_only=True, map_location="cpu")
    training = set(head.get("fit_maps", []))
    allowed = set().union(*(maps(f"train{i:02}") for i in range(1, 19)))
    if not training or not training.issubset(allowed):
        raise ValueError("unrecognized value fit split")
    if set(head["valid_maps"]) != maps("valid"):
        raise ValueError("unrecognized value validation split")
    return {
        "fit_maps": len(training),
        "epoch": head["row"]["epoch"],
        "sha256": digest(path),
    }


def lock(arms, policy, head, *, check_only=False):
    specs = arms_config()
    if not {"base", "anchored", "own", policy, head}.issubset(arms):
        raise ValueError("missing a control or selected arm")
    if len(arms) != len(set(arms)):
        raise ValueError("repeated arm")
    if paths(specs[policy])[0] != ROOT / "budget" / policy / "policy":
        raise ValueError("unexpected budget model")
    target = paths(specs[head])[1]
    fixtures = {f"match{i}": digest(seeds(f"match{i}")) for i in range(1, 7)}
    result = {
        "protocol": digest(ROOT / "protocol.json"),
        "fixture_hashes": fixtures,
        "reserved": {
            s: read(STUDY / s / "replay.json") for s in ("train19", "train20")
        },
        "distillation": distillation(policy),
        "value": check_head(target),
        "selection": {"value": head, "policy": policy, "arms": arms},
        "identities": {},
    }
    for a in arms:
        actor, readout = paths(specs[a])
        check_actor(actor)
        if readout not in {target, paths(specs["base"])[1], paths(specs["own"])[1]}:
            raise ValueError("unexpected head")
        result["identities"][a] = identity(specs[a], "match1", seeds("match1"))
    if check_only:
        return result
    file = ROOT / "selection.json"
    if file.exists():
        if read(file) != result:
            raise ValueError("frozen selections changed")
    else:
        with file.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    reserve_seeds()
    print(lock(args.arms, args.policy, args.head, check_only=args.check_only)["selection"])
