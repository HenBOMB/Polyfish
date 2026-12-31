"""Evaluate alternate checkpoints using only validation games and lock one for final testing."""

import argparse
import json

import torch

from recursive_hour import atomic_save
from recursive_hour_data import RUN


def calibrate(parent, name):
    weights = torch.load(RUN / f"{parent}.pt", map_location="cpu", weights_only=True)
    weights["balances"] = json.loads((RUN / "costs.json").read_text())
    weights["source"] = parent
    atomic_save(weights, RUN / f"{name}.pt")


def ranking(folder):
    report = json.loads((RUN / folder / "evaluation.json").read_text())
    candidates = {}
    for model, result in report.items():
        if not isinstance(result, dict):
            continue
        five, ten, turns = (result[k] for k in ("depth5", "depth10", "turn"))
        value = (.25*five["unit"] + .10*five["clean"] + .15*five["raw_unit"]
                 + .10*five["raw_layout"] + .10*five["joint"] + .05*five["legal_f1"]
                 + .05*ten["unit"] + .05*ten["raw_unit"] + .05*ten["raw_layout"]
                 + .05*turns["clean"] + .05*turns["raw_clean"])
        candidates[model] = value
        print(model, round(value,6), "5", round(five["raw_unit"],4), round(five["raw_layout"],4),
              "10",round(ten["raw_unit"],4),"joint",round(five["joint"],4),"turn",round(turns["raw_clean"],4))
    return candidates


def select(folder):
    if (RUN / "final/split.json").exists():
        raise ValueError("Final split already materialized")
    results = ranking(folder)
    name = max(results,key=results.get)
    selection = {"candidate": name, "ranking": results, "validation": folder}
    with (RUN / "selection.json").open("x") as f:
        json.dump(selection,f,indent=2)
    print("Selected",name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["calibrate", "rank", "select"])
    p.add_argument("name")
    p.add_argument("new", nargs="?")
    args = p.parse_args()
    if args.op == "calibrate":
        calibrate(args.name, args.new)
    elif args.op == "select":
        select(args.name)
    else:
        ranking(args.name)
