"""Adapt the selected combat weights to the entire fresh replay corpus."""

import argparse

import torch

from recursive_hour import atomic_save
from recursive_hour_data import RUN
from recursive_local_fit import fit


def combine(parent, name, local):
    state = torch.load(RUN / f"{parent}.pt", map_location="cpu", weights_only=True)
    state["local"] = torch.load(RUN / f"{local}.pt", map_location="cpu", weights_only=True)
    state.update(parent=parent, combat=local)
    atomic_save(state, RUN / f"{name}.pt")


if __name__ == "__main__":
    torch.set_num_threads(4)
    p = argparse.ArgumentParser()
    p.add_argument("parent")
    p.add_argument("output")
    p.add_argument("--fit", action="store_true")
    args = p.parse_args()
    if args.fit:
        sources = ["base"] + [f"train{i}" for i in range(32)]
        fit("battle3", "battle1", sources, .00035, 1750, 10, 583)
    combine(args.parent, args.output, "battle3")
