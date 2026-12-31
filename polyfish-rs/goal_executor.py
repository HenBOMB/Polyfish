"""Collect real goal-bound demonstrations and run the native Metal executor."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostics/recursive_physics/executor"
SPLITS = {
    "train": (98201000, 192),
    "valid": (98211000, 36),
    "dev": (98221000, 24),
    "test": (98231000, 120),
    "follow": (98241000, 120),
}
ARMS = ("bound", "policy", "metal", "exact")


def seed_args(split, games, seed_file):
    if seed_file is not None:
        if split is not None or not games or games < 1:
            raise ValueError("use a manifest with an explicit map count and no synthetic split")
        return None, games, ["--seed-file", str(seed_file)]
    base, limit = SPLITS[split]
    n = limit if games is None else games
    if n > limit or n < 1:
        raise ValueError("Outside reserved seed range")
    return base, n, ["--base-seed", str(base)]


def request(split, config, workers=8, games=None, *, seed_file=None):
    base, n, selection = seed_args(split, games, seed_file)
    cmd = [
        ROOT / "target/release/world_pilot",
        "graph-portfolio",
        *selection,
        "--games",
        str(n),
        "--max-turns",
        "30",
        "--native-workers",
        str(workers),
        "--fixed-policy",
        "strategist",
    ]
    env = dict(os.environ, DYLD_LIBRARY_PATH=str(Path(torch.__file__).resolve().parent / "lib"))
    response = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        check=False,
        env=env,
        input=json.dumps({"op": "goal_beam", "config": config}) + "\n",
    )
    if response.returncode:
        raise RuntimeError(response.stderr[-2400:])
    result = json.loads(response.stdout)
    return dict(result, config=config, base=base, maps=n, workers=workers)


def collect(split):
    base, n = SPLITS[split]
    path = OUT / split
    if (path / "manifest.json").exists():
        assert len(list(path.glob("*.bin"))) == n
        return
    config = {"kind": "collect", "directory": str(path)}
    data = request(split, config)
    assert sorted(g["seed"] for g in data["games"]) == list(range(base, base + n))
    print(split, n, np.sum([g["actions"] for g in data["games"]], axis=0), data["elapsed"], flush=True)
    (path / "manifest.json").write_text(json.dumps(data) + "\n")


def arena(
    split,
    kind,
    depth,
    width,
    burst,
    blind=False,
    audit=False,
    games=None,
    label="run",
    margin=0.75,
    vacancies=False,
):
    config = {
        "kind": kind,
        "depth": depth,
        "width": width,
        "burst": burst,
        "directory": str(OUT),
        "blind": blind,
        "audit": audit,
        "margin": margin,
        "vacancies": vacancies,
    }
    data = request(split, config, games=games)
    matches = data["games"]
    assert len(matches) == 2 * data["maps"]
    points = [(1 + g["results"][g["seat"] - 1]) * 0.5 for g in matches]
    met, orders = [np.sum([g["metrics"][key] for g in matches], 0) for key in ("met", "orders")]
    all_required = sum(sum(g["metrics"]["all_required_met_by_count"][1:]) for g in matches)
    required = sum(sum(g["metrics"]["required_by_count"][1:]) for g in matches)
    stats = {
        "score": float(np.mean(points)),
        "met": met.tolist(),
        "orders": orders.tolist(),
        "all_required": all_required,
        "required": required,
        "rate": all_required / max(1, required),
        "seconds": data["elapsed"],
    }
    print(label, stats, data.get("performance"), flush=True)
    directory = OUT / split
    directory.mkdir(exist_ok=True, parents=True)
    (directory / f"{label}.json").write_text(json.dumps(dict(data, stats=stats), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("collect", *ARMS))
    p.add_argument("--split", default="dev", choices=("dev", "test", "follow"))
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--burst", type=int, default=3)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--games", type=int)
    p.add_argument("--label")
    p.add_argument("--vacancies", action="store_true")
    p.add_argument("--margin", type=float, default=0.75)
    a = p.parse_args()
    if a.arm == "collect":
        for name in ("train", "valid"):
            collect(name)
    else:
        arena(
            a.split,
            a.arm,
            a.depth,
            a.width,
            a.burst,
            a.blind,
            a.audit,
            a.games,
            a.label or a.arm,
            a.margin,
            a.vacancies,
        )
