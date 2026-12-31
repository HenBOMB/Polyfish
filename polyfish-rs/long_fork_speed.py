"""Time the frozen study arms on the established 240-game Domination panels."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from goal_executor import SPLITS
from goal_executor_report import audit
from long_adaptive_arena import parity, settings
from long_executor import stream
from long_fork_arena import info, paths
from long_fork_data import STUDY
from long_seed_arena import SUITE


def measure(panel, arm):
    actor, head = paths(arm)
    cfg = dict(settings("base", panel), directory=str(actor))
    base, n = SPLITS[panel]
    hashes = info(arm, SUITE)
    hashes.pop("maps")
    folder = STUDY / "speed" / panel
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / (arm + ".json")
    if file.exists():
        data = json.loads(file.read_bytes())
    else:
        start = perf_counter()
        data = stream(panel, cfg, n, "full", readout=head)
        data.update(wall=perf_counter() - start, sha256=hashes)
    if data["sha256"] != hashes or data["config"] != cfg or data["base"] != base:
        raise ValueError("configuration changed")
    games = data["games"]
    if len(games) != 240 or any(
        g["game_mode"] != 2 or g["goal_bound_opponent"] or g["opponent"] != "strategist"
        for g in games
    ):
        raise ValueError("wrong timing panel")
    if data["usage"]["device"] != "mps" or data["usage"]["source"] != "long1":
        raise ValueError("wrong inference backend")
    data["stats"] = {
        k: np.sum([g["metrics"][k] for g in games], axis=0).tolist()
        for k in ("orders", "met")
    }
    _, stats = audit(data, split=panel)
    row = {
        "panel": panel,
        "games": len(games),
        "seconds": data["elapsed"],
        "wall": data["wall"],
        "forecast_steps": sum(data["usage"]["steps"].values()),
        "roots": data["performance"]["roots"],
        "scored": data["usage"]["roots"],
        "scorer_s": data["usage"]["seconds"],
        "moves": sum(g["metrics"]["actions"] for g in games),
        "turns": sum(len(g["turn_details"]) for g in games),
        "parity": parity(data, arm, panel),
        "wdl": stats["wdl"],
        "goals": stats["rates"][0],
    }
    if not file.exists():
        with file.open("x") as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)
    print(arm, panel, row["seconds"], row["wall"], flush=True)
    return row


def compare(arms, report=False):
    if "base" not in arms or len(set(arms)) != len(arms):
        raise ValueError("need unique arms including base")
    results = {a: [] for a in arms}
    for i, panel in enumerate(("guard1", "guard2", "guard3")):
        for a in arms[i:] + arms[:i]:
            if report and not (STUDY / "speed" / panel / (a + ".json")).is_file():
                raise FileNotFoundError(f"missing timing run for {panel} {a}")
            results[a].append(measure(panel, a))
    summary = {
        a: {
            "runs": runs,
            "median_loop": median(r["seconds"] for r in runs),
            "median_wall": median(r["wall"] for r in runs),
        }
        for a, runs in results.items()
    }
    file = STUDY / "speed" / ("-".join(arms) + ".json")
    file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    compare(args.arms, args.report)
