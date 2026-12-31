"""Four paired executors on the fixed tribe/seed manifest against full goal-bound Strategist."""

import argparse
import hashlib
import json
from collections import Counter
from time import perf_counter

from goal_executor import OUT, ROOT, request
from long_executor import FROZEN_GENERATOR, RUN, stream
from recursive_search import CHECKPOINT

ARENA = RUN / "fixed_seeds"
ARMS = ("strategist", "mcts", "root", "latent")
SUITE = ROOT / json.loads((ROOT / "portfolio_active.json").read_text())["seed_file"]
GENERATOR = RUN / "generator" / "continued" / "p65.f32"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path=SUITE):
    entries = json.loads(path.read_text())["seeds"]
    if not entries or len(entries) != len({r["seed"] for r in entries}):
        raise ValueError("need unique map seeds")
    if any(not (r.get("tribe1") and r.get("tribe2")) for r in entries):
        raise ValueError("each map requires an ordered tribe pair")
    return entries


def config(arm, mode):
    cfg = {
        "kind": {"strategist": "bound", "mcts": "mcts", "root": "policy", "latent": "metal"}[arm],
        "directory": str(OUT),
        "depth": 1 if arm in ("root", "strategist") else 10,
        "width": 1 if arm in ("root", "strategist") else 12,
        "margin": 0.75,
        "burst": 3 if arm == "latent" else 1,
        "audit": True,
        "full_strategist": True,
        "might": mode == "might",
    }
    if arm == "mcts":
        cfg["simulations"] = 100
    if arm == "latent":
        cfg.update(
            rerank=True,
            binary=True,
            overlap=True,
            transitions=True,
            envelope=True,
            generator=str(GENERATOR),
            pruning={
                "beam": 24,
                "children": 6,
                "through": 9,
                "prior": 0,
                "reorder": 1,
                "margin": 1.1,
                "after_goals": True,
            },
        )
    return cfg


def check_games(data, entries, arm, mode):
    games = data["games"]
    expected = [(r["seed"], seat) for r in entries for seat in (1, 2)]
    if [(g["seed"], g["seat"]) for g in games] != expected:
        raise ValueError("wrong map or seat order")
    for g in games:
        assert g["game_mode"] == {"might": 4, "domination": 2}[mode] and g["board_size"] == 11
        assert g["opponent"] == "strategist" and g["goal_bound_opponent"] and g["terminal"]
        assert g["bound_routes"]["actions"] > 0 and g["bound_routes"]["planner_turns"] > 0
        assert g["results"][0] == -g["results"][1]
        if mode == "might":
            assert (g["outcome"]["ending"] == "turn_cap") == (g["results"][0] == 0)
        if arm not in ("latent", "beam"):
            assert all(len(t["plan"]) == t["used"] == 1 for t in g["traces"])
        if arm == "mcts":
            m = g["mcts"]
            assert m["forced"] + m["searched"] == len(g["traces"])
            assert m["simulations"] == 100 * m["searched"] and m["max_depth"] <= 10
    if arm == "strategist":
        for left, right in zip(games[::2], games[1::2], strict=True):
            if left["results"] != right["results"] or left["outcome"] != right["outcome"]:
                raise ValueError(f"mirror mismatch at seed {left['seed']}")
            for a, b in ((left, right), (right, left)):
                for key in ("actions", "orders", "turns"):
                    assert a["metrics"][key] == b["bound_routes"]["planner_turns" if key == "turns" else key]
    if arm in ("root", "latent"):
        assert data["performance"]["device"]
    if arm == "latent":
        assert data["rank"] == "full" and data["usage"]["device"] == "mps"
        assert data["usage"]["source"] == "long1" and data["usage"]["steps"]


def run(arm, mode):
    entries = manifest()
    folder = ARENA / mode
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / f"{arm}.json"
    if target.exists():
        raise FileExistsError(target)
    cfg = config(arm, mode)
    files = [
        SUITE,
        ROOT / "target/release/world_pilot",
        OUT / "actor.f32",
        GENERATOR,
        RUN / "readout.pt",
        CHECKPOINT,
    ]
    hashes = {p.name: digest(p) for p in files}
    if hashes[GENERATOR.name] != FROZEN_GENERATOR:
        raise ValueError("generator changed since pruning study")
    start = perf_counter()
    if arm == "latent":
        data = stream(None, cfg, len(entries), "full", seed_file=SUITE)
    else:
        data = request(None, cfg, games=len(entries), seed_file=SUITE)
    data.update(
        wall=perf_counter() - start, arm=arm, mode=mode, seed_file=str(SUITE), sha256=hashes, entries=entries
    )
    check_games(data, entries, arm, mode)
    with target.open("x") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    results = Counter(g["results"][g["seat"] - 1] for g in data["games"])
    print(mode, arm, len(entries), [results[i] for i in (1, 0, -1)], data["elapsed"], data["wall"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+", choices=ARMS)
    p.add_argument("--mode", choices=("might", "domination"), default="might")
    args = p.parse_args()
    for arm in args.arms:
        run(arm, args.mode)
