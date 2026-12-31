"""Verify the frozen dual study, then replay each missed exploration turn in the engine."""

import argparse
import json
from time import perf_counter

from goal_executor import ROOT as PROJECT
from goal_executor import request
from long_dual_arena import ROOT, arms_config, seeds, validate
from long_edge_budget import restrict
from long_seed_arena import digest

OUT = ROOT / "exploration"
PANELS = tuple(f"match{i}" for i in range(1, 7))
ARMS = ("fan4c20", "base", "fan4")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def kept(row, cap):
    if not row["useful"]:
        return [0], False
    if cap is None:
        return list(range(row["tie"])), True
    lines = [
        {**l, "path": list(map(tuple, l["path"]))} for l in row["lines"][: row["tie"]]
    ]
    reduced, ids = restrict({"lines": lines, "packed": None}, cap, 3)
    return list(ids), reduced is not None


def inspect(panel, arm):
    started = perf_counter()
    folder = OUT / "verified" / arm
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / (panel + ".json")
    source = ROOT / panel / (arm + ".json")
    cfg = arms_config()[arm]
    fixture = seeds(panel)
    data = json.loads(source.read_bytes())
    validate(data, panel, cfg, fixture)
    binary = PROJECT / "target/release/world_pilot"
    identity = {
        "source": digest(source),
        "binary": digest(binary),
        "seeds": digest(fixture),
        "cap": cfg.get("cap"),
    }
    if file.exists():
        require(
            json.loads(file.read_bytes())["identity"] == identity,
            "existing results from another run",
        )
        return
    config = dict(data["config"], kind="explore", follow=str(source), panel=str(file))
    result = request(None, config, games=len(data["games"]) // 2, seed_file=fixture)
    require(result["device"] == data["performance"]["device"], "different Metal device")
    traces = {}
    totals = 0
    for g, replay in zip(data["games"], result["games"], strict=True):
        uid = g["seed"], g["seat"]
        require(uid == (replay["seed"], replay["seat"]), "changed identity")
        missed = {t["turn"]: t for t in replay["turns"]}
        for t in g["turn_details"]:
            slots = [
                i
                for i, (order, ok, held) in enumerate(
                    zip(t["orders"], t["completed"], t["initially_met"], strict=True)
                )
                if order[0] == 2 and not ok and not held
            ]
            row = missed.get(t["turn"])
            require(bool(slots) == bool(row), "different turn")
            if row:
                totals += len(slots)
                require(
                    slots == [x["slot"] for x in row["proof"]["orders"]],
                    "different slots",
                )
                require(
                    t["completed"] == row["proof"]["actual"], "different completion"
                )
        ply = 0
        for trace in g["traces"]:
            turn = trace["turn"]
            if turn in missed and not missed[turn]["terminal"]:
                key = (*uid, turn, ply)
                require(key not in traces, "duplicate search")
                traces[key] = trace
            used = trace["plan"][: trace["used"]]
            ply = 0 if used[-1][0] == 10 else ply + len(used)
    for row in result["searches"]:
        trace = traces.pop(tuple(row["id"]))
        require(
            row["lines"][row["chosen"]]["path"] == trace["plan"]
            and row["used"] == trace["used"],
            "plan changed",
        )
        row["kept"], row["ranked"] = kept(row, cfg.get("cap"))
        require(row["chosen"] in row["kept"], "recorded winner outside cap")
    require(not traces, "missing search")
    require(identity["binary"] == digest(binary), "binary changed during replay")
    result.update(identity=identity, misses=totals, elapsed=perf_counter() - started)
    with file.open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
    print(
        arm,
        panel,
        totals,
        len(result["searches"]),
        round(result["elapsed"], 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    args = p.parse_args()
    for arm in args.arms:
        for panel in args.panels:
            inspect(panel, arm)
