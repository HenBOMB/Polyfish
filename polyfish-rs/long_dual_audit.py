"""Read-only validation of saved paired dual-study games."""

import argparse
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from goal_executor import SPLITS
from long_executor import RUN
from long_seed_arena import SUITE

ROOT = RUN / "dual"
FRESH = {
    "dev1": (99001000, 72),
    "dev2": (99002000, 72),
    **{f"match{i}": (99002000 + 1000 * i, 120) for i in range(1, 7)},
    "speeddev": (99009000, 120),
}
TIMING = {"speeddev", "guard1", "guard2", "guard3"}
PANELS = (*FRESH, "fixed", "guard1", "guard2", "guard3")


def expected(panel, root=ROOT):
    if panel in TIMING:
        start, n = FRESH[panel] if panel == "speeddev" else SPLITS[panel]
        return [(s, seat) for s in range(start, start + n) for seat in (1, 2)]
    file = SUITE if panel == "fixed" else root / panel / "seeds.json"
    entries = json.loads(file.read_text())["seeds"]
    seeds = [entry["seed"] for entry in entries]
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate manifest seeds")
    if panel in FRESH:
        start, n = FRESH[panel]
        if seeds != list(range(start, start + n)):
            raise ValueError("unexpected manifest seeds")
    return [(s, seat) for s in seeds for seat in (1, 2)]


def complete_turns(game):
    groups = groupby(game["traces"], key=lambda t: t["turn"])
    details = game["turn_details"]
    turns = []
    for i, ((turn, traces), grade) in enumerate(zip(groups, details, strict=True)):
        if grade["turn"] != turn or grade["seat"] != game["seat"]:
            raise ValueError("trace and turn mismatch")
        moves = []
        for trace in traces:
            plan, used = trace["plan"], trace["used"]
            if not 0 < used <= len(plan) <= 10 or any(m[0] == 10 for m in plan[:-1]):
                raise ValueError("invalid search plan")
            moves.extend(plan[:used])
        if any(m[0] == 10 for m in moves[:-1]):
            raise ValueError("early EndTurn")
        if moves[-1][0] != 10 and i + 1 != len(details):
            raise ValueError("incomplete nonfinal turn")
        if not (
            len(grade["orders"])
            == len(grade["initially_met"])
            == len(grade["completed"])
        ):
            raise ValueError("invalid order grades")
        turns.append((grade, moves))
    if sum(len(moves) for _, moves in turns) != game["metrics"]["actions"]:
        raise ValueError("action count mismatch")
    if len(turns) != game["metrics"]["turns"]:
        raise ValueError("turn count mismatch")
    return turns


def validate(data, expected_games):
    games = data["games"]
    if [(g["seed"], g["seat"]) for g in games] != expected_games:
        raise ValueError("wrong seed or seat sequence")
    if len(expected_games) != data["maps"] * 2:
        raise ValueError("wrong map count")
    rows = []
    for game in games:
        if (
            not game["terminal"]
            or game["results"][0] != -game["results"][1]
            or game["results"][0] not in (-1, 0, 1)
        ):
            raise ValueError("invalid game result")
        rows.append(complete_turns(game))
    if sum(len(g["traces"]) for g in games) != data["performance"]["roots"]:
        raise ValueError("search count mismatch")
    usage = data["usage"]
    cap = data["sha256"].get("cap")
    budget = usage.get("budget")
    if cap is not None:
        if (
            not budget
            or budget["cap"] != cap
            or budget["eligible"] != usage["roots"] + budget["bypassed"]
        ):
            raise ValueError("invalid cap accounting")
        if sum(usage["steps"].values()) > cap * usage["roots"]:
            raise ValueError("forecast edge cap exceeded")
    elif budget is not None:
        raise ValueError("unexpected cap accounting")
    return rows


def divergence(left, right):
    for (a, am), (b, bm) in zip(left, right):
        if am == bm:
            if (a["turn"], a["orders"], a["initially_met"]) != (
                b["turn"],
                b["orders"],
                b["initially_met"],
            ):
                raise ValueError("identical play has different starting orders")
            continue
        if (a["turn"], a["orders"], a["initially_met"]) != (
            b["turn"],
            b["orders"],
            b["initially_met"],
        ):
            raise ValueError("first divergence has different starting orders")
        return {
            "turn": a["turn"],
            "orders": a["orders"],
            "initially_met": a["initially_met"],
            "base_moves": am,
            "arm_moves": bm,
            "base_completed": a["completed"],
            "arm_completed": b["completed"],
        }
    return None


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    ids = np.random.default_rng(832).integers(len(values), size=(10000, len(values)))
    samples = values[ids].mean(axis=1)
    return {
        "mean_delta": float(values.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "maps": len(values),
    }


def audit(panels, arms, root=ROOT):
    if (
        not panels
        or len(set(panels)) != len(panels)
        or any(p not in PANELS for p in panels)
    ):
        raise ValueError("invalid panels")
    if (
        len(set(arms)) != len(arms)
        or "base" not in arms
        or any(
            not a
            or any(
                c
                not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+-"
                for c in a
            )
            for a in arms
        )
    ):
        raise ValueError("need distinct valid arms including base")
    comparisons = {
        a: {"transitions": Counter(), "divergences": [], "work": []} for a in arms
    }
    accounting = {}
    seen = set()
    for panel in panels:
        expected_games = expected(panel, root)
        seeds = {s for s, _ in expected_games}
        if not seeds.isdisjoint(seen):
            raise ValueError("overlapping panels")
        seen.update(seeds)
        raw = {a: json.loads((root / panel / f"{a}.json").read_text()) for a in arms}
        turns = {a: validate(raw[a], expected_games) for a in arms}
        accounting[panel] = {
            a: {
                "budget": raw[a]["usage"].get("budget"),
                "scored_roots": raw[a]["usage"]["roots"],
                "forecast_edges": sum(raw[a]["usage"]["steps"].values()),
            }
            for a in arms
        }
        for arm in arms:
            result = comparisons[arm]
            for i, (base, game) in enumerate(
                zip(raw["base"]["games"], raw[arm]["games"], strict=True)
            ):
                labels = {1: "W", 0: "D", -1: "L"}
                result["transitions"][
                    labels[base["results"][base["seat"] - 1]]
                    + "->"
                    + labels[game["results"][game["seat"] - 1]]
                ] += 1
                first = divergence(turns["base"][i], turns[arm][i])
                if first is not None:
                    result["divergences"].append(
                        dict(panel=panel, seed=game["seed"], seat=game["seat"], **first)
                    )
            for i in range(0, len(expected_games), 2):
                bg = raw["base"]["games"][i : i + 2]
                ag = raw[arm]["games"][i : i + 2]
                result["work"].append(
                    [
                        sum(g["metrics"]["actions"] for g in ag)
                        - sum(g["metrics"]["actions"] for g in bg),
                        sum(len(g["traces"]) for g in ag)
                        - sum(len(g["traces"]) for g in bg),
                    ]
                )
    for result in comparisons.values():
        result["transitions"] = dict(sorted(result["transitions"].items()))
        work = np.asarray(result.pop("work"))
        result["paired_work"] = {
            "actions": bootstrap(work[:, 0]),
            "searches": bootstrap(work[:, 1]),
        }
    return {"panels": panels, "accounting": accounting, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panels", nargs="+", choices=PANELS)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.panels, args.arms)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
