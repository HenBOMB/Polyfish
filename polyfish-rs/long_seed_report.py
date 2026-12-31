"""Paired map-level estimates and seat-level records for the fixed four-arm arena."""

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from statistics import mean, median

import numpy as np

from goal_executor_report import audit, paired, turns
from long_seed_arena import ARENA, ARMS, SUITE, check_games, config, digest, manifest


def details(game):
    seat = game["seat"]
    side = game["outcome"]["sides"][seat - 1]
    assert side["player"] == seat
    events = side["events"]
    style = events["play_style"]
    result = int(game["results"][seat - 1])
    return {
        "result": {1: "W", 0: "D", -1: "L"}[result],
        "points": (1 + result) / 2,
        "ending": game["outcome"]["ending"],
        "turn": game["outcome"]["turn"],
        "orders_met": sum(game["metrics"]["all_required_met_by_count"][1:]),
        "turns_with_orders": sum(game["metrics"]["required_by_count"][1:]),
        "actions": game["metrics"]["actions"],
        "villages": events["villages_captured"],
        "first_village": style["first_village_turn"],
        "cities_taken": events["enemy_cities_captured"],
        "cities_lost": events["cities_lost"],
        "kills": side["kills"],
        "casualties": side["casualties"],
        "army_lost": events["army_stars_lost"],
        "army_produced": style["army_stars_produced"],
        "giants": style["giants_produced"],
        "first_giant": style["first_giant_turn"],
    }


def style(rows):
    if not rows:
        return {}
    values = {}
    for key in (
        "turn",
        "actions",
        "villages",
        "first_village",
        "cities_taken",
        "cities_lost",
        "kills",
        "casualties",
        "army_lost",
        "army_produced",
        "giants",
        "first_giant",
    ):
        v = [row[key] for row in rows if row[key] is not None]
        values[key] = {"n": len(v), "mean": mean(v) if v else None, "median": median(v) if v else None}
    losses = sum(row["casualties"] for row in rows)
    values["kills_per_casualty"] = sum(row["kills"] for row in rows) / losses if losses else None
    values["endings"] = Counter(row["ending"] for row in rows)
    return values


def changes(a, b):
    pairs = list(zip(a, b, strict=True))

    def wins(rows):
        counts = np.asarray([row["result"] == "W" for row in rows], dtype=int).reshape(-1, 2).sum(axis=1)
        return np.column_stack((counts, np.full_like(counts, 2)))

    return {
        "paired_win_rate": paired(wins(a), wins(b)),
        "points_up_equal_down": [
            sum(x["points"] > y["points"] for x, y in pairs),
            sum(x["points"] == y["points"] for x, y in pairs),
            sum(x["points"] < y["points"] for x, y in pairs),
        ],
        "results": Counter(x["result"] + y["result"] for x, y in pairs),
    }


def common_plans(games_a, games_b):
    shared = changed = 0
    for a, b in zip(games_a, games_b, strict=True):
        assert (a["seed"], a["seat"]) == (b["seed"], b["seat"])
        for (u, moves), (v, other) in zip(turns(a), turns(b)):
            if (u["turn"], u["orders"], u["initially_met"]) != (v["turn"], v["orders"], v["initially_met"]):
                raise ValueError(
                    f"goals differ before action histories diverge on {a['seed']}, seat {a['seat']}"
                )
            shared += 1
            if moves != other:
                changed += 1
                break
    return {"shared_turn_starts": shared, "games_with_changed_turn": changed}


def evaluate(mode):
    entries = manifest()
    seeds = [e["seed"] for e in entries]
    folder = ARENA / mode
    table = [
        {"seed": e["seed"], "seat": seat, "tribe": e[f"tribe{seat}"], "opponent_tribe": e[f"tribe{3 - seat}"]}
        for e in entries
        for seat in (1, 2)
    ]
    histories, by_arm, maps, results = {}, {}, {}, {}
    hashes = None
    for name in ARMS:
        data = json.loads((folder / f"{name}.json").read_bytes())
        assert data["arm"] == name and data["mode"] == mode and data["workers"] == 8
        assert data["config"] == config(name, mode) and data["entries"] == entries
        assert data["sha256"][SUITE.name] == digest(SUITE)
        if hashes is None:
            hashes = data["sha256"]
        assert data["sha256"] == hashes
        check_games(data, entries, name, mode)
        games = histories[name] = data["games"]
        data["stats"] = {
            k: np.sum([game["metrics"][k] for game in games], axis=0).tolist() for k in ("orders", "met")
        }
        maps[name], metrics = audit(data, seeds=seeds)
        rows = results[name] = [details(g) for g in games]
        for record, row in zip(table, rows, strict=True):
            record.update({name + "_" + k: v for k, v in row.items()})
        wins = [row for row in rows if row["result"] == "W"]
        played = np.array([row["points"] for row in rows]).reshape(-1, 2)
        assert np.array_equal(played.sum(axis=1), maps[name][:, -2])
        by_arm[name] = {
            "wdl": metrics["wdl"],
            "score": metrics["rates"][-1],
            "seat_wdl": [dict(Counter(row["result"] for row in rows[seat::2])) for seat in (0, 1)],
            "map_points": Counter(played.sum(axis=1).tolist()),
            "all": style(rows),
            "wins": style(wins),
            "losses": style([row for row in rows if row["result"] == "L"]),
            "metrics": metrics,
            "loop_seconds": data["elapsed"],
            "wall_seconds": data["wall"],
            "performance": data["performance"],
            "usage": data.get("usage"),
        }
        if name == "mcts":
            by_arm[name]["tree"] = {
                key: (max if key == "max_depth" else sum)(g["mcts"][key] for g in games)
                for key in ("forced", "searched", "simulations", "expanded", "max_depth")
            }
    pairs = {}
    for a, b in combinations(reversed(ARMS), 2):
        pairs[f"{a}-{b}"] = (
            paired(maps[a], maps[b])
            | changes(results[a], results[b])
            | common_plans(histories[a], histories[b])
        )
    report = {"mode": mode, "maps": len(seeds), "sha256": hashes, "arms": by_arm, "pairs": pairs}
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (folder / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print(mode, [(name, arm["wdl"], arm["score"]) for name, arm in by_arm.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("might", "domination"), default="might")
    evaluate(p.parse_args().mode)
