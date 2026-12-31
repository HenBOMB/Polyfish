"""Inventory missed exploration orders from the saved complete-turn records."""

import json
from collections import Counter
from itertools import groupby
from pathlib import Path

ROOT = Path("diagnostics/recursive_physics/executor/long/dual")
ARMS = ("base", "fan4c20", "fan4")


def distance(a, b, size):
    return max(abs(a // size - b // size), abs(a % size - b % size))


def inventory(data, panel, arm):
    counts = Counter()
    rows = []
    maps = {}
    for game in data["games"]:
        map_counts = maps.setdefault(game["seed"], Counter())
        grades = game["turn_details"]
        groups = [
            (turn, list(group))
            for turn, group in groupby(game["traces"], key=lambda t: t["turn"])
        ]
        assert len(groups) == len(grades)
        assigned = [0] * 6
        met = [0] * 6
        total_actions = 0
        for (turn, group), grade in zip(groups, grades, strict=True):
            traces = list(group)
            assert (turn, game["seat"]) == (grade["turn"], grade["seat"])
            assert (
                len(grade["orders"])
                == len(grade["completed"])
                == len(grade["initially_met"])
            )
            assert all(0 < t["used"] <= len(t["plan"]) <= 10 for t in traces)
            moves = [m for t in traces for m in t["plan"][: t["used"]]]
            total_actions += len(moves)
            assert moves and all(m[0] != 10 for m in moves[:-1])
            if turn != grades[-1]["turn"]:
                assert moves[-1][0] == 10
            category = (
                "endturn"
                if moves[-1][0] == 10
                else (
                    "terminal_win"
                    if game["results"][game["seat"] - 1] == 1
                    else "terminal_other"
                )
            )
            open_indices = [
                i for i, initial in enumerate(grade["initially_met"]) if not initial
            ]
            explore_indices = [i for i in open_indices if grade["orders"][i][0] == 2]
            for name, indices in [("all", open_indices), ("explore", explore_indices)]:
                if indices:
                    for counter in (counts, map_counts):
                        counter[f"{category}_{name}_eligible_turns"] += 1
                        counter[f"{category}_{name}_incomplete_turns"] += int(
                            any(not grade["completed"][i] for i in indices)
                        )
            counts[f"{category}_last_action_{moves[-1][0]}"] += 1
            for order, done in zip(grade["orders"], grade["completed"], strict=True):
                assigned[order[0]] += 1
                met[order[0]] += int(done)
            missed = [
                i
                for i, (o, done) in enumerate(
                    zip(grade["orders"], grade["completed"], strict=True)
                )
                if o[0] == 2 and not done
            ]
            if not missed:
                continue
            counts["missed_turns"] += 1
            other_miss = any(
                o[0] != 2 and not done
                for o, done in zip(grade["orders"], grade["completed"], strict=True)
            )
            counts[
                "mixed_missed_turns" if other_miss else "explore_only_missed_turns"
            ] += 1
            for index in missed:
                order = grade["orders"][index]
                _, source, target = order
                steps = [
                    {
                        "action_index": i,
                        "move": m,
                        "distance_change": distance(m[2], target, game["board_size"])
                        - distance(m[1], target, game["board_size"]),
                    }
                    for i, m in enumerate(moves)
                    if m[0] == 2 and m[1] == source
                ]
                direct = [
                    i for i, m in enumerate(moves) if m[:3] == [2, source, target]
                ]
                unused = [
                    {"trace_index": i, "plan_index": j, "used": t["used"], "move": m}
                    for i, t in enumerate(traces)
                    for j, m in enumerate(t["plan"])
                    if j >= t["used"] and m[:3] == [2, source, target]
                ]
                peers = [
                    {"order_index": j, "order": o, "completed": grade["completed"][j]}
                    for j, o in enumerate(grade["orders"])
                    if j != index and (o[1] == source or o[2] == target)
                ]
                destination_steps = [
                    {"action_index": i, "move": m}
                    for i, m in enumerate(moves)
                    if m[0] == 2 and m[2] == target
                ]
                row = {
                    "panel": panel,
                    "arm": arm,
                    "seed": game["seed"],
                    "seat": game["seat"],
                    "turn": turn,
                    "order_index": index,
                    "order": order,
                    "initially_met": grade["initially_met"][index],
                    "orders": grade["orders"],
                    "completed": grade["completed"],
                    "actions": moves,
                    "traces": traces,
                    "ended_turn": moves[-1][0] == 10,
                    "game_ending": game["outcome"]["ending"],
                    "acting_result": game["results"][game["seat"] - 1],
                    "same_source_steps": steps,
                    "direct_step_indices": direct,
                    "target_steps": destination_steps,
                    "related_orders": peers,
                    "unused_planned_direct_steps": unused,
                }
                rows.append(row)
                counts["missed_orders"] += 1
                counts["no_direct_step"] += not bool(direct)
                counts["same_source_step"] += bool(steps)
                counts["same_source_away"] += any(
                    s["distance_change"] > 0 for s in steps
                )
                counts["same_source_toward"] += any(
                    s["distance_change"] < 0 for s in steps
                )
                counts["other_step_to_target"] += any(
                    s["move"][1] != source for s in destination_steps
                )
                counts["related_order"] += bool(peers)
                counts["unused_planned_direct"] += bool(unused)
                counts["terminal_without_endturn"] += not row["ended_turn"]
                if not row["ended_turn"]:
                    counts["terminal_result_" + str(int(row["acting_result"]))] += 1
                    counts["terminal_ending_" + row["game_ending"]] += 1
                    counts["terminal_unused_planned_direct"] += bool(unused)
                else:
                    counts["endturn_unused_planned_direct"] += bool(unused)
                    counts["endturn_no_direct_step"] += not bool(direct)
        assert total_actions == game["metrics"]["actions"]
        assert assigned == game["metrics"]["orders"]
        assert met == game["metrics"]["met"]
        counts["assigned_explore"] += assigned[2]
        counts["completed_explore"] += met[2]
        counts["games"] += 1
    assert (
        counts["assigned_explore"] - counts["completed_explore"]
        == counts["missed_orders"]
    )
    return rows, counts, maps


def main():
    output = ROOT / "exploration"
    output.mkdir(exist_ok=True)
    totals = {a: Counter() for a in ARMS}
    per_panel = {}
    all_maps = {a: {} for a in ARMS}
    with (output / "inventory.jsonl").open("w") as stream:
        for panel in (f"match{i}" for i in range(1, 7)):
            per_panel[panel] = {}
            for arm in ARMS:
                data = json.loads((ROOT / panel / f"{arm}.json").read_text())
                rows, counts, maps = inventory(data, panel, arm)
                all_maps[arm].update(maps)
                per_panel[panel][arm] = dict(counts)
                totals[arm].update(counts)
                for row in rows:
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    import numpy as np

    seeds = sorted(all_maps["base"])
    assert all(sorted(all_maps[a]) == seeds for a in ARMS)
    samples = np.random.default_rng(832).integers(len(seeds), size=(10000, len(seeds)))
    intervals = {}
    for arm in ARMS[1:]:
        intervals[arm] = {}
        for name in ("all", "explore"):
            key = f"endturn_{name}"

            def rate(a, key=key):
                eligible = np.array(
                    [all_maps[a][seed][key + "_eligible_turns"] for seed in seeds]
                )
                incomplete = np.array(
                    [all_maps[a][seed][key + "_incomplete_turns"] for seed in seeds]
                )
                return (
                    eligible.sum() - incomplete.sum()
                ) / eligible.sum(), 1 - incomplete[samples].sum(axis=1) / eligible[
                    samples
                ].sum(axis=1)

            ar, av = rate(arm)
            br, bv = rate("base")
            intervals[arm][name] = {
                "difference_pp": float(100 * (ar - br)),
                "ci95_pp": (100 * np.quantile(av - bv, [0.025, 0.975])).tolist(),
                "maps": len(seeds),
            }
    summary = {
        "intervals_endturn_completion_vs_base": intervals,
        "description": "Recorded misses, not a legality or causal assessment. Actions are [type, source, target, option]; direct means step from assigned source to assigned target. Unused plans are selected continuations beyond the committed prefix, not all generated candidates. Chebyshev changes describe geometry only.",
        "totals": {a: dict(c) for a, c in totals.items()},
        "panels": per_panel,
    }
    (output / "inventory.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["totals"], indent=2))


if __name__ == "__main__":
    main()
