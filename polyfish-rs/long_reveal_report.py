"""Paired map-level estimates and terminal-aware goal accounting for reveal experiments."""

import argparse
import json
from collections import Counter
from statistics import median

import numpy as np

from long_reveal_arena import (
    ARMS,
    PANELS,
    PRIMARY,
    STUDY,
    TIMING,
    digest,
    need,
    validate,
    write,
)
from long_reveal_metrics import game_stats

GROUPS = {
    "smoke": ["smoke"],
    "pilot": ["pilot"],
    "primary": list(PANELS)[2:5],
    "repeat": list(PANELS)[5:],
    "combined": list(PANELS)[2:],
    "speed": list(TIMING),
}
# Percentage points except for per-turn or per-game quantities.
RATES = {
    "win": ("wins", "games", 100),
    "all": ("all_completed_turns", "all_eligible_turns", 100),
    "orders": ("open_completed", "open_orders", 100),
    "explore": ("explore_completed", "explore_orders", 100),
    "explore_turn": ("explore_completed_turns", "explore_eligible_turns", 100),
    "original_coverage": (
        "original_revealed_target_tiles",
        "original_target_tiles",
        100,
    ),
    "coverage": ("explore_revealed_target_tiles", "explore_target_tiles", 100),
    "original_covered_per_turn": ("original_revealed_target_tiles", "turns", 1),
    "explore_per_turn": ("explore_orders", "turns", 1),
    "new_tiles": ("fog_revealed_tiles", "turns", 1),
    "new_per_game": ("fog_revealed_tiles", "games", 1),
    "attacks": ("attacks", "turns", 1),
    "turns": ("turns", "games", 1),
    "other_goals": ("other_met", "other_open", 100),
    "uncovered_misses_per_100_turns": ("uncovered_misses", "turns", 100),
    "raw_all": ("inclusive_all_completed_turns", "inclusive_all_eligible_turns", 100),
    "raw_explore": ("inclusive_explore_completed", "inclusive_explore_orders", 100),
}
REPORT = (
    "win",
    "all",
    "explore",
    "original_coverage",
    "coverage",
    "new_tiles",
    "attacks",
    "raw_all",
)


def counts(game, assign):
    row = Counter(game_stats(game))
    result = game["results"][game["seat"] - 1]
    row.update(wins=int(result == 1), draws=int(result == 0), losses=int(result == -1))
    if assign:
        need(not row["inclusive_unschedulable_turns"], "still incompatible")
    for grade in game["turn_details"]:
        fog = grade["fog"]
        old = fog["original_orders"]
        if fog["victory"]:
            row["win_misses"] += sum(
                o[0] == 2 and not done
                for o, done in zip(grade["orders"], grade["completed"], strict=True)
            )
            continue
        if row["terminal_other_turns"] and grade is game["turn_details"][-1]:
            continue
        if old is not None:
            row["changed"] += 1
            row["net_removed"] += len(old) - len(grade["orders"])
            row["substituted"] += sum(o not in old for o in grade["orders"])
        seen = set(fog["revealed"])
        for order, area, met, held in zip(
            grade["orders"],
            fog["targets"],
            grade["completed"],
            grade["initially_met"],
            strict=True,
        ):
            if order[0] != 2 or held:
                continue
            need(bool(area), "empty exploration")
            if not met:
                row["uncovered_misses" if set(area) - seen else "covered_misses"] += 1
    row["other_open"] = row["ordinary_open_orders"] - row["ordinary_explore_orders"]
    row["other_met"] = (
        row["ordinary_open_completed"] - row["ordinary_explore_completed"]
    )
    need(
        row["ordinary_explore_orders"] - row["ordinary_explore_completed"]
        == row["covered_misses"] + row["uncovered_misses"],
        "unclassified misses",
    )
    return row


def paired(rows, draws=10000, seed=21821):
    n = len(next(iter(rows.values()))) // 2
    need(n > 0 and all(len(a) == 2 * n for a in rows.values()), "unpaired sample")
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    weights = np.vstack([np.ones(n), weights])

    def lookup(row, name):
        return row.get("ordinary_" + name, row[name])

    def estimate(games):
        vals = [
            [(lookup(r, a) * scale, lookup(r, b)) for a, b, scale in RATES.values()]
            for r in games
        ]
        per_map = np.asarray(vals).reshape(n, 2, -1).sum(axis=1)
        totals = (weights @ per_map).reshape(draws + 1, -1, 2)
        need((totals[:, :, 1] > 0).all(), "empty denominator")
        return totals[:, :, 0] / totals[:, :, 1]

    samples = {k: estimate(v) for k, v in rows.items()}
    rates = {
        k: dict(zip(RATES, a[0].tolist(), strict=True)) for k, a in samples.items()
    }
    differences = {}
    for i, arm in enumerate(rows):
        for other in list(rows)[:i]:
            diff = samples[arm] - samples[other]
            ci = np.percentile(diff[1:], [2.5, 97.5], axis=0)
            differences[f"{arm}-{other}"] = dict(
                zip(RATES, np.vstack([diff[0], ci]).T.tolist(), strict=True)
            )
    return {
        "maps": n,
        "draws": draws,
        "bootstrap_seed": seed,
        "rates": rates,
        "differences": differences,
    }


def summarize(directory, group, arms):
    frozen = directory / "frozen.json"
    meta = json.loads(frozen.read_bytes())
    identity = {"binary": meta["binary"], "lock": digest(frozen)}
    need(meta["protocol"] == digest(STUDY / "protocol.json"), "protocol changed")
    result = {"identity": identity, "panels": GROUPS[group], "summary": {}}
    rows, reference = {}, None
    for arm in arms:
        games, info, keys, reveal, paths = [], [], [], Counter(), {}
        for panel in result["panels"]:
            path = directory / panel / (arm + ".json")
            data = json.loads(path.read_bytes())
            paths[panel] = digest(path)
            need(data["identity"] == identity, "mixed binaries")
            if panel not in TIMING:
                need(
                    meta["seeds"][panel] == digest(STUDY / panel / "seeds.json"),
                    "changed seeds",
                )
            stats = validate(data, arm, panel)
            perf = data["performance"]
            if ARMS[arm][2]:
                need(perf["reveal"]["boards"] == perf["roots"], "missing GPU telemetry")
                reveal.update(perf["reveal"])
            info.append(
                {
                    "panel": panel,
                    "loop": data["elapsed"],
                    "wall": data["wall"],
                    "wdl": stats["wdl"],
                    "held": stats["held_lost"],
                    "roots": perf["roots"],
                    "edges": sum(data["usage"]["steps"].values()),
                    "reranked": perf["reranked"],
                    "parity": data.get("parity"),
                }
            )
            keys += [(g["seed"], g["seat"]) for g in data["games"]]
            if panel not in TIMING:
                games.extend(counts(g, ARMS[arm][1]) for g in data["games"])
        if reference is None:
            reference = keys
        need(reference == keys and len(set(keys)) == len(keys), "seed-pair mismatch")
        agg = {
            "panels": info,
            "files": paths,
            "reveal": reveal,
            "median_loop": median(p["loop"] for p in info),
            "median_wall": median(p["wall"] for p in info),
            "lost": sum(p["held"][1] for p in info),
        }
        if games:
            rows[arm] = games
            agg["counts"] = sum(games, Counter())
            need(
                sum(p["wdl"][0] for p in info) == agg["counts"]["wins"],
                "win total differs",
            )
        result["summary"][arm] = agg
    if rows:
        result.update(paired(rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=PRIMARY)
    parser.add_argument("--run", default="r1")
    parser.add_argument("--tag")
    args = parser.parse_args()
    tag = args.tag or args.group
    need(tag.isidentifier() and args.run.isidentifier(), "invalid path")
    directory = STUDY / args.run
    result = summarize(directory, args.group, args.arms)
    outfile = directory / (tag + ".json")
    if outfile.exists():
        need(json.loads(outfile.read_bytes()) == result, "changed results")
    else:
        write(outfile, result)
    for arm, v in result["summary"].items():
        print(
            arm,
            "loop",
            [round(i["loop"], 3) for i in v["panels"]],
            "wall",
            round(v["median_wall"], 3),
            "held losses",
            v["lost"],
        )
        if "counts" in v:
            c = v["counts"]
            print(
                [c.get(k, 0) for k in ("wins", "draws", "losses")],
                {k: round(result["rates"][arm][k], 4) for k in REPORT},
            )
            print(
                {
                    k: c.get(k, 0)
                    for k in (
                        "changed",
                        "net_removed",
                        "substituted",
                        "win_misses",
                        "covered_misses",
                        "uncovered_misses",
                    )
                }
            )
    for key, v in result.get("differences", {}).items():
        if key.endswith("-control") or key == "both-assign":
            print(key, {k: [round(x, 4) for x in v[k]] for k in REPORT})


if __name__ == "__main__":
    main()
