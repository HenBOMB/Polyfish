"""Recount initially open orders across every executed action in a turn."""

import argparse
import json
from collections import Counter

from goal_executor_report import turns
from long_budget_data import BUDGET
from long_continuation_targets import require

TASKS = ("capture", "approach", "explore", "defend", "save_for_tech", "attack")


def grade(details, actions):
    opened = [
        (TASKS[k], source, dest, completed)
        for (k, source, dest), completed, ready in zip(
            details["orders"],
            details["completed"],
            details["initially_met"],
            strict=True,
        )
        if not ready
    ]
    failed = {k for k, s, d, done in opened if not done}
    steps = {(s, d) for kind, s, d, option in actions if kind == 2}
    counts = Counter(
        turns=1,
        actions=len(actions),
        eligible=int(bool(opened)),
        incomplete=int(bool(failed)),
        only_explore=int(failed == {"explore"}),
        mixed_explore=int(len(failed) > 1 and "explore" in failed),
    )
    for k, s, d, done in opened:
        counts[k + "_orders"] += 1
        counts[k + "_missed"] += int(not done)
        if k == "explore" and not done and (s, d) not in steps:
            counts["explore_without_direct_step"] += 1
    return counts


def summarize(arm, panels):
    total = Counter()
    seen = set()
    for panel in panels:
        raw = json.loads((BUDGET.parent / panel / (arm + ".json")).read_bytes())
        total["forecast_edges"] += sum(raw["usage"]["steps"].values())
        for game in raw["games"]:
            uid = game["seed"], game["seat"]
            require(
                uid not in seen and game["terminal"], "duplicate or incomplete game"
            )
            seen.add(uid)
            row = Counter()
            for details, actions in turns(game):
                row.update(grade(details, actions))
            stats = game["metrics"]
            expected = sum(stats["required_by_count"][1:])
            completed = sum(stats["all_required_met_by_count"][1:])
            require(
                row["turns"] == stats["turns"]
                and row["actions"] == stats["actions"]
                and row["eligible"] == expected
                and row["incomplete"] == expected - completed,
                "whole-turn audit mismatch",
            )
            total.update(row)
    require(all((seed, 3 - seat) in seen for seed, seat in seen), "unpaired panel")
    return dict(
        total, games=len(seen), edges_per_turn=total["forecast_edges"] / total["turns"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panels", nargs="+")
    p.add_argument("--arms", nargs="+", required=True)
    opt = p.parse_args()
    print(json.dumps({arm: summarize(arm, opt.panels) for arm in opt.arms}, indent=2))
