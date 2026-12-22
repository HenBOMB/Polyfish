"""Summarize same-board action ranks and sampled, paired arena continuations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean, median


def rate_ranks(rows, field):
    ranks = [row[field] for row in rows]
    return {
        "decisions": len(rows),
        "median_rank": median(ranks),
        "top": {k: mean(rank <= k for rank in ranks) for k in (1, 3, 5, 10)},
        "beats_other_legal": mean((row["choices"] - row[field]) / (row["choices"] - 1) for row in rows),
    }


def summarize(games):
    by_seed = defaultdict(lambda: [0, 0])
    decisions, disagreements = [], []
    forks, fork_value = Counter(), Counter()
    teacher_better_ranks = []
    for game in games:
        audit = game["actor_audit"]
        rows = audit["decisions"]
        if len(rows) != game["metrics"]["actions"]:
            raise ValueError("the audit did not cover every learner action")
        decisions.extend(rows)
        misses = [row for row in rows if not row["same_action"]]
        disagreements.extend(misses)
        same = len(rows) - len(misses)
        probe = audit["continuation"]
        counts = by_seed[game["seed"]]
        counts[0] += same
        counts[1] += len(rows)
        if bool(misses) != bool(probe):
            raise ValueError("each game with at least one disagreement needs a probe")
        if probe:
            row = rows[probe["decision"]]
            if row["same_action"]:
                raise ValueError("the continuation did not branch on a disagreement")
            delta = probe["actor"] - probe["teacher"]
            if delta > 0:
                # The sampled branch represents all disagreements in this game.
                counts[0] += len(misses)
            if delta < 0:
                teacher_better_ranks.append(row["teacher_actor_rank"])
            forks["actor" if delta > 0 else "teacher" if delta < 0 else "tied"] += 1
            if delta:
                gap = row["value_teacher_gap"]
                fork_value["correct" if delta * gap < 0 else "wrong" if gap else "tied"] += 1
    unforced = [row for row in decisions if row["choices"] > 1]
    same = len(decisions) - len(disagreements)
    map_counts = tuple(by_seed.values())
    counts = [sum(x) for x in zip(*map_counts, strict=True)]
    rng = random.Random(12)
    bootstrap = []
    for _ in range(5000):
        hits, total = [sum(x) for x in zip(*rng.choices(map_counts, k=len(map_counts)), strict=True)]
        bootstrap.append(hits / total)
    bootstrap.sort()
    result = {
        "maps": len(by_seed),
        "games": len(games),
        "wins": sum(game["results"][game["seat"] - 1] > 0 for game in games),
        "actions": len(decisions),
        "actions_with_choices": len(unforced),
        "same_action": same,
        "same_action_unforced": same - (len(decisions) - len(unforced)),
        "same_action_rate": same / len(decisions),
        "same_action_unforced_rate": mean(row["same_action"] for row in unforced),
        "median_choices": median(row["choices"] for row in unforced),
        "random_top_one": mean(1 / row["choices"] for row in unforced),
        "actor": rate_ranks(unforced, "teacher_actor_rank"),
        "actor_disagreements": {
            **rate_ranks(disagreements, "teacher_actor_rank"),
            "median_logit_gap": median(row["actor_gap"] for row in disagreements),
        },
        "value": rate_ranks(unforced, "teacher_value_rank"),
        "value_when_actor_disagrees": {
            "prefers_teacher": sum(row["value_teacher_gap"] > 0 for row in disagreements),
            "ties_teacher": sum(row["value_teacher_gap"] == 0 for row in disagreements),
        },
        "same_or_strictly_better_estimate": counts[0] / counts[1],
        "same_or_strictly_better_map_ci95": [bootstrap[125], bootstrap[-126]],
        "sampled_continuations": forks,
        "teacher_ranks_on_better_continuations": sorted(teacher_better_ranks),
        "value_on_different_outcome_forks": fork_value,
        "by_teacher_move": {
            kind: rate_ranks([r for r in unforced if r["teacher_kind"] == kind], "teacher_actor_rank")
            for kind in sorted({r["teacher_kind"] for r in unforced})
        },
    }
    if all("outstanding" in row for row in unforced):
        active = [row for row in unforced if row["outstanding"]]
        result["outstanding_orders"] = {
            "decisions": len(active),
            "same_action": sum(row["same_action"] for row in active),
            "actor_serves_order": sum(row["actor_serves_order"] for row in active),
            "strategist_serves_order": sum(row["teacher_serves_order"] for row in active),
            "actor_only_serves_order": sum(
                row["actor_serves_order"] and not row["teacher_serves_order"] for row in active
            ),
            "strategist_only_serves_order": sum(
                row["teacher_serves_order"] and not row["actor_serves_order"] for row in active
            ),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--references", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    games = []
    for report, reference in zip(args.reports, args.references, strict=True):
        new = json.loads(report.read_text())["rows"]
        old = json.loads(reference.read_text())["rows"]
        actual = {(r["seed"], r["seat"]): (r["results"], r["metrics"]["actions"]) for r in new}
        expected = {(r["seed"], r["seat"]): (r["results"], r["metrics"]["actions"]) for r in old}
        if actual != expected:
            raise ValueError(f"{report} changed recorded outcomes or action counts")
        games.extend(new)
    results = summarize(games)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
