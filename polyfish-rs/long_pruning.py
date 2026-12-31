"""Locate where engine plans first disappear, conditional on whole-turn histories."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from goal_executor_report import paired, turns
from long_executor import RUN
from long_match import classify
from world_pilot_fast_experiment import ACTIONS

KINDS = (*ACTIONS, "end")


def coverage(summary):
    counts = summary["by_map"]
    assert sum(sum(row.values()) for row in counts.values()) == summary["searches"]
    return {
        int(seed): (
            sum(row.values()) - row.get("missing_code", 0) - row.get("absent_after_search", 0),
            sum(row.values()),
        )
        for seed, row in counts.items()
    }


def compare_coverage(before, after):
    control, trial = coverage(before), coverage(after)
    if {s: n for s, (_, n) in control.items()} != {s: n for s, (_, n) in trial.items()}:
        raise ValueError("unmatched map counts")
    x, y = [np.array([rows[k] for k in sorted(rows)]) for rows in (control, trial)]
    return paired(y, x)


def report(split, label, reference=None):
    folder = RUN / split
    old, new = [json.loads((folder / f"{tag}.json").read_bytes()) for tag in ("base_panel", label)]
    assert old["games"] == new["games"]
    shadow = any(
        new["config"].get(key)
        for key in ("combat_vacancies", "refresh", "diverse", "open_margin", "envelope", "generator")
    )
    changes = Counter()
    option_errors = defaultdict(Counter)
    summon_conflicts = Counter()
    expected = {}
    seen = defaultdict(set)
    totals, failures, depth = Counter(), Counter(), Counter()
    by_length = defaultdict(Counter)
    repetitions = defaultdict(Counter)
    by_map = defaultdict(Counter)
    category, kinds, previous = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for game in new["games"]:
        counts = {grade["turn"]: len(moves) for grade, moves in turns(game)}
        ply = 0
        for trace in game["traces"]:
            t = trace["turn"]
            expected[game["seed"], game["seat"], t, ply] = trace["plan"]
            ply += trace["used"]
            if ply == counts[t]:
                ply = 0
        assert not ply
    with (folder / f"{label}.jsonl").open() as f, (folder / "base_panel.jsonl").open() as baseline:
        for raw, original in zip(f, baseline, strict=True):
            row = json.loads(raw)
            engine = row["engine"]
            loss = engine.pop("loss")
            control = json.loads(original)
            assert all(control[key] == row[key] for key in ("orders", "id"))
            assert all(control["engine"][key] == engine[key] for key in ("path", "key", "score"))
            if not shadow:
                baseline_loss = control["engine"].pop("loss", loss)
                assert baseline_loss == loss and row == control
            ident = tuple(row["id"])
            assert expected.pop(ident) == control["lines"][0]["path"]
            exact = engine["path"]
            assert (loss is None) == any(a["path"] == exact for a in row["lines"])
            status = classify(row)
            totals[status] += 1
            by_length[len(exact)][status] += 1
            by_map[ident[0]][status] += 1
            variants = [tuple(sorted(map(tuple, line["path"]))) for line in row["lines"]]
            executed = [
                (path, line["real"]["key"], line["real"]["value"])
                for path, line in zip(variants, row["lines"], strict=True)
                if line["real"]["used"] == len(line["path"])
            ]
            groups = ["all"]
            if len(exact) >= 7:
                groups.append("long")
            if status in ("absent_after_search", "missing_code") and loss["stage"] == "beam":
                groups.append("beam_miss")
            for group in groups:
                counts = repetitions[group]
                counts["searches"] += 1
                counts["slots"] += len(variants)
                counts["reordered"] += len(variants) - len(set(variants))
                counts["same_value"] += len(executed) - len(set(executed))
                counts["repeated_searches"] += int(len(executed) > len(set(executed)))
            if shadow:
                previous_status = classify(control)
                if previous_status != status:
                    changes[f"{previous_status} to {status}"] += 1
                if row["lines"][0]["path"] != control["lines"][0]["path"]:
                    changes["different_plan"] += 1
                for name, result in (("shadow", row), ("control", control)):
                    a = result["lines"][0]
                    if a["real"]["used"] != len(a["path"]):
                        changes[name + "_incomplete_replay"] += 1
            if status not in ("absent_after_search", "missing_code"):
                continue
            stage = loss["stage"]
            i = loss["depth"] - 1
            if stage == "missing" and engine["missing"] != i:
                stage = "prefix_unavailable"
            failures[stage] += 1
            depth[i + 1] += 1
            seen[ident[:3]].add(stage)
            category[status][stage] += 1
            kinds[stage][KINDS[exact[i][0]] if i < len(exact) else "finished"] += 1
            previous[stage][KINDS[exact[min(i, len(exact)) - 1][0]] if i else "start"] += 1
            if stage in ("missing", "generator") and i < len(exact):
                option_errors[stage][f"{KINDS[exact[i][0]]}_{exact[i][3]}"] += 1
                option_errors[stage + "_after"][
                    f"{KINDS[exact[i][0]]}_{KINDS[exact[i - 1][0]]}_{exact[i - 1][3]}"
                ] += 1
            if stage == "conflict_or_prerequisite" and exact[i][0] == 5:
                city = exact[i][1]
                prior = any(c[0] == 1 and c[1] == city for c in exact[:i])
                summon_conflicts["attack_from_city" if prior else "other"] += 1
            if stage == "missing" and not new["config"].get("refresh"):
                assert i == engine["missing"]
    assert not expected
    affected = Counter(s for stages in seen.values() for s in stages)
    out = {
        "games": len(new["games"]),
        "turns": sum(len(list(turns(game))) for game in new["games"]),
        "searches": sum(totals.values()),
        "totals": totals,
        "by_reference_length": dict(sorted(by_length.items())),
        "repetitions": repetitions,
        "by_map": by_map,
        "first_loss": failures,
        "by_category": category,
        "affected_turns": len(seen),
        "turns_by_stage": affected,
        "depth": depth,
        "action": kinds,
        "previous": previous,
        "changes": changes,
        "option_errors": option_errors,
        "summon_conflicts": summon_conflicts,
    }
    if reference:
        previous = json.loads((folder / f"{reference}_loss.json").read_text())
        out["paired"] = {reference: compare_coverage(previous, out)}
    (folder / f"{label}_loss.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("label")
    parser.add_argument("--reference", help="another arm audited against the same base panel")
    args = parser.parse_args()
    report(args.split, args.label, args.reference)
