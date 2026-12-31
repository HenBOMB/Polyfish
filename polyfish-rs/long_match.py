"""Separate candidate coverage from ranking errors on complete own-turn trajectories."""

import json
from collections import Counter

from goal_executor_report import turns
from long_executor import RUN


def classify(row):
    engine = row["engine"]
    lines = row["lines"]

    def legal(a):
        return a["real"]["used"] == len(a["path"])

    def sufficient(a):
        label = a["real"]
        return legal(a) and (
            label["key"] > engine["key"]
            or (label["key"] == engine["key"] and label["value"] >= engine["score"] - 0.00001)
        )

    if sufficient(lines[0]):
        return "matches_or_beats"
    if any(sufficient(a) for a in lines[: row["tie"]]):
        return "available_in_tie"
    if any(sufficient(a) for a in lines):
        return "different_goal_rank"
    if engine["missing"] is not None:
        return "missing_code"
    return "absent_after_search"


def analyze(split):
    path = RUN / split / "base_panel.json"
    games = json.loads(path.read_text())
    root = {}
    whole = {}
    for g in games["games"]:
        for grade, moves in turns(g):
            ident = (g["seed"], g["seat"], grade["turn"])
            assert ident not in whole
            whole[ident] = {"moves": moves, "grade": grade, "issues": Counter()}
        ply = 0
        for trace in g["traces"]:
            ident = (g["seed"], g["seat"], trace["turn"])
            root[(*ident, ply)] = trace
            ply += trace["used"]
            if ply == len(whole[ident]["moves"]):
                ply = 0
        assert ply == 0
    assert len(root) == games["performance"]["roots"]
    counts = Counter()
    how = Counter()
    detail = Counter()
    missing = Counter()
    recovery = Counter()
    first_turn = Counter()
    matched = Counter()
    with path.with_suffix(".jsonl").open() as stream:
        for raw in stream:
            row = json.loads(raw)
            ident = tuple(row["id"])
            trace = root.pop(ident)
            turn = whole[ident[:3]]
            assert turn["grade"]["orders"] == row["orders"]
            lines = row["lines"]
            assert lines[0]["path"] == trace["plan"]
            assert len(lines) <= 12 and all(a["key"] == lines[0]["key"] for a in lines[: row["tie"]])
            engine = row["engine"]
            for a in lines:
                if a["path"] == engine["path"]:
                    detail["engine_survived"] += 1
                    if a["real"]["used"] == len(a["path"]):
                        assert a["real"]["key"] == engine["key"]
                        assert abs(a["real"]["value"] - engine["score"]) < 0.00001
                        detail["engine_replayed"] += 1
                    break
            category = classify(row)
            turn["issues"][category] += 1
            if ident[3] == 0:
                first_turn[category] += 1
            if category == "available_in_tie":
                chosen = lines[0]
                if chosen["real"]["used"] != len(chosen["path"]):
                    recovery["incomplete_replay"] += 1
                elif chosen["real"]["key"] < engine["key"]:
                    recovery["lower_goal_key"] += 1
                else:
                    recovery["lower_strength"] += 1
            if (
                len(lines[0]["path"]) == len(engine["path"])
                and lines[0]["path"][-1][0] == engine["path"][-1][0]
            ):
                matched[category] += 1
            counts[category] += 1
            if category == "missing_code":
                missing[engine["path"][engine["missing"]][0]] += 1
            if "packed" in row:
                detail["rerank_eligible"] += 1
                if category == "available_in_tie":
                    detail["rerank_recoverable"] += 1
            if category != "matches_or_beats":
                first = lines[0]
                if first["real"]["used"] < len(first["path"]):
                    how["incomplete_replay"] += 1
                elif first["real"]["key"] < engine["key"]:
                    how["lower_goal_key"] += 1
                else:
                    how["lower_strength"] += 1
    assert not root
    affected = Counter()
    for turn in whole.values():
        affected.update(turn["issues"].keys())
        if set(turn["issues"]) == {"matches_or_beats"}:
            affected["all_match"] += 1
    result = {
        "games": len(games["games"]),
        "turns": len(whole),
        "searches": sum(counts.values()),
        "breakdown": counts,
        "affected_turns": affected,
        "category": how,
        "missing_kind": missing,
        "cross_checks": detail,
        "tied_alternatives": recovery,
        "at_turn_start": first_turn,
        "same_length_and_last_kind": matched,
    }
    print(split, result)
    (path.parent / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    for name in ("pilot", "panel", "hold"):
        analyze(name)
    a, b = [json.loads((RUN / "pilot" / f"base_{label}.json").read_text()) for label in ("metal", "panel")]
    assert a["games"] == b["games"]
    print("diagnostics preserve full histories")
