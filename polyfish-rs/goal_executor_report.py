"""Audit completed own turns and compute paired map-level intervals."""

import json
from collections import defaultdict
from itertools import groupby

import numpy as np

from goal_executor import OUT, SPLITS


def turns(game):
    groups = groupby(game["traces"], key=lambda trace: trace["turn"])
    for i, ((turn, searches), grade) in enumerate(zip(groups, game["turn_details"], strict=True)):
        assert grade["seat"] == game["seat"] and turn == grade["turn"]
        moves = []
        for search in searches:
            plan = search["plan"]
            assert 0 < search["used"] <= len(plan) <= 10
            assert all(c[0] != 10 for c in plan[:-1])
            moves.extend(plan[: search["used"]])
        assert all(m[0] != 10 for m in moves[:-1])
        assert moves[-1][0] == 10 or i + 1 == len(game["turn_details"])
        yield grade, moves


def grade_row(t):
    todo = [ok for held, ok in zip(t["initially_met"], t["completed"], strict=True) if not held]
    return np.array(
        [
            int(bool(todo) and all(todo)),
            int(bool(todo)),
            sum(todo),
            len(todo),
            int(bool(t["orders"]) and all(t["completed"])),
            int(bool(t["orders"])),
        ]
    )


def audit(data, split="test", *, seeds=None):
    if seeds is None:
        base, n = SPLITS[split]
        seeds = range(base, base + n)
    else:
        base, n = None, len(seeds)
        assert n == len(set(seeds))
    assert data["base"] == base and data["maps"] == n
    games = data["games"]
    assert [(g["seed"], g["seat"]) for g in games] == [(s, p) for s in seeds for p in (1, 2)]
    deltas = []
    results = []
    kinds = np.zeros(11, dtype=int)
    protected = lost = 0
    misses = defaultdict(int)
    by_count = defaultdict(lambda: [0, 0])
    no_orders = 0
    for g in games:
        results.append(g["results"][g["seat"] - 1])
        assert g["terminal"] and g["board_size"] == 11
        rows = []
        count = 0
        for t, moves in turns(g):
            rows.append(grade_row(t))
            if not t["orders"]:
                no_orders += 1
            by_count[int(rows[-1][3])][0] += int(rows[-1][0])
            by_count[int(rows[-1][3])][1] += 1
            for (kind, s, d), ok, held in zip(t["orders"], t["completed"], t["initially_met"], strict=True):
                if ok or held:
                    continue
                if kind == 2:
                    attempted = any(c[:3] == [2, s, d] for c in moves)
                    misses["scout_moved" if attempted else "scout_other"] += 1
                elif kind == 4 and t["funding"] is not None:
                    misses["tech_gap" if t["funding"]["before"]["gap"] > 0 else "tech_affordable"] += 1
                else:
                    misses[f"kind_{kind}"] += 1
            for initial, ok in zip(t["initially_met"], t["completed"], strict=True):
                protected += int(initial)
                lost += int(initial and not ok)
            for c in moves:
                kinds[c[0]] += 1
                count += 1
        assert count == g["metrics"]["actions"]
        assert len(rows) == g["metrics"]["turns"]
        delta = np.sum(rows, axis=0)
        assert delta[0] == sum(g["metrics"]["all_required_met_by_count"][1:])
        assert delta[1] == sum(g["metrics"]["required_by_count"][1:])
        deltas.append([*delta, (results[-1] + 1) * 0.5, 1])
    perf = data["performance"]
    assert kinds.tolist() == perf["actions"]
    assert sum(perf["accepted"]) == int(kinds.sum()) and perf["accepted"][0] == perf["roots"]
    assert sum(perf["plans"]) == perf["roots"]
    elapsed = data["elapsed"]
    maps = np.array(deltas).reshape(n, 2, -1).sum(axis=1)
    summary = {
        "counts": maps.sum(axis=0).tolist(),
        "misses": dict(misses),
        "required_by_count": dict(by_count),
        "no_orders": no_orders,
        "unlocked": perf["unlocked"],
        "avg_search_ms_per_batch": 1000 * perf["search"] / perf["batches"],
        "prepare": perf["prepare"],
        "search": perf["search"],
        "apply": perf["apply"],
        "rates": rates(maps.sum(axis=0)).tolist(),
        "wdl": [results.count(i) for i in [1, 0, -1]],
        "held_lost": [protected, lost],
        "kinds": kinds.tolist(),
        "elapsed": elapsed,
        "games_s": len(games) / elapsed,
        "own_actions_s": int(kinds.sum()) / elapsed,
        "mean_plan": np.dot(perf["plans"], np.arange(11)).item() / perf["roots"],
        "mean_batch": perf["roots"] / perf["batches"],
        "search_roots_s": perf["roots"] / perf["search"],
        "search_and_prepare_roots_s": perf["roots"] / (perf["search"] + perf["prepare"]),
        "suffix_legal": [sum(perf["accepted"][1:]), sum(perf["attempts"][1:])],
        "newly_legal": sum(perf["unlocked"]),
        "mixed": perf["mixed"],
        "met": data["stats"]["met"],
        "orders": data["stats"]["orders"],
    }
    return maps, summary


def rates(x):
    return x[..., ::2] / np.maximum(x[..., 1::2], 1)


def paired(a, b):
    ids = np.random.default_rng(832).integers(len(a), size=(10000, len(a)))
    delta = rates(a[ids].sum(axis=1)) - rates(b[ids].sum(axis=1))
    return {
        "delta": (rates(a.sum(0)) - rates(b.sum(0))).tolist(),
        "ci": np.quantile(delta, [0.025, 0.975], axis=0).T.tolist(),
    }


def same_start(full, blind):
    out = defaultdict(int)
    for left, right in zip(full["games"], blind["games"], strict=True):
        for (lt, lm), (rt, rm) in zip(turns(left), turns(right), strict=False):
            if (
                lt["turn"] != rt["turn"]
                or lt["orders"] != rt["orders"]
                or lt["initially_met"] != rt["initially_met"]
            ):
                break
            if grade_row(lt)[1]:
                out["eligible"] += 1
                out["conditioned"] += int(grade_row(lt)[0])
                out["blind"] += int(grade_row(rt)[0])
                out["sequences_changed"] += int(lm != rm)
            if lm != rm:
                break
    return dict(out)


def repeats(name, base):
    times = [base["elapsed"]]
    search = [base["performance"]["search"]]
    for i in [2, 3]:
        path = OUT / "test" / f"{name}_{i}.json"
        if path.exists():
            trial = json.loads(path.read_text())
            assert trial["games"] == base["games"]
            times.append(trial["elapsed"])
            search.append(trial["performance"]["search"])
    return {
        "elapsed": times,
        "search": search,
        "median_games_s": len(base["games"]) / float(np.median(times)),
        "median_roots_s": base["performance"]["roots"] / float(np.median(search)),
    }


def follow():
    folder = OUT / "follow"
    if not (folder / "vacancies.json").exists():
        return
    a = json.loads((folder / "vacancies.json").read_text())
    b = json.loads((folder / "baseline.json").read_text())
    assert a["config"] == dict(b["config"], vacancies=True) and not b["config"]["vacancies"]
    new, trial = audit(a, "follow")
    old, baseline = audit(b, "follow")
    result = {"vacancies": trial, "baseline": baseline, "paired": paired(new, old)}
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    directory = OUT / "test"
    names = ["bound", "policy", "metal", "blind", "exact"]
    records = {name: json.loads((directory / f"{name}.json").read_text()) for name in names}
    cfg = records["metal"]["config"]
    for name in ("exact", "policy", "bound", "blind"):
        other = records[name]["config"]
        for key in ("margin", "depth", "width", "burst", "audit"):
            assert cfg[key] == other[key]
        assert other["blind"] == (name == "blind")
    assert not cfg["blind"] and cfg["audit"]
    maps = {}
    summary = {}
    for name, data in records.items():
        maps[name], summary[name] = audit(data)
        print(name, summary[name])
    diffs = {name: paired(maps["metal"], maps[name]) for name in names if name != "metal"}
    paired_start = same_start(records["metal"], records["blind"])
    print("paired", diffs, "common start", paired_start)
    timings = {name: repeats(name, records[name]) for name in ("metal", "exact")}
    follow()
    (directory / "summary.json").write_text(
        json.dumps({"arms": summary, "vs": diffs, "same_start": paired_start, "timings": timings}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
