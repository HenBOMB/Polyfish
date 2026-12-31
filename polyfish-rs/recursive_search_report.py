"""Audit paired attack plans and full games, clustering outcomes by map."""

import argparse
import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from recursive_search import ARMS, SEARCH, WEIGHT, choose


def load(folder, arm):
    with gzip.open(folder / f"{arm}.json.gz", "rt") as stream:
        return json.load(stream)


def score(deltas):
    return sum(a * b for a, b in zip(WEIGHT, deltas))


def compare(q, name):
    scores = q["scores"]
    assert choose(scores) == q["exact"] and choose(scores, 1) == q["greedy"]
    if name == "base":
        pick = [0, 1]
    elif name in ("greedy", "exact"):
        pick = q[name]
    else:
        pick = q[name]["pick"]
    first = q["plans"][pick[0]][0]
    best = q["plans"][q["exact"][0]][0]
    v = [max(score(row[:t]) for t in range(1, len(row) + 1)) for row in scores]
    optimum = max(v)
    loss = optimum - max(x for x, path in zip(v, q["plans"]) if path[0] == first)
    prefix = scores[pick[0]][: pick[1]]
    out = {
        "agree": first == best,
        "optimal": loss == 0,
        "regret": loss / 200000,
        "severe": loss >= 200000,
        "plan_loss": (optimum - score(prefix)) / 200000,
        "length": pick[1],
        "multi": pick[1] > 1,
        "illegal": len(prefix) < pick[1],
        "changed": first != 0,
    }
    audit, reveal = q["audits"][pick[0]]
    actual = audit[: pick[1]]
    values = [max(score(row[:t]) for t in range(1, len(row) + 1)) for row, _ in q["audits"]]
    gap = max(values) - max(x for x, path in zip(values, q["plans"]) if path[0] == first)
    out.update(
        real_illegal=len(actual) < pick[1],
        reveal=0 < (reveal or 0) <= pick[1],
        past_reveal=0 < (reveal or 0) < pick[1],
        mismatch=actual != prefix,
        real_regret=gap / 200000,
        real_optimal=gap == 0,
        real_plan_loss=(max(values) - score(actual)) / 200000,
    )
    return out


def summary(rows):
    if not rows:
        return {}
    return {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}


def panel(games):
    cases = [q for g in games for q in g["searches"]]
    result = {}
    for q in cases:
        q["max"] = max(map(len, q["scores"]))
        assert len(q["codes"]) == len({tuple(c) for c in q["codes"]})
    result["depths"] = dict(Counter(q["max"] for q in cases))
    result["n"] = len(cases)
    result["turns"] = sum(len({q["turn"] for q in g["searches"]}) for g in games)
    result["engine_s"] = sum(x["engine_s"] for x in cases)
    result["steps"] = sum(len(v) for x in cases for v in x["scores"])
    result["engine_lengths"] = dict(Counter(q["exact"][1] for q in cases))
    turns = defaultdict(list)
    for game in games:
        for q in game["searches"]:
            turns[(game["seed"], game["seat"], q["turn"])].append(q)
    assert len(turns) == result["turns"]
    result["by_turn"] = {}
    for name in ("base", "greedy", "local1", "raw1", "raw", "local", "exact"):
        entries = []
        for group in turns.values():
            rows = [compare(q, name) for q in group]
            entries.append(
                {
                    "all_best": all(q["optimal"] for q in rows),
                    "all_real_best": all(q["real_optimal"] for q in rows),
                    "real_loss": sum(q["real_regret"] for q in rows),
                }
            )
        result["by_turn"][name] = summary(entries)
    for arm, one in (("raw", "raw1"), ("local", "local1"), ("exact", "greedy")):
        counts = Counter()
        for q in cases:
            i = q[arm]["pick"][0] if arm != "exact" else q[arm][0]
            j = q[one]["pick"][0] if one != "greedy" else q[one][0]
            if q["plans"][i][0] != q["plans"][j][0]:
                a, b = compare(q, arm), compare(q, one)
                counts["changed"] += 1
                for key in ("regret", "real_regret"):
                    status = "better" if a[key] < b[key] else "worse" if a[key] > b[key] else "tie"
                    counts[f"{key}_{status}"] += 1
        result[arm + "_vs_one"] = dict(counts)
    for group, subset in [
        ("all", cases),
        ("deep", [q for q in cases if q["max"] >= 2]),
        ("five", [q for q in cases if q["max"] == 5]),
        ("decisive", [q for q in cases if not compare(q, "greedy")["optimal"]]),
    ]:
        result[group] = {"n": len(subset)}
        for name in ("base", "greedy", "local1", "raw1", "raw", "local", "exact"):
            result[group][name] = summary([compare(q, name) for q in subset])
    return result


def check_first(panel_run, run):
    baseline = {(g["seed"], g["seat"]): g for g in panel_run["games"]}
    arm = run["arm"]
    for g in run["games"]:
        base = baseline[g["seed"], g["seat"]]
        if not base["searches"]:
            assert g["history"] == base["history"]
            continue
        first, actual = base["searches"][0], g["searches"][0]
        assert all(first[k] == actual[k] for k in ("turn", "ply", "codes", "plans"))
        if arm == "panel":
            continue
        pick = first["exact"] if arm == "engine" else first["greedy"] if arm == "greedy" else first[arm]["pick"]
        assert actual["first"] == first["plans"][pick[0]][0], (arm, g["seed"], g["seat"])


def check_game(g):
    history = g["history"]
    start, seen, own_turns = 0, 0, 0
    for i, (turn, seat, code) in enumerate(history):
        if i and history[i - 1][:2] != [turn, seat]:
            assert history[i - 1][2][0] == 10
            start = i
        if start == i and seat == g["seat"]:
            own_turns += 1
        if seat != g["seat"] or seen >= len(g["searches"]):
            continue
        row = g["searches"][seen]
        if (row["turn"], row["ply"]) == (turn, i - start):
            assert row["codes"][row["first"]] == code and code[0] == 1
            assert row["plans"][row["choice"][0]][0] == row["first"]
            seen += 1
    assert seen == len(g["searches"])
    return own_turns


def game_scores(run):
    games = sorted(run["games"], key=lambda g: (g["seed"], g["seat"]))
    n = len(games)
    assert n == run["n"] * 2
    if run["arm"] == "panel":
        for a, b in zip(games[::2], games[1::2]):
            assert a["history"] == b["history"] and a["outcome"] == -b["outcome"], a["seed"]
    turns = sum(check_game(g) for g in games)
    q = [r for g in games for r in g["searches"]]
    switched = [r for r in q if r["first"]]
    scores = np.array([g["outcome"] for g in games])
    changed_turns = sum(len({q["turn"] for q in g["searches"] if q["first"]}) for g in games)
    stats = {
        "count": n,
        "wins": int(sum(scores > 0)),
        "draws": int(sum(scores == 0)),
        "losses": int(sum(scores < 0)),
        "turns": turns,
        "changed_turns": changed_turns,
        "searches": len(q),
        "switches": len(switched),
        "games_changed": sum(any(q["first"] for q in g["searches"]) for g in games),
        "multi": sum(r["choice"][1] > 1 for r in q),
        "five": sum(r["choice"][1] == 5 for r in q),
        "elimination": sum(g["elimination"] for g in games),
        "points": float((scores.mean() + 1) / 2),
        "time": run["elapsed"],
        "search_s": sum(r["s"] for r in run["timing"]) if run["timing"] else sum(r["engine_s"] for r in q),
    }
    return stats, (scores + 1) / 2


def paired(a, b):
    maps = (a - b).reshape(-1, 2).mean(1)
    rng = np.random.default_rng(591311)
    resamples = rng.choice(maps, size=(10000, len(maps))).mean(1)
    lo, hi = np.quantile(resamples, [0.025, 0.975])
    return {
        "diff": float(maps.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "better": int(sum(a > b)),
        "worse": int(sum(a < b)),
    }


def report(folder):
    panel_run = load(folder, "panel")
    seeds = set(range(panel_run["base"], panel_run["base"] + panel_run["n"]))
    from recursive_data import OUT, ROOT

    with (ROOT / "tests/fixtures/eval_seeds.json").open() as f:
        assert seeds.isdisjoint(row["seed"] for row in json.load(f)["seeds"])
    for file in OUT.rglob("split.json"):
        for split in json.loads(file.read_text()).values():
            assert seeds.isdisjoint(split), file
    diag = panel(panel_run["games"])
    print("Depths", diag["depths"], "engine selected", diag["engine_lengths"], "turns", diag["turns"])
    for kind in ("raw", "local"):
        s = [r for r in panel_run["timing"] if r["kind"] == kind]
        assert sum(r["n"] for r in s) == diag["n"]
        diag[kind + "_s"] = sum(r["s"] for r in s)
        diag[kind + "_steps"] = sum(r["steps"] for r in s)
    print("ms/root", {k: round(diag[k + "_s"] * 1000 / diag["n"], 4) for k in ("engine", "raw", "local")})
    for name in ("base", "greedy", "raw1", "local1", "raw", "local", "exact"):
        print(name, {k: round(v, 4) for k, v in diag["all"][name].items()})
    outcomes, scores = {}, {}
    for arm in ARMS:
        run = load(folder, arm)
        assert all(run[k] == panel_run[k] for k in ("n", "base", "threads", "workers", "model"))
        check_first(panel_run, run)
        outcomes[arm], scores[arm] = game_scores(run)
    contrasts = {}
    for a, b in [
        ("engine", "panel"),
        ("raw", "panel"),
        ("local", "panel"),
        ("raw", "engine"),
        ("local", "engine"),
        ("engine", "greedy"),
        ("raw", "raw1"),
        ("local", "local1"),
        ("local", "raw"),
    ]:
        contrasts[f"{a}-{b}"] = paired(scores[a], scores[b])
    result = {"panel": diag, "outcomes": outcomes, "contrasts": contrasts}
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for a, v in contrasts.items():
        print(a, *(round(x * 100, 2) for x in (v["diff"], v["lo"], v["hi"])))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    report(SEARCH / p.parse_args().folder)
