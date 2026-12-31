"""Evaluate sequential elimination against beam on censored turn-start proposal tries."""

import json
import random
from collections import Counter, defaultdict
from statistics import mean
from time import perf_counter

from long_halving import Value, rank, search
from long_halving_panel import OUT, RUN, SPLITS, candidates, digest, prefixes

METHODS = ("beam", "half", "third")
EPS = 1e-5


class Trie:
    def __init__(self, proposals, strengths):
        self.edges = defaultdict(set)
        self.strength = strengths
        self.goals = {}
        for plan, goal in proposals:
            path = ()
            for action in plan:
                self.edges[path].add(action)
                path += (action,)
            if self.goals.setdefault(path, goal) != goal:
                raise ValueError("ambiguous goal")

    def children(self, path):
        return sorted(self.edges.get(path, ()))

    def evaluate(self, path):
        return Value(self.strength[path] if path else 0.0, self.goals.get(path))


def positions(cache):
    for split in SPLITS:
        path = RUN / split / "base_panel.jsonl"
        if digest(path) != cache["info"]["panels"][split]:
            raise ValueError("panel changed")
        with path.open() as stream:
            for raw in stream:
                row = json.loads(raw)
                if row["id"][3] or "packed" not in row or candidates(row) != "eligible":
                    continue
                yield row


def replay(row, forecasts, width, cap=None):
    proposals = [(tuple(map(tuple, l["path"][:-1])), l["key"]) for l in row["lines"]]
    values = dict(zip(prefixes(row), forecasts, strict=True))
    tree = Trie(proposals, values)
    openings = len(tree.children(()))
    # Common cap. No global access to the sorted finalists, their scores, or replay.
    if cap is None:
        cap = openings + (max(width, openings) * 9)
    arms = {}
    for method in METHODS:
        stop = tree.evaluate(()) if () in tree.goals else None
        arms[method] = search(tree.children, tree.evaluate, cap, method, width, stop)

    # Exhaustive reference and engine replay are available only after selection.
    all_values = {p: tree.evaluate(p) for p in tree.goals}
    full = min(tree.goals, key=lambda p: rank(p, all_values))
    best = tree.evaluate(full)
    exact = {}
    for line in row["lines"]:
        path = tuple(map(tuple, line["path"][:-1]))
        r = line["real"]
        if r["used"] == len(line["path"]):
            exact[path] = (r["key"], r["value"])
    ref = max(exact.values(), default=None)
    matched = len(exact) == len(tree.goals)
    common = matched and all(exact[p][0] == tree.goals[p] for p in exact)
    record = {
        "id": row["id"],
        "openings": openings,
        "plans": len(tree.goals),
        "cap": cap,
        "edges": len(values),
        "full": full,
        "all_replayed": matched,
        "all_keys_match": common,
        "distinct_goal_keys": len(set(tree.goals.values())),
        "decisive": common
        and any(k == ref[0] and v < ref[1] - EPS for k, v in exact.values()),
    }
    for method, result in arms.items():
        p = result.plan
        record[method] = {
            "plan": p,
            "edges": len(result.evaluated),
            "reached": p is not None,
            "same": p == full,
            "opening": p is not None and p[:1] == full[:1],
            "finalists": sum(q in tree.goals for q in result.evaluated)
            + int(() in tree.goals),
            "lost_goal": p is not None and tree.goals[p] < best.goal,
            "gap": best.strength - all_values[p].strength
            if p is not None and tree.goals[p] == best.goal
            else None,
            "real": exact.get(p),
            "optimal": p in exact
            and exact[p][0] == ref[0]
            and exact[p][1] >= ref[1] - EPS,
            "survivors": result.survivors,
            "allocations": result.allocations,
        }
    return record


def paired_intervals(rows, method, samples=10000):
    maps = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        cluster = maps[r["id"][0]]
        cluster[0] += 1
        cluster[1] += int(r[method]["same"]) - int(r["beam"]["same"])
        cluster[2] += int(r[method]["optimal"]) - int(r["beam"]["optimal"])
    rng = random.Random(4809)
    sample = list(maps.values())
    deltas = [[], []]
    for _ in range(samples):
        boot = rng.choices(sample, k=len(sample))
        total, model, engine = map(sum, zip(*boot))
        deltas[0].append(model / total)
        deltas[1].append(engine / total)
    return [
        [sorted(d)[i] for i in (samples // 40, samples - 1 - samples // 40)]
        for d in deltas
    ]


def compare(rows, method):
    counts = Counter()
    for r in rows:
        a, b = [r[m] for m in ("beam", method)]
        counts["changed_plan"] += a["plan"] != b["plan"]
        counts["changed_opening"] += (a["plan"] or ())[:1] != (b["plan"] or ())[:1]
        counts["full_net"] += int(b["same"]) - int(a["same"])
        counts["engine_net"] += int(b["optimal"]) - int(a["optimal"])
        for name, x, y in (
            ("full", a["same"], b["same"]),
            ("engine", a["optimal"], b["optimal"]),
        ):
            counts[name + "_gain"] += int(y and not x)
            counts[name + "_loss"] += int(x and not y)
    counts["full_95"], counts["engine_95"] = paired_intervals(rows, method)
    return counts


def stats(rows):
    out = {"turns": len(rows), "maps": len({r["id"][0] for r in rows})}
    if not rows:
        return out
    out["available_edges"] = sum(r["edges"] for r in rows)
    out["multi_goal"] = sum(r["distinct_goal_keys"] > 1 for r in rows)
    out["all_replayed"] = sum(r["all_replayed"] for r in rows)
    out["same_plan_across_arms"] = sum(
        len({r[m]["plan"] for m in METHODS}) == 1 for r in rows
    )
    out["openings"] = Counter(r["openings"] for r in rows)
    for name in METHODS:
        arms = [r[name] for r in rows]
        same_tier = [a["gap"] for a in arms if a["gap"] is not None]
        out[name] = {
            "edges": sum(a["edges"] for a in arms),
            "cost_histogram": Counter(a["edges"] for a in arms),
            "complete": sum(a["reached"] for a in arms),
            "matched_winner": sum(a["same"] for a in arms),
            "matched_opening": sum(a["opening"] for a in arms),
            "best_engine": sum(a["optimal"] for a in arms),
            "lost_goal": sum(a["lost_goal"] for a in arms),
            "mean_within_tier_gap": mean(same_tier) if same_tier else None,
            "third_ply": sum(len(a["survivors"]) >= 2 for a in arms),
            "turns_pruned": sum(any(0 in q for q in a["allocations"]) for a in arms),
        }
    out["paired_vs_beam"] = {m: compare(rows, m) for m in METHODS[1:]}
    return out


def summarize(rows, matched):
    complete = [r for r in rows if all(r[m]["reached"] for m in METHODS)]
    equal = [r for r in complete if len({r[m]["edges"] for m in METHODS}) == 1]
    result = {}
    for name, subset in [
        ("all", rows),
        ("equal", equal),
        ("matched", matched),
        (
            "matched_complete",
            [r for r in matched if all(r[m]["reached"] for m in METHODS)],
        ),
    ]:
        result[name] = stats(subset)
        for tag in ("all_keys_match", "decisive"):
            result[name + "_" + tag] = stats([r for r in subset if r[tag]])
    return result


def run():
    cache = json.loads((OUT / "cache.json").read_bytes())
    summary = {
        "inference": cache["info"],
        "width": 4,
        "bootstrap": {"seed": 4809, "maps_resamples": 10000},
    }
    start = perf_counter()
    rows = []
    matched = []
    for row, cached in zip(positions(cache), cache["rows"], strict=True):
        if row["id"] != cached["id"]:
            raise ValueError("stale forecast cache")
        original = replay(row, cached["values"], width=summary["width"])
        rows.append(original)
        cap = min(original[m]["edges"] for m in METHODS)
        rerun = replay(row, cached["values"], width=summary["width"], cap=cap)
        if any(rerun[m]["edges"] != cap for m in METHODS):
            raise ValueError("unmatched prefix replay")
        matched.append(rerun)
    summary["elapsed_s"] = perf_counter() - start
    summary["results"] = summarize(rows, matched)
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (OUT / "choices.jsonl").open("w") as log:
        for original, rerun in zip(rows, matched, strict=True):
            log.write(
                json.dumps({"original": original, "matched": rerun}, allow_nan=False)
                + "\n"
            )
    for k, block in summary["results"].items():
        print(
            k,
            block["turns"],
            [
                (
                    m,
                    block[m]["edges"],
                    block[m]["matched_winner"],
                    block[m]["best_engine"],
                )
                for m in METHODS
            ]
            if block["turns"]
            else "",
        )


if __name__ == "__main__":
    run()
