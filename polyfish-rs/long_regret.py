"""Audit first actions, committed prefixes and planned lines against observation-only engine replays."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from goal_executor_report import audit, paired, rates, turns
from long_executor import RUN, SPLITS
from long_regret_replay import sha, source

EPS = 1e-5


def better(a, b):
    return a is not None and (b is None or a[0] > b[0] or (a[0] == b[0] and a[1] > b[1] + EPS))


def score(line):
    r = line["real"]
    if r["used"] == len(line["path"]):
        return r["key"], r["value"]
    return None


def group(lines, n):
    # Credit each prefix with its best available, fully replayable continuation.
    result = {}
    for line in lines:
        value = score(line)
        if value is not None:
            prefix = tuple(map(tuple, line["path"][:n]))
            result[prefix] = max(result.get(prefix, value), value)
    return result


def rank(values, chosen):
    value = values.get(chosen)
    if value is None:
        return "unrated", None
    if len(values) < 2:
        return "only", None
    best = max(values.values())
    if not better(best, min(values.values())):
        return "equal", None
    place = 1 + sum(better(v, value) for v in values.values())
    gap = None if value[0] != best[0] else (best[1] - value[1] if place > 1 else 0.0)
    return str(place), gap


def breakdown(row, pick):
    engine, lines = row["engine"], row["lines"]
    chosen = lines[pick]
    value = score(chosen)
    target = engine["key"], engine["score"]
    tier = lines[: row["tie"]]
    if not better(target, value):
        return "matched"
    if not any(not better(target, score(line)) for line in lines):
        return "missing"
    if not any(not better(target, score(line)) for line in tier):
        return "goal_filter"
    if not row["rerank_eligible"]:
        return "no_rerank"
    if not better(target, group(tier, 1).get((tuple(chosen["path"][0]),))):
        return "continuation"
    return "first_action"


class Rankings:
    def __init__(self):
        self.buckets = Counter()
        self.regrets = []
        self.multiple_best = 0

    def add(self, choices, path):
        place, gap = rank(choices, path)
        self.buckets[place] += 1
        if gap is not None:
            self.regrets.append(gap)
        if place == "1":
            best = max(choices.values())
            self.multiple_best += int(sum(not better(best, v) for v in choices.values()) > 1)
        return place

    def report(self):
        counts = self.buckets
        ranks = [counts[str(k)] for k in range(1, 13)]
        n = sum(ranks)
        gaps = np.array(self.regrets)
        misses = gaps[gaps > 0]
        return {
            "all": counts.total(),
            "unrated": counts["unrated"],
            "only": counts["only"],
            "equal": counts["equal"],
            "contested": n,
            "ranks": ranks,
            "top3": sum(ranks[:3]),
            "co_best": self.multiple_best,
            "lost_priority": n - len(gaps),
            "same_key": len(gaps),
            "positive_gaps": len(misses),
            "mean_gap": gaps.mean().item() if gaps.size else None,
            "mean_when_missed": misses.mean().item() if misses.size else None,
            "median_when_missed": np.median(misses).item() if misses.size else None,
            "p90_when_missed": np.quantile(misses, 0.9).item() if misses.size else None,
        }


class Panel:
    def __init__(self):
        self.counts = Counter()
        self.reasons = Counter()
        self.lengths = Counter()
        self.options = Counter()
        self.places = defaultdict(Rankings)
        self.missing = Counter()
        self.divergences = Counter()
        self.lost_after_first = Counter()
        self.by_turn = defaultdict(set)
        self.gaps = Counter()

    def add(self, row, trace):
        lines = row["lines"]
        assert 1 <= row["tie"] <= len(lines) <= 12
        tier = lines[: row["tie"]]
        assert all((line["key"] == lines[0]["key"]) == (i < row["tie"]) for i, line in enumerate(lines))
        pick = next(i for i, line in enumerate(tier) if line["path"] == trace["plan"])
        assert pick == 0 or row["rerank_eligible"]
        path = tuple(map(tuple, trace["plan"]))
        reason = breakdown(row, pick)
        ident = tuple(row["id"][:3])
        self.by_turn[ident].add(reason)
        self.reasons[reason] += 1
        self.lengths[len(row["engine"]["path"])] += 1
        c = self.counts
        c["searches"] += 1
        c["eligible"] += int(row["rerank_eligible"])
        c["incomplete"] += int(score(lines[pick]) is None)
        c["eligible_candidates"] += row["tie"] if row["rerank_eligible"] else 0
        c["raw_multiple_first"] += int(len({tuple(line["path"][0]) for line in tier}) > 1)
        c["changed_first"] += int(lines[pick]["path"][0] != lines[0]["path"][0])
        firsts = group(tier, 1)
        self.options[len(firsts)] += 1
        action_rank = self.places["action"].add(firsts, path[:1])
        if len(firsts) >= 4:
            self.places["action_four_plus"].add(firsts, path[:1])
        if len(firsts) >= 2:
            best = max(firsts.values())
            if sum(not better(best, v) for v in firsts.values()) == 1:
                self.places["action_unique_best"].add(firsts, path[:1])
        committed = path[: trace["used"]]
        prefixes = group(tier, trace["used"])
        plans = group(tier, None)
        self.places["committed"].add(prefixes, committed)
        self.places["plan"].add(plans, path)
        all_firsts = group(lines, 1)
        self.places["all_finalist_actions"].add(all_firsts, path[:1])
        if action_rank == "equal":
            sets = {tuple(sorted(plan)) for plan in plans}
            c["equal_action_multiple_sets"] += int(len(sets) > 1)
        if reason in ("continuation", "no_rerank"):
            ref = row["engine"]
            if not better((ref["key"], ref["score"]), prefixes.get(committed)):
                c["competitive_same_committed_prefix"] += 1
        if reason == "continuation":
            c["continuation_with_incomplete_choice"] += int(score(lines[pick]) is None)
        if reason == "missing":
            engine = row["engine"]
            loss = engine["loss"]
            stage = loss["stage"] if loss else "survived_incomplete"
            self.divergences[stage] += 1
            if loss and loss["depth"] > 1:
                self.lost_after_first[stage] += 1
            if engine["path"][0] == trace["plan"][0]:
                self.missing["same_first"] += 1
            elif any(line["path"][0] == engine["path"][0] for line in lines):
                self.missing["other_first_present"] += 1
            else:
                self.missing["first_absent"] += 1
        if reason != "matched":
            engine = row["engine"]
            best = max(all_firsts.values(), default=None)
            chosen = score(lines[pick])
            if chosen is None:
                self.gaps["incomplete"] += 1
            elif chosen[0] != engine["key"]:
                self.gaps["priority"] += 1
            elif best[0] != chosen[0]:
                self.gaps["different_best_priority"] += 1
            else:
                # Cap at the reference to split the shortfall without crediting overshoot.
                delta = engine["score"] - chosen[1]
                absent = max(0.0, engine["score"] - best[1])
                self.gaps["same_key"] += 1
                self.gaps["total"] += delta
                self.gaps["coverage"] += absent
                self.gaps["selection"] += delta - absent

    def report(self):
        turns_seen = Counter(k for kinds in self.by_turn.values() for k in kinds)
        return {
            "counts": self.counts,
            "reasons": self.reasons,
            "turns": len(self.by_turn),
            "turns_affected": turns_seen,
            "turns_with_miss": sum(s != {"matched"} for s in self.by_turn.values()),
            "lengths": self.lengths,
            "complete_actions_in_tier": self.options,
            "ranks": {name: stats.report() for name, stats in self.places.items()},
            "missing": self.missing,
            "first_divergence": self.divergences,
            "divergence_after_first": self.lost_after_first,
            "score_shortfall": self.gaps,
        }


def trace_index(games):
    roots = {}
    for g in games:
        turn = {grade["turn"]: (grade["orders"], len(moves)) for grade, moves in turns(g)}
        ply = 0
        for trace in g["traces"]:
            t = trace["turn"]
            orders, count = turn[t]
            key = g["seed"], g["seat"], t, ply
            assert key not in roots
            roots[key] = trace, orders
            ply += trace["used"]
            if ply == count:
                ply = 0
        assert not ply
    return roots


def read_split(split, label, panels):
    path, data = source(split, label)
    match = path.with_stem(f"{label}_follow")
    check = json.loads(match.read_bytes())
    assert check["source_sha256"] == sha(path)
    assert check["generator_sha256"] == data["generator_sha256"]
    assert check["performance"]["roots"] == data["performance"]["roots"]
    assert check["config"] == dict(
        data["config"],
        rerank=False,
        overlap=False,
        binary=False,
        follow=str(path),
        panel=str(match.with_suffix(".jsonl")),
    )
    roots = trace_index(data["games"])
    assert len(roots) == data["performance"]["roots"]
    slot = panels[split]
    with match.with_suffix(".jsonl").open() as f:
        for raw in f:
            row = json.loads(raw)
            trace, orders = roots.pop(tuple(row["id"]))
            assert row["orders"] == orders
            for line in row["lines"]:
                if line["path"] == row["engine"]["path"] and score(line) is not None:
                    assert score(line)[0] == row["engine"]["key"]
                    assert abs(score(line)[1] - row["engine"]["score"]) < EPS
            slot.add(row, trace)
            panels["all"].add(row, trace)
            if len(row["engine"]["path"]) >= 7:
                panels["long"].add(row, trace)
            if row["rerank_eligible"]:
                panels["scored"].add(row, trace)
    assert not roots
    for metric, log in [
        ("eligible", "roots"),
        ("eligible_candidates", "candidates"),
        ("changed_first", "first"),
    ]:
        assert slot.counts[metric] == data["usage"][log], (split, metric, slot.counts, data["usage"])
    assert len(slot.by_turn) == sum(g["metrics"]["turns"] for g in data["games"])


def compare_reference(splits, label):
    series = defaultdict(list)
    by_split = {}
    for split in splits:
        path, data = source(split, label)
        other = json.loads(path.with_stem(f"{label}_reference").read_bytes())
        assert other["source_sha256"] == sha(path)
        assert other["generator_sha256"] == data["generator_sha256"]
        assert other["config"] == dict(
            data["config"], reference=True, binary=False, rerank=False, overlap=False
        )
        by_split[split] = {}
        for k, run in [("full", data), ("reference", other)]:
            run["stats"] = {
                j: np.sum([game["metrics"][j] for game in run["games"]], axis=0).tolist()
                for j in ("met", "orders")
            }
            batch, summary = audit(run, split)
            series[k].append(batch)
            by_split[split][k] = {field: summary[field] for field in ("counts", "rates", "wdl", "held_lost")}
    result = {"splits": by_split}
    arrays = {name: np.concatenate(rows) for name, rows in series.items()}
    for name, rows in arrays.items():
        result[name] = {"counts": rows.sum(0).tolist(), "rates": rates(rows.sum(0)).tolist()}
    result["reference_minus_full"] = paired(arrays["reference"], arrays["full"])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=list(SPLITS))
    p.add_argument("--label", default="bmguard")
    p.add_argument("--reference", action="store_true", help="compare results from the engine tie-break games")
    args = p.parse_args()
    if len(set(args.splits)) != len(args.splits):
        p.error("duplicate split")
    panels = defaultdict(Panel)
    for split in args.splits:
        read_split(split, args.label, panels)
        print(split, panels[split].reasons, flush=True)
    output = {key: panel.report() for key, panel in panels.items()}
    if args.reference:
        output["gameplay"] = compare_reference(args.splits, args.label)
    target = RUN / ("_".join((args.label, "regret", *args.splits)) + ".json")
    target.write_text(json.dumps(output, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
