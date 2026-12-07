"""Score historical evidence using complete turns. Only the evaluator reads future recruits."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def rows(directory):
    for ledger in sorted(directory.glob("*.jsonl")):
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            if row["status"] != "complete":
                raise ValueError("incomplete game")
            yield row


def samples(row):
    mine, other = row["matchups"]
    complete = {a[0] for a in mine if a[1] == "EndTurn"}
    enemy_turns = {a[0] for a in other if a[1] == "EndTurn"}
    recruited = defaultdict(list)
    for a in other:
        if len(a) == 8 and a[7] is not None:
            recruited[a[0]].append(a[1])
    peak, cities, last = {}, defaultdict(Counter), {}
    for turn, counts, nearby in row["observations"]:
        if turn not in complete:
            continue
        last[turn] = counts, nearby
        peak[turn] = list(map(max, peak.get(turn, [0]*4), counts))
        cities[turn] |= Counter(nearby)
    if not peak:
        raise ValueError("study needs --forecast")
    for t, (now, local) in last.items():
        if t < 2 or t+1 not in last:
            continue
        start = t + int(row["swap"])
        era = min(t // 8, 3)
        history = [peak[u] for u in range(max(0, t-7), t+1) if u in peak]
        def evidence(i):
            return min(2, sum(c[i] > 0 for c in history))
        for i, name in enumerate(("mobile", "ranged", "infantry", "other")):
            yield "next_" + name, (era, min(now[i], 2)), evidence(i), peak[t+1][i] > 0
        if start in enemy_turns and start+1 in enemy_turns:
            for i, name, group in [(0, "repeat_riders", {"Rider"}),
                                   (1, "repeat_ranged", {"Archer", "Catapult"})]:
                y = all(group.intersection(recruited[u]) for u in (start, start+1))
                yield name, (era, min(now[i], 2)), evidence(i), y
        for city, n in local.items():
            if city in last[t+1][1]:
                h = sum(cities[u][city] > 0 for u in range(max(0, t-3), t+1))
                yield "local_return", (era, min(n, 2)), min(h, 2), cities[t+1][city] > 0
        def dominant(c):
            return max(range(4), key=c.__getitem__) if any(c) else -1
        if dominant(now) >= 0 and dominant(peak[t+1]) >= 0:
            current = dominant(now)
            yield "switch", (era, current), evidence(current), current != dominant(peak[t+1])


def score(train, test):
    coarse, detailed = defaultdict(Counter), defaultdict(Counter)
    training_seeds = set()
    for row in rows(train):
        training_seeds.add(row["seed"])
        for task, context, h, y in samples(row):
            coarse[task, context][int(y)] += 1
            detailed[task, context, h][int(y)] += 1
    results = defaultdict(list)
    for row in rows(test):
        if row["seed"] in training_seeds:
            raise ValueError("seed overlap")
        for task, context, h, y in samples(row):
            a, b = coarse[task, context], detailed[task, context, h]
            p = (a[1] + 1) / (sum(a.values()) + 2)
            q = (b[1] + 24*p) / (sum(b.values()) + 24)
            results[task].append((p, q, int(y)))
    report = {}
    for task, values in results.items():
        metrics = {"n": len(values), "frequency": sum(v[2] for v in values)/len(values)}
        for i, label in enumerate(("current", "memory")):
            bins = Counter()
            for v in values:
                bins[min(9, int(10*v[i]))] += v[i]-v[2]
            metrics[label] = {"brier": sum((v[i]-v[2])**2 for v in values)/len(values),
                              "calibration_error": sum(map(abs, bins.values()))/len(values)}
        report[task] = metrics
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.train, args.test), indent=2))
