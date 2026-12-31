"""Compare matched own-turn and one-reply labels on archived Full Strategist forks."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

EPS = 1e-5
END = 10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matched(row, counts):
    lines = row["lines"][: row["tie"]]
    branches = row["downstream"]["branches"]
    if not branches:
        return []
    require(len({b["line"] for b in branches}) == len(branches), "duplicate line")
    require(row["downstream"]["before"] == row["training"]["state"], "bad root")
    eligible = []
    for b in branches:
        counts["recorded"] += 1
        if not b["legal"] or b["terminal"] or b["fallback"]:
            reason = "illegal" if not b["legal"] else "terminal" if b["terminal"] else "fallback"
            counts[reason] += 1
            continue
        line = lines[b["line"]]
        own, reply = b["own"], b["reply"]
        require(
            not b["prefix"]
            and own == line["path"]
            and own[-1][0] == reply[-1][0] == END
            and all(a[0] != END for a in own[:-1] + reply[:-1]),
            "expected one complete exchange",
        )
        real = line["real"]
        require(
            b["used"] == real["used"] == len(own)
            and line["n"] == len(own) - 1
            and real["key"] == line["key"] == lines[0]["key"]
            and math.isfinite(real["prefix"])
            and abs(real["prefix"] - real["value"]) <= EPS
            and math.isfinite(b["value"]),
            "unsupported or mismatched immediate label",
        )
        eligible.append(b)
    if not eligible:
        return []
    best = max(b["key"] for b in eligible)
    same = [b for b in eligible if b["key"] == best]
    counts["lower_realized_goal"] += len(eligible) - len(same)
    require(len({tuple(b["own"][0]) for b in same}) == len(same), "duplicate opening")
    return same


def winners(values):
    top = max(values)
    return {i for i, x in enumerate(values) if top - x <= EPS}


def regret(values, choices):
    top = max(values)
    return fmean(top - values[i] if top - values[i] > EPS else 0 for i in choices)


def compare(row, branches, pairs):
    ids = [b["line"] for b in branches]
    immediate = [row["lines"][i]["real"]["prefix"] for i in ids]
    reply = [b["value"] for b in branches]
    own_best, reply_best = winners(immediate), winners(reply)
    own, after = len(own_best) < len(ids), len(reply_best) < len(ids)
    for i, j in combinations(range(len(ids)), 2):
        x, y = immediate[i] - immediate[j], reply[i] - reply[j]
        if abs(x) <= EPS:
            outcome = "newly_decisive" if abs(y) > EPS else "both_tied"
        elif abs(y) <= EPS:
            outcome = "became_tied"
        else:
            outcome = "reversed" if x * y < 0 else "agreed"
        pairs[outcome] += 1
    result = {
        "comparable": 1,
        "immediate_decisive": int(own),
        "reply_decisive": int(after),
        "formerly_tied": int(not own),
        "tied_to_decisive": int(not own and after),
        "decisive_to_tied": int(own and not after),
        "both_decisive": int(own and after),
        "winner_set_changed": int(own and after and own_best != reply_best),
        "disjoint_winners": int(own_best.isdisjoint(reply_best)),
        "reply_regret_of_immediate_winners": regret(reply, own_best),
    }
    scores = row["long_scores"]
    played = scores.index(max(scores)) if scores else 0
    if played in ids:
        i = ids.index(played)
        result["teacher_immediate_regret"] = regret(immediate, [i])
        result["teacher_reply_regret"] = regret(reply, [i])
    return result


def audit(shard):
    turns = defaultdict(dict)
    branches, pairs = Counter(), Counter()
    digest = hashlib.sha256()
    with (shard / "follow.jsonl").open("rb") as f:
        for raw in f:
            digest.update(raw)
            row = json.loads(raw)
            seed, seat, turn, ply = row["id"]
            group = turns[seed, seat, turn]
            require(ply not in group, "duplicate decision")
            options = matched(row, branches)
            group[ply] = compare(row, options, pairs) if len(options) >= 2 else {}
    games = set()
    roots, represented, gaps = Counter(), Counter(), defaultdict(list)
    for uid, group in turns.items():
        require(sorted(group) == list(range(len(group))), f"incomplete turn {uid}")
        games.add(uid[:2])
        roots["all"] += len(group)
        by_turn = defaultdict(list)
        for decision in group.values():
            for name, value in decision.items():
                by_turn[name].append(value)
        for name, values in by_turn.items():
            if "regret" in name:
                gaps[name].append(values)
            else:
                roots[name] += sum(values)
                represented[name] += int(any(values))
    require(turns and roots["comparable"] > 0, "no comparable turns")
    means = {}
    for name, groups in gaps.items():
        values = [v for group in groups for v in group]
        means[name] = {
            "roots": len(values),
            "positive_roots": sum(v > 0 for v in values),
            "turns": len(groups),
            "positive_turns": sum(any(group) for group in groups),
            "mean": fmean(values),
            "turn_mean": fmean(map(fmean, groups)),
        }
    return {
        "source_sha256": digest.hexdigest(),
        "tolerance": EPS,
        "maps": len({seed for seed, _ in games}),
        "games": len(games),
        "roots": roots,
        "turns_with_any": {"all": len(turns), **represented},
        "branches": branches,
        "pairs": pairs,
        "regret": means,
        "notes": [
            "Within each root, compare only explicit complete plans at the best shared realized goal key.",
            "Immediate strength is the supported own prefix. Reply strength follows one Full Strategist turn.",
            "Winner changes require both horizons decisive. Disjoint winners share no co-best opening.",
            "Regret is the matched best minus chosen strength, zero within tolerance. Immediate ties split uniformly.",
            "Teacher uses the live first maximum over all eligible lines and must itself be in the matched set.",
            "Turn counts mark any qualifying root. Turn means weight each represented seed, seat, turn equally.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = audit(args.shard)
    with args.output.open("x") as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)
