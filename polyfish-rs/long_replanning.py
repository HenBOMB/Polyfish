"""Audit archived burst-one and burst-three play using only Python's standard library."""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARENA = ROOT / "diagnostics/recursive_physics/executor/long/fixed_seeds"
FOLDER = ARENA / "branches"
END = 10


def game_turns(g):
    groups = groupby(g["traces"], lambda t: t["turn"])
    total = 0
    for i, ((turn, traces), grade) in enumerate(
        zip(groups, g["turn_details"], strict=True)
    ):
        assert (turn, g["seat"]) == (grade["turn"], grade["seat"])
        plans, actual = [], []
        for t in traces:
            path = t["plan"]
            assert 0 < t["used"] <= len(path) <= 10
            assert all(m[0] != END for m in path[:-1])
            plans.append((len(actual), path, t["used"]))
            actual.extend(path[: t["used"]])
        assert all(m[0] != END for m in actual[:-1])
        assert actual[-1][0] == END or i + 1 == len(g["turn_details"])
        total += len(actual)
        yield (g["seed"], g["seat"], turn), grade, actual, plans
    assert total == g["metrics"]["actions"]


def cost(data):
    p, u, t = data["performance"], data["usage"], data["elapsed"]
    n = len(data["games"])
    assert u["source"] == "long1" and u["device"] == "mps"
    actions = sum(p["actions"])
    assert actions == sum(g["metrics"]["actions"] for g in data["games"])
    assert p["roots"] == sum(len(g["traces"]) for g in data["games"])
    return {
        "games": n,
        "seconds": t,
        "games_s": n / t,
        "actions_s": actions / t,
        "actions": actions,
        "roots": p["roots"],
        "roots_per_action": p["roots"] / actions,
        "turns": sum(len(g["turn_details"]) for g in data["games"]),
        "scorer_s": u["seconds"],
        "scorer_batches": u["calls"],
        "scored_roots": u["roots"],
        "finalists": u["candidates"],
        "forecast_steps": sum(u["steps"].values()),
        "reveals": p["revealed"],
    }


def common(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def cheapest_cover(matches, cap):
    # Perfect hindsight. No fog-reveal flags are available per ply in these logs.
    dp = [0] * (len(matches) + 1)
    for i in reversed(range(len(matches))):
        assert matches[i] >= 1
        dp[i] = 1 + min(dp[i + 1 : i + 1 + min(cap, matches[i])])
    return dp[0]


def stability(games):
    totals, next_kind, covers = Counter(), defaultdict(Counter), Counter()
    for g in games:
        for _, _, actual, plans in game_turns(g):
            matches = []
            for i, plan, used in plans:
                assert used == 1
                played = actual[i : i + len(plan)]
                k = common(plan, played)
                assert k >= 1
                matches.append(k)
                if len(plan) < 2 or len(played) < 2:
                    continue
                totals["proposed_next"] += 1
                totals["same_next"] += int(k >= 2)
                if plan[1][0] != END:
                    totals["proposed_non_end"] += 1
                    totals["same_non_end"] += int(k >= 2)
                if k < 2:
                    totals["old_next_later_in_turn"] += int(plan[1] in actual[i + 2 :])
                    totals["new_next_later_in_plan"] += int(played[1] in plan[2:])
                nxt = next_kind[plan[1][0]]
                nxt["n"] += 1
                nxt["same"] += int(k >= 2)
                for length in (3, 5):
                    if len(plan) >= length:
                        totals[f"planned_{length}"] += 1
                        totals[f"kept_{length}"] += int(k >= length)
                        if plan[length - 1][0] != END:
                            totals[f"non_end_{length}"] += 1
                            totals[f"kept_non_end_{length}"] += int(k >= length)
                if len(plan) >= 5 and plan[4][0] != END:
                    totals[f"five_matching_{min(k, 5)}"] += 1
            for cap in (1, 2, 3, 5, 10):
                covers[cap] += cheapest_cover(matches, cap)
    return {
        "agreement": totals,
        "by_proposed_next_kind": next_kind,
        "hindsight_min_searches": covers,
    }


def shared_prefix(original, single):
    slots, stats = {}, Counter()
    for a, b in zip(original, single, strict=True):
        assert (a["seed"], a["seat"]) == (b["seed"], b["seat"])
        left, right = list(game_turns(a)), list(game_turns(b))
        diverged = False
        for (uid, g, x, plans), (other, h, y, _) in zip(left, right):
            assert (
                uid == other
                and g["orders"] == h["orders"]
                and g["initially_met"] == h["initially_met"]
            )
            first = common(x, y)
            stats["shared_turn_starts"] += 1
            for i, path, used in plans:
                if i > first:
                    break
                if i == first and x != y:
                    stats["diverge_on_search"] += 1
                    break
                for j in range(1, used):
                    if i + j > first:
                        break
                    slots.setdefault(uid + (i,), []).append(
                        (j, path, y[i + j] == path[j])
                    )
                    stats["attempted"] += 1
                    if y[i + j] == path[j]:
                        stats["same"] += 1
                    else:
                        stats[f"diverge_action_{j + 1}"] += 1
            if x != y:
                diverged = True
                break
        if not diverged:
            assert len(left) == len(right) and a["outcome"] == b["outcome"]
            stats["identical_games"] += 1
    return slots, stats


def continuation(tier, plan, index):
    # Group competing next actions after exactly the same committed prefix.
    peers = [
        line
        for line in tier
        if len(line["path"]) > index and line["path"][:index] == plan[:index]
    ]
    choices = defaultdict(list)
    for line in peers:
        choices[tuple(line["path"][index])].append(line["score"])
    pick = tuple(plan[index])
    assert pick in choices
    if len(choices) == 1:
        return ("only_one" if len(peers) == 1 else "consensus"), None
    gap = max(choices[pick]) - max(max(v) for a, v in choices.items() if a != pick)
    return "split", gap


def inspect_panel(panel_path, slots, games, paired):
    counts, alias = defaultdict(Counter), Counter()
    gaps, all_actions, cuts = defaultdict(Counter), Counter(), Counter()
    roots = {
        uid + (i,): (path, used)
        for g in games
        for uid, _, _, plans in game_turns(g)
        for i, path, used in plans
    }
    with panel_path.open() as panel:
        for raw in panel:
            row = json.loads(raw)
            tier = row["lines"][: row["tie"]]
            uid = tuple(row["id"])
            plan, used = roots.pop(uid)
            assert any(line["path"] == plan for line in tier)
            first = None
            for j in range(1, used):
                group, _ = continuation(tier, plan, j)
                all_actions[group] += 1
                if group == "split" and first is None:
                    first = j
            if first is not None:
                cuts[first] += 1
            for j, path, same in slots.pop(uid, []):
                assert path == plan and j < used
                group, gap = continuation(tier, path, j)
                counts[group]["n"] += 1
                counts[group]["same"] += int(same)
                counts[group]["action_" + str(j + 1)] += 1
                counts[group]["changed_" + str(j + 1)] += int(not same)
                counts[group]["non_end"] += int(path[j][0] != END)
                counts[group]["same_non_end"] += int(same and path[j][0] != END)
                if gap is not None:
                    key = (
                        "compact_prefers_other"
                        if gap < -1e-5
                        else "tie"
                        if gap <= 1e-5
                        else "compact_prefers_plan"
                    )
                    gaps[key]["n"] += 1
                    gaps[key]["same"] += int(same)
            if not row["rerank_eligible"]:
                continue
            # Same verified goal priority and a fully supported plan, ignoring EndTurn.
            options = {}
            for line in tier:
                r = line["real"]
                p = line["path"]
                if (
                    r["used"] != len(p)
                    or r["key"] != line["key"]
                    or r["prefix"] is None
                ):
                    continue
                seq = tuple(tuple(a) for a in p if a[0] != END)
                if line["n"] == len(seq) and seq:
                    options[seq] = r["prefix"]
            if len(options) < 2:
                continue
            if uid[-1] == 0:
                turn = paired[uid[:-1]]
                left, right = (
                    tuple(tuple(a) for a in turn[k] if a[0] != END)
                    for k in ("gpu", "mcts")
                )
                if left != right and left in options and right in options:
                    alias["paired_turns"] += 1
                    if abs(options[left] - options[right]) <= 1e-5:
                        alias["paired_flat"] += 1
                        dx = turn["delta"]
                        if dx["latent"]["trade"] != dx["mcts"]["trade"]:
                            alias["paired_flat_trade_diff"] += 1
                            if "example" not in alias:
                                alias["example"] = {
                                    "id": uid[:3],
                                    "label": options[left],
                                    "other_label": options[right],
                                    "gpu": left,
                                    "mcts": right,
                                    "trade": [
                                        dx[k]["trade"] for k in ("latent", "mcts")
                                    ],
                                }
            # One extra movement, same remaining actions and verified goal tier.
            compared = []
            for seq, value in options.items():
                for j, a in enumerate(seq):
                    short = seq[:j] + seq[j + 1 :]
                    if a[0] == 2 and short in options:
                        compared.append(abs(value - options[short]))
            if compared:
                alias["extra_step"] += 1
                alias["extra_step_all_flat"] += int(max(compared) <= 1e-5)
            targets = list(options.values())
            alias["multiple"] += 1
            alias["flat"] += int(max(targets) - min(targets) <= 1e-5)
            if len({s[0] for s in options}) > 1:
                alias["distinct_first"] += 1
                alias["distinct_first_flat"] += int(max(targets) - min(targets) <= 1e-5)
            # Same actions in the same order except one unit steps to another tile.
            groups = defaultdict(list)
            for seq, value in options.items():
                for j, a in enumerate(seq):
                    if a[0] == 2:
                        groups[seq[:j], a[1], seq[j + 1 :]].append(value)
            sets = [values for values in groups.values() if len(values) > 1]
            if sets:
                alias["alternate_destinations"] += 1
                alias["alternate_destinations_all_flat"] += int(
                    all(max(g) - min(g) <= 1e-5 for g in sets)
                )
    assert not slots and not roots
    return {
        "shared_continuations": dict(counts),
        "compact_score": dict(gaps),
        "teacher": alias,
        "original_continuations": all_actions,
        "first_split_after": cuts,
    }


def audit():
    path = ARENA / "might/latent.json"
    old = path.read_bytes()
    source = hashlib.sha256(old).hexdigest()
    a = json.loads(old)
    b = json.loads((FOLDER / "single.json").read_bytes())
    follow = json.loads((FOLDER / "follow.json").read_bytes())
    assert b["source_sha256"] == source == follow["source_sha256"]
    assert a["config"]["burst"] == 3 and dict(a["config"], burst=1) == b["config"]
    assert a["workers"] == b["workers"] and a["rank"] == b["rank"] == "full"
    assert a["usage"]["epoch"] == b["usage"]["epoch"]
    assert a["performance"]["device"] == b["performance"]["device"]
    slots, shared = shared_prefix(a["games"], b["games"])
    with (FOLDER / "exchanges.jsonl").open() as f:
        paired = {tuple(row["id"]): row for row in map(json.loads, f)}
    assert len(paired) == sum(len(g["turn_details"]) for g in a["games"])
    result = {
        "source_sha256": source,
        "burst3": cost(a),
        "burst1": cost(b),
        "shared": shared,
        **stability(b["games"]),
        **inspect_panel(FOLDER / "follow.jsonl", slots, a["games"], paired),
    }
    assert (
        sum(group["n"] for group in result["shared_continuations"].values())
        == shared["attempted"]
    )
    assert (
        sum(result["original_continuations"].values())
        == result["burst3"]["actions"] - result["burst3"]["roots"]
    )
    assert result["hindsight_min_searches"][1] == result["burst1"]["roots"]
    return result


if __name__ == "__main__":
    report = json.dumps(audit(), indent=2, allow_nan=False)
    (FOLDER / "replanning.json").write_text(report + "\n")
    print(report)
