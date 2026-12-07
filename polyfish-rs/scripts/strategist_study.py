"""Run deterministic paired comparisons and summarize independent map-seed groups."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
from pathlib import Path
import random
import statistics
import subprocess

PAIRS = [
    ("imperius", "bardur"), ("oumaji", "xinxi"), ("imperius", "imperius"),
    ("kickoo", "zebasi"), ("aimo", "vengir"), ("luxidoor", "quetzali"),
    ("hoodrick", "yadakk"), ("bardur", "oumaji"),
]
POLICIES = ("strategist", "greedy")
DEFAULT_BINARY = Path(__file__).resolve().parents[1] / "target/release/examples/strategist_study"


def development(rows):
    purchases, giants = [], []
    for i in range(2):
        counts = Counter(tech for r in rows for tech in r["tech_turns"][i])
        purchases.append({
            "by_tech": dict(sorted(counts.items())),
            "total": sum(counts.values()),
            "other_than_riding": sum(counts.values()) - counts["Riding"],
            "games_beyond_riding": sum(any(t != "Riding" for t in r["tech_turns"][i]) for r in rows),
            "other_than_riding_by_ten": sum(
                t != "Riding" and turn < 10 for r in rows for t, turn in r["tech_turns"][i].items()
            ),
        })
        first = [r["giant_turns"][i][0] for r in rows if r["giant_turns"][i]]
        giants.append({
            "total": sum(len(r["giant_turns"][i]) for r in rows),
            "games": len(first),
            "games_by_ten": sum(turn < 10 for turn in first),
            "super_unit_choices": sum(r["super_rewards"][i] for r in rows),
            "first_turn_if_made": statistics.median(first) if first else None,
        })
    return {"technology_purchases": purchases, "giants": giants}


def matchup_report(rows, seat):
    benefits = {"Forestry": "LumberHut", "Mathematics": "Sawmill",
                "Mining": "Mine", "Farming": "Farm", "Construction": "Windmill",
                "Smithery": "Forge", "Archery": "Archer", "Strategy": "Defender"}
    benefits.update(Chivalry="Knight", Riding="Rider")
    extra = {"Smithery": "Swordsman", "Mathematics": "Catapult"}
    delays = defaultdict(list)
    first_use = Counter()
    purchases, used, used_next, under_pressure = Counter(), Counter(), Counter(), Counter()
    for row in rows:
        records = row["matchups"][seat]
        completed = {turn for turn, name, *_ in records if name == "EndTurn"}
        pending = {}
        for turn, name, *context in records:
            if turn not in completed:
                continue
            if name in pending:
                tech, bought = pending.pop(name)
                pending.pop(benefits[tech], None)
                pending.pop(extra.get(tech), None)
                delays[tech].append(turn - bought)
                first_use[name] += 1
                used[tech] += 1
                if turn <= bought + 1:
                    used_next[tech] += 1
            if not context:
                continue
            _, _, nearby, riders, _, city = context
            if city is None:
                if name in benefits:
                    purchases[name] += 1
                    pending[benefits[name]] = (name, turn)
                    if name in extra:
                        pending[extra[name]] = (name, turn)
            elif riders >= 2 and riders * 2 >= nearby:
                under_pressure[name] += 1
    return {
        "first_use": dict(first_use),
        "recruits_near_rider_groups": dict(under_pressure),
        "follow_through": {tech: {"purchases": purchases[tech], "action": action, "alternate": extra.get(tech),
                                  "mean_delay": statistics.mean(delays[tech]) if delays[tech] else None,
                                  "used": used[tech], "by_next_turn": used_next[tech]}
                           for tech, action in benefits.items()},
    }


def knight_report(rows, config):
    totals, chains, estimates = Counter(), Counter(), Counter()
    purchased = Counter()
    for row in rows:
        seat = 1 + (config ^ int(row["swap"]))
        report = row["knights"]
        summary = report["seats"][seat - 1]
        if summary["recruited"] != row["recruit_mix"][config].get("Knight", 0):
            raise ValueError("Knight tracking disagrees with committed summons")
        totals.update({k: v for k, v in summary.items() if k not in {"seat", "max_chain"}})
        bought_ids = set()
        for life in report["lifetimes"]:
            if life["seat"] != seat or not life["recruited"]:
                continue
            bought_ids.add(life["id"])
            purchased["count"] += 1
            purchased["used"] += int(life["first_useful_turn"] is not None)
            purchased["lost_before_use"] += int(life["first_useful_turn"] is None
                                                and life["lost_turn"] is not None
                                                and life["loss_reason"] != "disband")
            purchased["kills"] += life["kills"]
            purchased["eliminated_stars"] += life["enemy_value_killed"]
        for chain in report["chains"]:
            if chain["seat"] == seat and chain["complete_turn"] and chain["kills"] >= 2:
                length = "two" if chain["kills"] == 2 else "three_or_more"
                chains[length] += 1
                if chain["knight_id"] in bought_ids:
                    purchased[length] += 1
        for f in report["forecasts"]:
            if f["seat"] == seat and f["complete_turn"] and f["predicted"] >= 2:
                estimates[f'{f["predicted"]}->{f["realized_remaining"]}'] += 1
    return {**totals, "complete_chains": dict(chains), "multi_kill_forecasts": dict(estimates),
            "recruited_only": dict(purchased)}


def summarize(rows):
    if not rows or any(r["status"] != "complete" for r in rows):
        raise ValueError("no results or incomplete games")
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[tuple(r["tribe_seats"])][r["seed"]].append(r)

    strata = []
    for pairs in groups.values():
        scores = []
        for games in pairs.values():
            if sorted(g["swap"] for g in games) != [False, True]:
                raise ValueError("each seed requires both seats exactly once")
            scores.append(sum(0.5 if g["draw"] else int(g["winner_config"] == 1)
                              for g in games) / 2)
        strata.append(scores)
    rng = random.Random(708)
    draws = sorted(sum(sum(rng.choices(s, k=len(s))) for s in strata) * 2 / len(rows)
                   for _ in range(10000))
    snapshot = [r["snapshot_turn_10"]["players"] for r in rows if not r["snapshot_censored"]]
    return {
        **({"knights": [knight_report(rows, i) for i in range(2)]} if "knights" in rows[0] else {}),
        **(development(rows) if "tech_turns" in rows[0] else {}),
        **({"matchups": [matchup_report(rows, i) for i in range(2)]}
           if "matchups" in rows[0] else {}),
        "games": len(rows),
        "mean_turns": statistics.mean(r["turn"] for r in rows) if "turn" in rows[0] else None,
        "score_wins": [sum(not r["decisive"] and r["winner_config"] == v for r in rows) for v in [1, 2]],
        "wins": sum(r["winner_config"] == 1 for r in rows),
        "draws": sum(r["draw"] for r in rows),
        "eliminations": [sum(r["decisive"] and r["winner_config"] == v for r in rows)
                         for v in [1, 2]],
        "points": sum(map(sum, strata)) * 2 / len(rows),
        "ci95": [draws[250], draws[9749]],
        "ci97_5": [draws[125], draws[9874]],
        "points_by_pair": {"/".join(k): statistics.mean(s) for k, s in zip(groups, strata)},
        "seat_wins": [sum(r["winner_config"] == 1 and r["swap"] == swap for r in rows)
                       for swap in (False, True)],
        "snapshots": len(snapshot),
        "after_ten_turns": {
            k: [round(statistics.mean(s[i][k] for s in snapshot), 3) for i in (0, 1)]
            for k in ("cities", "units", "spt", "upgrades_held") if snapshot
        },
        "at_least_three_cities": [sum(s[i]["cities"] >= 3 for s in snapshot) for i in (0, 1)],
        "milestones": {
            k: [{
                "reached": sum(r[k][i] is not None for r in rows),
                "mean_turn_capped": round(statistics.mean(
                    r[k][i] if r[k][i] is not None else r["max_turns"] + 1 for r in rows), 3),
            } for i in (0, 1)] for k in ("first_village", "first_reward")
        },
        "recruit_mix": [dict(sum((Counter(r["recruit_mix"][i]) for r in rows), Counter()))
                        for i in (0, 1)],
        "city_rewards": [sum(r["city_rewards"][i] for r in rows) for i in (0, 1)],
        "actions_per_game": round(statistics.mean(r["actions"] for r in rows), 2),
        "over_500_actions": sum(r["actions"] > 500 for r in rows),
    }


def read_games(path, policies, tribes, seed_start, seeds):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    expected = {(seed, swap) for seed in range(seed_start, seed_start + seeds) for swap in (False, True)}
    observed = {(row["seed"], row["swap"]) for row in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError(f"{path}: missing, duplicate, or unexpected seed/seat games")
    policies, tribes = list(policies), list(tribes)
    if any(row["policies"] != policies or row["tribe_seats"] != tribes for row in rows):
        raise ValueError(f"{path}: policies or tribes disagree with the requested matchup")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=POLICIES)
    p.add_argument("opponent", choices=POLICIES)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, default=32, help="seeds per tribe pair")
    p.add_argument("--seed-start", type=int, default=710001)
    p.add_argument("--turns", type=int, default=45)
    p.add_argument("--forecast", action="store_true")
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    flags = [f"--{key}" for key in ("forecast", "trace") if getattr(args, key)]
    if not 1 <= args.seeds <= 1000:
        p.error("expected 1 to 1000 seeds per pair")
    if args.workers < 1 or args.turns < 1:
        p.error("expected positive worker and turn counts")
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    policies = (args.policy, args.opponent)

    def run(i):
        a, b = PAIRS[i]
        path = output / f"{a}-{b}.jsonl"
        seed = args.seed_start + i * 1000
        subprocess.run([binary, "--policy1", args.policy, "--policy2", args.opponent,
                        "--tribe1", a, "--tribe2", b, "--seed-start", str(seed),
                        "--seeds", str(args.seeds), "--max-turns", str(args.turns),
                        "--output", path, *flags], check=True)
        return read_games(path, policies, (a, b), seed, args.seeds)

    with ThreadPoolExecutor(args.workers) as pool:
        result = summarize([row for batch in pool.map(run, range(len(PAIRS))) for row in batch])
    result.update(policy=args.policy, opponent=args.opponent,
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  seed_start=args.seed_start, seeds_per_pair=args.seeds, turns=args.turns)
    summary = json.dumps(result, indent=2)
    (output / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
