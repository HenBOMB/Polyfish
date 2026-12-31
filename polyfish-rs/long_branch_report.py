"""Audit the fixed Might games and alternatives paired on the latent executor's turn starts."""

import json
from collections import Counter, defaultdict

import numpy as np

from goal_executor_report import grade_row, turns
from long_branch_probe import OUTDIR, SOURCE
from long_regret import trace_index
from long_seed_arena import digest, manifest
from long_seed_report import details

ACTIONS = (
    "none",
    "attack",
    "move",
    "capture",
    "ability",
    "recruit",
    "harvest",
    "build",
    "research",
    "reward",
    "end",
)
ARM = ("latent", "mcts", "beam")
MAPS = [e["seed"] for e in manifest()]
N = len(MAPS)
WEIGHTS = (
    np.random.default_rng(832).multinomial(N, np.ones(N) / N, size=10000).astype(float)
)


def compare(records, pairs):
    """Resample maps with both seats, including every turn from a sampled game."""
    keys = list(records[0][2])
    by_map = defaultdict(lambda: np.zeros((N, len(keys), 2)))
    for seed, arm, values in records:
        by_map[arm][MAPS.index(seed)] += [
            values[k] if isinstance(values[k], tuple) else (values[k], 1) for k in keys
        ]

    def rates(x):
        return x[..., 0] / np.maximum(x[..., 1], 1)

    rates_by_arm = {a: rates(x.sum(0)) for a, x in by_map.items()}
    draws = {
        a: rates((WEIGHTS @ x.reshape(N, -1)).reshape(-1, len(keys), 2))
        for a, x in by_map.items()
    }
    result = {"mean": {a: dict(zip(keys, v.tolist())) for a, v in rates_by_arm.items()}}
    for a, b in pairs:
        intervals = np.quantile(draws[a] - draws[b], [0.025, 0.975], axis=0).T
        result[a + "-" + b] = {
            k: [v, *ci]
            for k, v, ci in zip(keys, rates_by_arm[a] - rates_by_arm[b], intervals)
        }
    return result


def exchange(outcome, seat):
    me, them = [outcome["sides"][i] for i in (seat - 1, 2 - seat)]
    assert me["player"] == seat
    lost = me["events"]["army_stars_lost"]
    destroyed = them["events"]["army_stars_lost"]
    e = me["events"]
    return {
        "kills": me["kills"],
        "deaths": me["casualties"],
        "net": me["kills"] - me["casualties"],
        "lost": lost,
        "destroyed": destroyed,
        "trade": destroyed - lost,
        "cities": e["enemy_cities_captured"],
        "ceded": e["cities_lost"],
        "villages": e["villages_captured"],
        "giants": e["play_style"]["giants_produced"],
        "production": e["play_style"]["army_stars_produced"],
        "income": me["stars_per_turn"],
        "living": me["army_stars"] - them["army_stars"],
    }


def games_summary(games):
    rows = []
    for arm, matches in games.items():
        for g in matches:
            d = details(g)
            k = exchange(g["outcome"], g["seat"])
            rows.append(
                (
                    g["seed"],
                    arm,
                    dict(
                        win=int(d["result"] == "W"),
                        points=d["points"],
                        ratio=(k["kills"], k["deaths"]),
                        goal=(d["orders_met"], d["turns_with_orders"]),
                        **k,
                    ),
                )
            )
    return compare(
        rows,
        [
            ("mcts", "latent"),
            ("beam", "latent"),
            ("mcts", "beam"),
            ("single", "latent"),
            ("beam", "single"),
        ],
    )


def root(row, trace):
    q = row["probe"]
    path = q["path"]
    pick = path[0]
    played = trace["plan"][0]
    assert pick == q["options"][q["index"]]["action"]
    lines = [line["path"] for line in row["lines"]]
    tier = lines[: row["tie"]]
    assert trace["plan"] in tier
    eligible = tier if row["rerank_eligible"] else tier[:1]
    assert trace["plan"] in eligible
    support = q["support"]
    assert bool(support[-1]) == any(line[0] == pick for line in lines)
    fail = q["loss"]
    if fail:
        n = fail["depth"]
        assert all(line[:n] != path[:n] for line in lines)
    stage = "same"
    if pick != played:
        if not support[0]:
            stage = "root"
        elif not support[-1]:
            stage = "pruned"
        elif not any(line[0] == pick for line in tier):
            stage = "goal"
        elif not any(line[0] == pick for line in eligible):
            stage = "bypassed"
        else:
            stage = "selection"
    peer = next((a for a in q["options"] if a["action"] == played), None)
    chosen = q["options"][q["index"]]
    reason = "outside"
    if peer:
        if chosen["goal"] != peer["goal"]:
            reason = "goal"
        elif chosen["visits"] != peer["visits"]:
            reason = "visits"
        elif chosen["mean"] != peer["mean"]:
            reason = "mean"
        else:
            reason = "tie"
    return {
        "stage": stage,
        "teacher": reason,
        "visits": [chosen["visits"], peer["visits"] if peer else None],
        "once": peer is not None and peer["visits"] == 1,
        "eligible": eligible,
        "path": path,
        "visited": len(q["options"]) > 1,
        "played": played,
        "pick": pick,
        "exact": row["engine"]["path"][0],
        "loss": fail,
        "start": row["id"][-1] == 0,
        "rank": q["index"] + 1,
        "in_mcts": any(a["action"] == played for a in q["options"]),
        "n": len(path),
        "lines": lines,
        "support": support,
        "plan": trace["plan"],
        "used": trace["used"],
    }


def root_summary(roots):
    rows = [r for r in roots if r["stage"] != "same"]
    stats = {
        "n": len(roots),
        "searched": sum(r["visited"] for r in roots),
        "different": len(rows),
        "disagreements": Counter(r["stage"] for r in rows),
        "searched_disagreements": Counter(r["stage"] for r in rows if r["visited"]),
        "first_rank": Counter(r["rank"] for r in rows),
        "played_in_tree": sum(r["in_mcts"] for r in rows),
        "deciding_metric": Counter(r["teacher"] for r in rows),
        "played_visited_once": sum(r["once"] for r in rows),
        "deciding_metric_once": Counter(r["teacher"] for r in rows if r["once"]),
        "visited_line_in_finalists": sum(
            any(line[: r["n"]] == r["path"] for line in r["lines"]) for r in rows
        ),
        "visited_line_in_tier": sum(
            any(line[: r["n"]] == r["path"] for line in r["eligible"]) for r in rows
        ),
        "engine_agrees": Counter(
            "mcts"
            if r["exact"] == r["pick"]
            else "gpu"
            if r["exact"] == r["played"]
            else "neither"
            for r in rows
        ),
        "opening_types": Counter(
            ACTIONS[r["pick"][0]] + "-" + ACTIONS[r["played"][0]] for r in rows
        ),
    }
    for min_len in (2, 3, 4):
        subset = [r for r in rows if r["n"] >= min_len]
        stats["pv" + str(min_len)] = {
            "n": len(subset),
            "first_loss": Counter(
                r["loss"]["stage"] if r["loss"] else "survives" for r in subset
            ),
            "lost_by": Counter(r["loss"]["depth"] if r["loss"] else 0 for r in subset),
            "lost_pair": Counter(
                ACTIONS[r["path"][r["loss"]["depth"] - 2][0]]
                + "-"
                + ACTIONS[r["path"][r["loss"]["depth"] - 1][0]]
                for r in subset
                if r["loss"] and r["loss"]["depth"] >= 2
            ),
            "survives_at_depth": sum(
                not r["loss"] or r["loss"]["depth"] > min_len for r in subset
            ),
            "finalist_prefix": sum(
                any(line[:min_len] == r["path"][:min_len] for line in r["lines"])
                for r in subset
            ),
            "set_prefix": sum(
                any(
                    sorted(line[:min_len]) == sorted(r["path"][:min_len])
                    for line in r["lines"]
                )
                for r in subset
            ),
        }
    return stats


def changes(before, after, seat, grade, moves, result):
    x, y = exchange(before, seat), exchange(after, seat)
    delta = {k: y[k] - x[k] for k in x}
    assert delta["kills"] >= 0 and delta["deaths"] >= 0
    met, todo = grade_row(grade)[:2].tolist()
    counts = Counter(ACTIONS[m[0]] for m in moves)
    return dict(
        **delta,
        ratio=(delta["kills"], delta["deaths"]),
        goal=(met, todo),
        win=int(result == 1),
        loss=int(result == -1),
        multi=int(counts["attack"] >= 2),
        **{a: counts[a] for a in ACTIONS[1:]},
    )


def move_types(a, b):
    if a == b:
        return "identical"
    if sorted(a) == sorted(b):
        return "reorder"
    attacks = [[m for m in seq if m[0] == 1] for seq in (a, b)]
    if sorted(attacks[0]) != sorted(attacks[1]):
        return "different_attacks"
    if any(m[0] == 1 for m in a + b):
        return "same_attacks"
    return "neither_attacks"


def audit_games(games):
    traces = trace_index(games["latent"])
    roots, forks = {}, {}
    with (OUTDIR / "follow.jsonl").open() as panel:
        for raw in panel:
            row = json.loads(raw)
            uid = tuple(row["id"])
            trace, orders = traces.pop(uid)
            assert orders == row["orders"]
            roots[uid] = root(row, trace)
            if uid[-1] == 0:
                q = row["probe"]
                assert q["beam"]["moves"][0] == row["engine"]["path"][0]
                forks[uid[:-1]] = q
    assert not traces
    records, examples, totals = [], [], Counter()
    split_roots, stages = [], defaultdict(Counter)
    for i, g in enumerate(games["latent"]):
        seed, seat = g["seed"], g["seat"]
        own = list(turns(g))
        for arm in ("beam", "mcts"):
            other = games[arm][i]
            assert (other["seed"], other["seat"]) == (seed, seat)
            for (grade, moves), (alt, seq) in zip(own, turns(other), strict=False):
                assert grade["turn"] == alt["turn"] and grade["orders"] == alt["orders"]
                check = forks[seed, seat, grade["turn"]][arm]
                assert check["moves"] == seq, (
                    seed,
                    seat,
                    grade["turn"],
                    arm,
                    seq,
                    check["moves"],
                )
                totals[arm + "_matched"] += 1
                if moves != seq:
                    break
        for j, (grade, moves) in enumerate(own):
            idx = (seed, seat, grade["turn"])
            q = forks[idx]
            last = j + 1 == len(own)
            after = (
                g["outcome"]
                if last
                else forks[seed, seat, own[j + 1][0]["turn"]]["before"]
            )
            result = g["results"][seat - 1] if last else None
            delta = {"latent": changes(q["before"], after, seat, grade, moves, result)}
            for arm in ("mcts", "beam"):
                f = q[arm]
                (gr,) = f["details"]
                assert (
                    gr["orders"] == grade["orders"]
                    and gr["initially_met"] == grade["initially_met"]
                )
                delta[arm] = changes(
                    q["before"], f["after"], seat, gr, f["moves"], f["result"]
                )
                if f["moves"] == moves:
                    assert delta[arm] == delta["latent"] and f["after"] == after
            for arm in ARM:
                records.append((seed, arm, delta[arm]))
            alt = q["mcts"]["moves"]
            cls = move_types(alt, moves)
            totals[cls] += 1
            r = roots[idx + (0,)]
            diff = next(
                (k for k, (a, b) in enumerate(zip(alt, moves, strict=False)) if a != b),
                None,
            )
            stage = "same"
            at = None
            if alt != moves:
                assert diff is not None
                totals["changed"] += 1
                totals[
                    "first_" + ACTIONS[alt[diff][0]] + "-" + ACTIONS[moves[diff][0]]
                ] += 1
                totals["either_first_attack"] += int(
                    alt[diff][0] == 1 or moves[diff][0] == 1
                )
                totals["same_opening"] += int(diff > 0)
                at = roots.get(idx + (diff,))
                totals["diverged_during_burst"] += int(at is None)
                if at is not None:
                    assert at["pick"] == alt[diff] and at["played"] == moves[diff]
                    split_roots.append(at)
                stage = at["stage"] if at else "burst"
                s = stages[stage]
                s["n"] += 1
                for field in ("net", "trade"):
                    change = delta["mcts"][field] - delta["latent"][field]
                    s[field + "_up"] += int(change > 0)
                    s[field + "_down"] += int(change < 0)
                    s[field + "_delta"] += change
                if at is not None:
                    for length in (2, 3):
                        actual = alt[diff : diff + length]
                        if len(actual) == length and at["path"][:length] == actual:
                            s[f"played_pv{length}"] += 1
                            s[f"surviving_pv{length}"] += int(
                                any(line[:length] == actual for line in at["lines"])
                            )
            for k in (
                "net",
                "trade",
                "win",
                "loss",
                "cities",
                "ceded",
                "villages",
                "giants",
                "production",
                "attack",
            ):
                d = delta["mcts"][k] - delta["latent"][k]
                if d:
                    totals[k + ("_up" if d > 0 else "_down")] += 1
            examples.append(
                {
                    "id": idx,
                    "orders": grade["orders"],
                    "cls": cls,
                    "first": diff,
                    "divergence": stage,
                    "visits": at["visits"] if at else None,
                    "removed_at": next(
                        (i + 1 for i, c in enumerate(at["support"]) if c == 0), None
                    )
                    if at
                    else None,
                    "opening_stage": r["stage"],
                    "pv": r["path"],
                    "loss": r["loss"],
                    "support": r["support"],
                    "plan": r["plan"],
                    "used": r["used"],
                    "gpu": moves,
                    "mcts": alt,
                    "beam": q["beam"]["moves"],
                    "delta": delta,
                }
            )
    assert len(examples) == len(forks)
    report = {
        "roots": root_summary(list(roots.values())),
        "starts": root_summary([r for r in roots.values() if r["start"]]),
        "n": len(forks),
        "first_difference": root_summary(split_roots),
        "divergences": stages,
        "counts": totals,
        "turns": compare(
            records, [("mcts", "latent"), ("beam", "latent"), ("mcts", "beam")]
        ),
    }
    with (OUTDIR / "exchanges.jsonl").open("w") as out:
        for ex in examples:
            print(json.dumps(ex, separators=(",", ":")), file=out)
    return report


def main():
    source = digest(SOURCE / "latent.json")
    games = {}
    for arm in ("latent", "mcts", "follow", "single", "beam"):
        folder = SOURCE if arm in ("latent", "mcts") else OUTDIR
        data = json.loads((folder / (arm + ".json")).read_bytes())
        if folder == OUTDIR:
            assert data["source_sha256"] == source
        if arm != "follow":
            games[arm] = data["games"]
    report = audit_games(games)
    report["games"] = games_summary(games)
    report["results"] = {
        a: Counter(details(g)["result"] for g in matches)
        for a, matches in games.items()
    }
    (OUTDIR / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for key in ("n", "counts", "roots", "starts"):
        print(key, report[key])


if __name__ == "__main__":
    main()
