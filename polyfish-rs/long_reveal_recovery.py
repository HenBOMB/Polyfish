"""Run the frozen policies on the same recorded starts of previously missed turns."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from goal_executor_report import turns
from long_dual_arena import ROOT, arms_config, seeds, validate
from long_executor import stream
from long_explore_replay import PANELS
from long_reveal_arena import (
    BINARY,
    FITTED,
    PRIMARY,
    STUDY,
    digest,
    lock,
    need,
    plan,
    write,
)

DIAGNOSIS = ROOT / "exploration" / "diagnosis.jsonl"


def misses():
    records = defaultdict(list)
    with DIAGNOSIS.open() as f:
        for line in f:
            r = json.loads(line)
            if r["arm"] == FITTED and not r["terminal"]:
                records[r["seed"], r["seat"], r["turn"]].append(r)
    need(sum(map(len, records.values())) == 385, "wrong missed-order population")
    return records


def old_turns(data, panel, records):
    starts = {}
    for g in data["games"]:
        for grade, moves in turns(g):
            key = g["seed"], g["seat"], grade["turn"]
            rows = records.get(key)
            if not rows:
                continue
            need(moves[-1][0] == 10 and key not in starts, "wrong turn")
            for r in rows:
                need(
                    (r["panel"], r["orders"], r["actual"], r["completed"])
                    == (panel, grade["orders"], moves, grade["completed"]),
                    "diagnosis does not match history",
                )
                need(
                    grade["orders"][r["slot"]] == r["order"]
                    and not grade["completed"][r["slot"]],
                    "not a miss",
                )
            starts[key] = (
                grade,
                moves,
                [t for t in g["traces"] if t["turn"] == key[-1]],
            )
    need(
        len(starts) == sum(rows[0]["panel"] == panel for rows in records.values()),
        "missing start",
    )
    return starts


def evaluate(arm, game, key, previous, rows):
    old, played, traces = previous
    [(grade, moves)] = list(turns(game))
    need(key == (game["seed"], game["seat"], grade["turn"]), "changed identity")
    need(all(1 <= t["used"] <= 3 for t in game["traces"]), "invalid commitment")
    fog = grade["fog"]
    need(moves[-1][0] == 10 or fog["victory"], "unfinished replay")
    original = (
        fog["original_orders"]
        if fog["original_orders"] is not None
        else grade["orders"]
    )
    need(
        original == old["orders"] and fog["original_targets"] == rows[0]["areas"],
        "different original goals or areas",
    )
    if arm in ("control", "protect"):
        need(
            grade["orders"] == old["orders"]
            and grade["initially_met"] == old["initially_met"],
            "changed exact assignments",
        )
    parity = old == {k: v for k, v in grade.items() if k != "fog"} and moves == played
    known = set(fog["revealed"])
    initial = {tuple(o) for o, ok in zip(original, old["completed"], strict=True) if ok}
    current = {tuple(o) for o in grade["orders"]}
    done = {
        tuple(o)
        for o, ok in zip(grade["orders"], grade["completed"], strict=True)
        if ok
    }
    keep = initial <= done
    old_hits = Counter(tuple(m) for m in played if m[0] == 1)
    hits = Counter(tuple(m) for m in moves if m[0] == 1)
    out = Counter(
        turns=1,
        same_play=int(moves == played),
        same_plan=int(game["traces"] == traces),
        same_grade_and_play=int(parity),
        kept_all=int(keep),
        held_lost=sum(
            a and not b
            for a, b in zip(grade["initially_met"], grade["completed"], strict=True)
        ),
        all_original=int(set(map(tuple, original)) <= done),
        all_assigned=int(all(grade["completed"])),
        attacks_before=old_hits.total(),
        attacks=hits.total(),
        attacks_retained=(hits & old_hits).total(),
        new_tiles=len(known),
        targets=len(set().union(*fog["original_targets"])),
        covered=len(set().union(*fog["original_targets"]) & known),
        victory=int(fog["victory"]),
    )
    for r in rows:
        goal = tuple(r["order"])
        recovered = goal in done
        covered = set(r["footprint"]) <= known
        if arm == "control" and parity:
            need(covered == (r["remaining"] == 0), "control visibility mismatch")
        out.update(
            orders=1,
            removed=int(goal not in current),
            recovered=int(recovered),
            recovered_and_preserved=int(recovered and keep),
            covered_orders=int(covered),
            stepped=int(any(m[:3] == r["order"] for m in moves)),
            newly_covered=int(covered and r["remaining"] > 0),
            lost_coverage=int(not covered and r["remaining"] == 0),
        )
        for field in ("preserve", "joint", "preserve_first"):
            if r.get(field):
                out[field] += 1
                out[field + "_recovered"] += int(recovered)
                out[field + "_kept"] += int(recovered and keep)
        out["from_" + r["last"]] += 1
        out["from_" + r["last"] + "_recovered"] += int(recovered)
    return out


def check_run(data, cfg, starts, arm, records):
    use = data["usage"]
    need(use["device"] == "mps" and use["source"] == "long1", "wrong device or model")
    need(
        data["config"] == cfg
        and use["budget"]["cap"] == 20
        and sum(use["steps"].values()) <= 20 * use["roots"],
        "changed policy",
    )
    total = Counter()
    for key, game in zip(starts, data["games"], strict=True):
        total.update(evaluate(arm, game, key, starts[key], records[key]))
    return total


def run(args):
    folder = STUDY / args.run / "recovery"
    folder.mkdir(exist_ok=True, parents=True)
    records = misses()
    config = lock(args.binary)
    baseline = json.loads((STUDY / args.run / "frozen.json").read_bytes())
    need(config["arms"] == baseline["arms"], "different models or settings")
    hashes = {
        "binary": config["binary"],
        "reference": digest(folder.parent / "frozen.json"),
        "diagnosis": digest(DIAGNOSIS),
    }
    totals = {arm: Counter() for arm in PRIMARY}
    inputs = {}
    for panel in args.panels:
        source = ROOT / panel / (FITTED + ".json")
        fixture = seeds(panel)
        old = json.loads(source.read_bytes())
        validate(old, panel, arms_config()[FITTED], fixture)
        starts = old_turns(old, panel, records)
        identity = dict(hashes, source=digest(source), seeds=digest(fixture))
        print(panel, len(starts), "starts", flush=True)
        if args.preflight:
            continue
        for arm in PRIMARY:
            file = folder / f"{panel}_{arm}.json"
            cfg, head, cap = plan(arm, panel)
            cfg["reveal_replay"] = str(source)
            if file.exists():
                data = json.loads(file.read_bytes())
                need(data["identity"] == identity, "changed recovery settings")
            else:
                need(not args.report, "missing recovery data")
                data = stream(
                    None,
                    cfg,
                    len(old["games"]) // 2,
                    "full",
                    seed_file=fixture,
                    binary=args.binary,
                    readout=head,
                    edge_cap=cap,
                )
                need(hashes["binary"] == digest(args.binary), "binary changed")
                data["identity"] = identity
                write(file, data)
            stats = check_run(data, cfg, starts, arm, records)
            inputs[file.name] = digest(file)
            totals[arm].update(stats)
            print(
                arm,
                {
                    k: stats[k]
                    for k in (
                        "orders",
                        "same_grade_and_play",
                        "recovered",
                        "recovered_and_preserved",
                        "removed",
                        "all_assigned",
                        "newly_covered",
                        "lost_coverage",
                    )
                },
                flush=True,
            )
    if list(args.panels) == list(PANELS) and not args.preflight:
        need(
            all(
                c["orders"] == 385 and c["turns"] == len(records)
                for c in totals.values()
            ),
            "missing cases",
        )
        target = folder / "summary.json"
        report = {"hashes": hashes, "files": inputs, "summary": totals}
        if target.exists():
            need(json.loads(target.read_bytes()) == report, "recovery data changed")
        else:
            write(target, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="r1")
    p.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    p.add_argument("--binary", type=Path, default=BINARY)
    p.add_argument("--report", action="store_true")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    need(args.run.isidentifier(), "invalid path")
    run(args)
