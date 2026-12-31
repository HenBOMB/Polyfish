"""Identify the furthest verified opportunity on a missed Explore order's real turn."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

OUT = (
    Path(__file__).resolve().parent
    / "diagnostics/recursive_physics/executor/long/dual/exploration"
)
ARMS = ("fan4c20", "base", "fan4")
STAGES = (
    "missing",
    "not_legal_root",
    "closed",
    "reward_gate",
    "stars",
    "conflict_or_prerequisite",
    "generator",
    "margin",
    "proposal_limit",
    "beam",
    "lost_after_endpoint",
    "lower_tier",
    "compact_filter",
    "cap",
    "final_selection",
    "selected_later",
)
PROOFS = ("any", "preserve", "joint", "win", "preserve_win", "joint_win")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def stage(path, row):
    if path["stage"] != "finalist":
        return path["stage"]
    seq = path["path"]
    ids = [i for i, line in enumerate(row["lines"]) if line["path"][: len(seq)] == seq]
    require(ids, "missing finalist")
    if row["chosen"] in ids:
        require(len(seq) > row["used"], "played verified credited sequence was a miss")
        return "selected_later"
    if not any(i < row["tie"] for i in ids):
        return "lower_tier"
    if not row["useful"]:
        return "compact_filter"
    if not set(row["kept"]).intersection(ids):
        return "cap"
    require(row["ranked"], "retained rival not scored")
    return "final_selection"


def reason(row, alternative):
    chosen = row["lines"][row["chosen"]]
    require(chosen["key"] > alternative["key"], "expected a strict tier difference")
    for label, metric in (
        ("protect", lambda x: (x["done"] & row["held"]).bit_count()),
        ("order_count", lambda x: x["done"].bit_count()),
        ("overlap_penalty", lambda x: -x["overlap"]),
        ("order_priority", lambda x: int(f"{x['done']:07b}"[::-1], 2)),
        ("setup_or_funding", lambda x: x["key"] % 16384),
    ):
        if metric(chosen) != metric(alternative):
            require(
                metric(chosen) > metric(alternative),
                "tier inconsistent with credited mask",
            )
            return label
    raise ValueError("unexplained goal priority")


def can_order(areas):
    # For direct Steps with their initial visibility, the last must reveal a tile no other Step covers.
    todo = [set(s) for s in areas if s]
    while todo:
        for i, s in enumerate(todo):
            if s.difference(*todo[:i], *todo[i + 1 :]):
                todo.pop(i)
                break
        else:
            return False
    return True


def profile(row, proof):
    slot = proof["slot"]
    evidence = next(s for s in row["slots"] if s["slot"] == slot)
    verified = [
        x
        for key in ("paths", "rejected")
        for x in evidence[key]
        if x["actual"] == "credit"
    ]
    by_stage = Counter(stage(x, row) for x in verified)
    best = max(by_stage, key=STAGES.index, default=None)
    playable = [x for x in verified if len(x["path"]) <= 3]
    short = max((stage(x, row) for x in playable), key=STAGES.index, default=None)
    direct = next((x for x in verified if len(x["path"]) == 1), None)
    output = {
        "ply": row["id"][-1],
        "best": best,
        "short": short,
        "opening": stage(direct, row) if direct else None,
        "direct": evidence["direct"],
        "counts": by_stage,
        "survived_to": direct["survived_to"] if direct else None,
        "selected": row["lines"][row["chosen"]]["path"],
        "ranked": row["ranked"],
        "root_score": row["lines"][0]["key"],
        "used": row["used"],
    }
    if best:
        x = min(
            (x for x in verified if stage(x, row) == best), key=lambda x: len(x["path"])
        )
        output.update(path=x["path"], at=x["survived_to"])
        if best == "lower_tier":
            hits = {
                tuple(map(tuple, p["path"]))
                for p in verified
                if p["stage"] == "finalist"
            }
            alternative = next(
                l
                for l in row["lines"]
                if any(tuple(map(tuple, l["path"][: len(h)])) == h for h in hits)
            )
            chosen = row["lines"][row["chosen"]]
            output.update(
                reason=reason(row, alternative),
                alternative=alternative,
                chosen_done=chosen["done"],
                initial=row["initial"],
                chosen_overlap=chosen["overlap"],
                gains=chosen["done"] & ~row["initial"],
                alt_gains=alternative["done"] & ~row["initial"],
            )
    return output


def loss_action(steps, i, proof, recorded):
    move = steps[i]["move"]
    k, s, d, _ = move
    _, a, _b = proof["order"]
    if i + 1 == len(steps):
        return "end" if k == 10 else "win"
    before, after = steps[i]["facts"], steps[i + 1]["facts"]
    if before["initial_left"] > 0 and after["initial_left"] == 0:
        if k == 2 and [2, s, d] in recorded["orders"]:
            return "overlap_explore"
        return "other_reveal"
    if k == 2 and s == a:
        return "source_moved"
    if s == a and k in (1, 3, 4):
        return "source_used"
    if after["destination"] is not None and before["destination"] is None:
        return "destination_occupied"
    if k == 9 or before["source"] != after["source"]:
        return "unit_changed"
    return "other"


def diagnose(turn, proof, recorded, searches):
    slot = proof["slot"]
    steps = [
        dict(s, facts=next(f for f in s["facts"] if f["slot"] == slot))
        for s in turn["steps"]
    ]
    require(
        [s["move"] for s in steps] == recorded["actions"], "different recorded history"
    )
    require(recorded["order"] == proof["order"], "order changed")
    require(turn["terminal"] != recorded["ended_turn"], "turn category mismatch")
    ready = [i for i, s in enumerate(steps) if s["facts"]["status"] == "credit"]
    out = dict(
        terminal=turn["terminal"],
        root_legal=proof["root_legal"],
        root_ready=proof["root_ready"],
        actual_reveal=proof["actual_reveal"],
        footprint=proof["footprint"],
        root_status=steps[0]["facts"]["status"],
        slots=len(recorded["orders"]),
        **{k: proof[k] is not None for k in PROOFS},
    )
    required = [
        a or b
        for a, b in zip(turn["proof"]["held"], recorded["completed"], strict=True)
    ]
    areas = turn["proof"]["footprints"]
    out.update(
        same_fog=any(
            i != slot and area == proof["footprint"] for i, area in enumerate(areas)
        ),
        orderable=can_order(areas),
        preserve_orderable=can_order(
            [a for i, a in enumerate(areas) if required[i] or i == slot]
        ),
        direct_method=proof["any"]["method"] if proof["any"] else None,
        preserve_method=proof["preserve"]["method"] if proof["preserve"] else None,
    )
    for k in PROOFS:
        path = proof[k]
        if path is None:
            continue
        require(
            path["moves"][path["served"]][:3] == proof["order"], "incorrect witness"
        )
        require(
            path["completed"][slot]
            and (path["terminal"] or path["moves"][-1][0] == 10),
            "incomplete witness",
        )
        if "win" in k:
            require(path["win"] and path["terminal"], "no win")
        if k.startswith("joint"):
            require(all(path["completed"]), "false joint")
        if k.startswith("preserve"):
            require(
                all(
                    (not r or c)
                    for r, c in zip(required, path["completed"], strict=True)
                ),
                "lost order",
            )
    if turn["terminal"]:
        require(
            not searches
            and recorded["acting_result"] == 1
            and recorded["game_ending"] == "capital_capture",
            "unexpected terminal",
        )
        return out
    require(searches and searches[0]["id"][-1] == 0, "no turn-start search")
    out.update(
        remaining=steps[-1]["facts"]["initial_left"],
        played_direct=bool(recorded["direct_step_indices"]),
    )
    profiles = [profile(row, proof) for row in searches]
    out["profiles"] = profiles
    out["start"] = profiles[0]["best"]
    out["ever"] = max(
        (p["best"] for p in profiles if p["best"]), key=STAGES.index, default=None
    )
    roots = {p["ply"]: p for p in profiles}
    eligible = [i for i in ready if i in roots]
    for i in eligible:
        require(
            roots[i]["opening"] is not None, "credited direct move not accounted for"
        )
    if ready:
        j = ready[-1]
        decision = roots[steps[j]["root"]]
        out.update(
            last_ply=j,
            lost_at=steps[j]["move"],
            loss=loss_action(steps, j, proof, recorded),
            burst_offset=j - decision["ply"],
            last_root=decision["ply"],
        )
    if eligible:
        found = roots[eligible[-1]]
        out.update(
            last=found["best"],
            reason=found.get("reason"),
            reached=any(
                roots[i]["best"]
                in ("cap", "compact_filter", "final_selection", "selected_later")
                for i in eligible
            ),
            expiry_move=out["lost_at"][0],
            commitment_window=out["last_root"] == found["ply"],
            last_short=found["short"],
            opening=found["opening"],
            survived_to=found["survived_to"],
            ply=found["ply"],
            first_opening=profiles[0]["opening"],
            other_goals=bool(found["direct"]["drop"]),
            overlap=found["direct"]["overlap"],
        )
    if "lost_at" in out:
        out["named_attack"] = out["lost_at"][0] == 1 and any(
            k == 5 and a == out["lost_at"][2] for k, _, a in recorded["orders"]
        )
    if proof["joint"]:
        out["joint_first"] = proof["joint"]["moves"][0][:3] == proof["order"]
    if proof["preserve"]:
        branch = proof["preserve"]["moves"]
        factual = recorded["actions"]
        attacks = Counter(tuple(m) for m in factual if m[0] == 1)
        replayed = Counter(tuple(m) for m in branch if m[0] == 1)
        out["lost_attack"] = bool(attacks - replayed)
        out["lost_spending_attack"] = (
            out["lost_at"][0] == 1 and out["lost_at"] not in branch
        )
        out["preserve_first"] = branch[0][:3] == proof["order"]
        out["preserve_early"] = proof["preserve"]["served"]
        out["same_actions_plus_step"] = Counter(map(tuple, branch)) == Counter(
            map(tuple, factual)
        ) + Counter([tuple(proof["order"] + [192])])
    return out


def breakdown(rows):
    by = defaultdict(list)
    for row in rows:
        by[(row["seed"], row["seat"], row["turn"])].append(row)
    summary = {"orders": len(rows), "turns": len(by)}
    for k in (*PROOFS, "root_legal", "root_ready", "actual_reveal", "played_direct"):
        summary[k] = sum(bool(r.get(k)) for r in rows)
    for k in ("joint", "joint_win"):
        summary[k + "_turns"] = sum(any(r[k] for r in group) for group in by.values())
    for k in ("same_fog", "orderable", "preserve_orderable", "direct_method"):
        summary[k] = dict(Counter(str(row[k]) for row in rows))
    summary["unordered_unpreserved"] = sum(
        not r["preserve_orderable"] and not r["preserve"] for r in rows
    )
    summary["ordered_unpreserved"] = sum(
        r["preserve_orderable"] and not r["preserve"] for r in rows
    )
    if not rows or rows[0]["terminal"]:
        return summary
    for k in (
        "start",
        "last",
        "opening",
        "first_opening",
        "ever",
        "last_short",
        "commitment_window",
        "reason",
        "expiry_move",
        "preserve_method",
        "reached",
        "loss",
        "root_status",
        "remaining",
        "burst_offset",
        "overlap",
        "other_goals",
        "survived_to",
    ):
        summary[k] = dict(Counter(str(row.get(k)) for row in rows))
    summary["same_fog_unpreserved"] = sum(
        r["same_fog"] and not r["preserve"] for r in rows
    )
    summary["same_fog_fully_explored"] = sum(
        r["same_fog"] and not r["remaining"] for r in rows
    )
    summary["validated_hit_ever"] = sum(
        r.get("ever") in ("cap", "compact_filter", "final_selection", "selected_later")
        for r in rows
    )
    summary["same_unit_attack"] = sum(
        r["lost_at"][0] == 1 and r["lost_at"][1] == r["order"][1] for r in rows
    )
    for k in (
        "opening",
        "last",
        "ever",
        "loss",
        "first_opening",
        "reason",
        "lost_attack",
        "named_attack",
        "lost_spending_attack",
        "preserve_first",
        "same_actions_plus_step",
        "preserve_early",
        "expiry_move",
        "actual_reveal",
        "burst_offset",
    ):
        for filt in ("joint", "preserve"):
            summary[k + "_" + filt] = dict(
                Counter(str(row.get(k)) for row in rows if row[filt])
            )
    summary["remaining_some"] = sum(
        0 < r["remaining"] < len(r["footprint"]) for r in rows
    )
    summary["remaining_all"] = sum(r["remaining"] == len(r["footprint"]) for r in rows)
    summary["direct_preserving_entry"] = dict(
        Counter(r["first_opening"] for r in rows if r.get("preserve_first"))
    )
    summary["direct_joint_entry"] = dict(
        Counter(r["first_opening"] for r in rows if r.get("joint_first"))
    )
    summary["unpreserved_no_fog"] = sum(
        not r["preserve"] and not r["remaining"] for r in rows
    )
    summary["preserved_no_fog"] = sum(
        r["preserve"] and not r["remaining"] for r in rows
    )
    summary["unpreserved_singleton_duplicate"] = sum(
        not r["preserve"] and r["same_fog"] and len(r["footprint"]) == 1 for r in rows
    )
    summary["unpreserved_duplicate"] = sum(
        not r["preserve"] and r["same_fog"] for r in rows
    )
    summary["remaining_all_or_some_by_stage"] = dict(
        Counter(r["last"] for r in rows if r["remaining"] > 0)
    )
    summary["cross"] = dict(Counter(f"{r.get('last')} / {r.get('loss')}" for r in rows))
    return summary


def collect(arm, source, panels):
    result = []
    hashes = set()
    for panel in panels:
        raw = json.loads((OUT / "verified" / arm / (panel + ".json")).read_bytes())
        hashes.add(raw["identity"]["binary"])
        traces = defaultdict(list)
        for row in raw["searches"]:
            traces[tuple(row["id"][:3])].append(row)
        before = len(result)
        for game in raw["games"]:
            uid = game["seed"], game["seat"]
            for turn in game["turns"]:
                key = (*uid, turn["turn"])
                searches = traces.pop(key, [])
                for proof in turn["proof"]["orders"]:
                    rec = source.pop((panel, arm, *key, proof["slot"]))
                    out = diagnose(turn, proof, rec, searches)
                    out.update(
                        orders=rec["orders"],
                        actual=rec["actions"],
                        completed=rec["completed"],
                        alternative=(
                            proof["preserve_win"]
                            or proof["win"]
                            or proof["preserve"]
                            or proof["any"]
                        ),
                        areas=turn["proof"]["footprints"],
                    )
                    result.append(
                        dict(
                            panel=panel,
                            arm=arm,
                            seed=uid[0],
                            seat=uid[1],
                            turn=turn["turn"],
                            slot=proof["slot"],
                            order=proof["order"],
                            **out,
                        )
                    )
        require(
            not traces and len(result) - before == raw["misses"],
            "uncounted searches or misses",
        )
    require(len(hashes) == 1, "inconsistent binary")
    return result


def report(arms, panels, tag):
    source = {}
    for line in (OUT / "inventory.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["arm"] not in arms or r["panel"] not in panels:
            continue
        key = tuple(
            r[k] for k in ("panel", "arm", "seed", "seat", "turn", "order_index")
        )
        require(key not in source, "duplicate order")
        source[key] = r
    outputs = {}
    details = []
    for arm in arms:
        rows = collect(arm, source, panels)
        details.extend(rows)
        outputs[arm] = {
            name: breakdown([r for r in rows if r["terminal"] == terminal])
            for name, terminal in [("wins", True), ("normal", False)]
        }
        normal = outputs[arm]["normal"]
        outputs[arm]["games"] = sum(
            len(
                json.loads((OUT / "verified" / arm / (p + ".json")).read_bytes())[
                    "games"
                ]
            )
            for p in panels
        )
        outputs[arm]["searches"] = sum(
            len(
                json.loads((OUT / "verified" / arm / (p + ".json")).read_bytes())[
                    "searches"
                ]
            )
            for p in panels
        )
        outputs[arm]["ordinary_by_panel"] = {
            p: dict(
                Counter(
                    r["last"] for r in rows if r["panel"] == p and not r["terminal"]
                )
            )
            for p in panels
        }
        print(
            arm,
            "normal",
            normal["orders"],
            "witnessed",
            normal["any"],
            "preserved",
            normal["preserve"],
            "joint",
            normal["joint"],
            "stages",
            normal["last"],
        )
    require(not source, "missing orders")
    cases = {}
    for row in details:
        if row["arm"] != "fan4c20" or row["terminal"]:
            continue
        categories = {
            "overlap": row["same_fog"]
            and not row["preserve"]
            and len(row["footprint"]) == 1,
            "pruned": row.get("joint_first")
            and row["first_opening"] == "lost_after_endpoint"
            and not row["actual_reveal"],
            "priority": row.get("joint_first")
            and row["first_opening"] == "lower_tier"
            and not row["actual_reveal"],
            "selection": row["last"] == "final_selection",
            "proposal": row["last"] == "proposal_limit",
        }
        for label, valid in categories.items():
            if valid and (
                label not in cases or len(row["actual"]) < len(cases[label]["actual"])
            ):
                cases[label] = row
    with (OUT / (tag + "_examples.json")).open("x") as f:
        json.dump(cases, f, indent=2, allow_nan=False)
    with (OUT / (tag + ".jsonl")).open("x") as f:
        for record in details:
            print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=f)
    with (OUT / (tag + ".json")).open("x") as f:
        json.dump(outputs, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--panels", nargs="+", default=[f"match{i}" for i in range(1, 7)])
    p.add_argument("--tag", default="diagnosis")
    args = p.parse_args()
    report(args.arms, args.panels, args.tag)
