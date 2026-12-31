"""Audit the first changed turn with matching own-play histories in the reveal study."""

import argparse
import json
from collections import Counter

from long_dual_audit import complete_turns
from long_reveal_arena import STUDY, digest, need, write
from long_reveal_report import GROUPS


def before(grade):
    fog = grade["fog"]
    return (
        grade["turn"],
        fog["original_orders"]
        if fog["original_orders"] is not None
        else grade["orders"],
        fog["original_targets"],
    )


def classify(a, am, b, bm):
    oa, ob = a["orders"], b["orders"]
    changed_assignment = oa != ob
    result = Counter(
        turns=1, assignment_changed=int(changed_assignment), play_changed=int(am != bm)
    )
    if am == bm:
        need(
            a["fog"]["revealed"] == b["fog"]["revealed"],
            "same moves revealed different tiles",
        )
    else:
        first = next(i for i, (x, y) in enumerate(zip(am, bm)) if x != y)
        if b["fog"]["victory"] and bm[first][0] == 3 and first == len(bm) - 1:
            result["immediate_capture"] = 1
    if am[-1][0] != 10 or bm[-1][0] != 10:
        result["terminal"] = 1
        return result
    result["ordinary"] = 1
    result["just_reordered"] = int(
        am != bm and Counter(map(tuple, am)) == Counter(map(tuple, bm))
    )
    original = set().union(*a["fog"]["original_targets"])

    def values(grade, moves):
        revealed = set(grade["fog"]["revealed"])
        attacks = Counter(tuple(m) for m in moves if m[0] == 1)
        return {
            "all": int(bool(grade["orders"]) and all(grade["completed"])),
            "coverage": len(revealed & original),
            "complete_coverage": int(bool(original) and original <= revealed),
            "tiles": len(revealed),
            "attacks": attacks.total(),
        }, attacks

    left, old = values(a, am)
    right, new = values(b, bm)
    for k, v in left.items():
        delta = right[k] - v
        result[k + "_up"] = int(delta > 0)
        result[k + "_down"] = int(delta < 0)
        result[k + "_net"] = delta
    result["attacks_unchanged"] = int(old == new)
    result["attacks_kept"] = (old & new).total()
    result["attacks_before"] = old.total()
    result["attacks_after"] = new.total()
    result["targets"] = len(original)
    result["coverage_before"] = left["coverage"]
    result["coverage_after"] = right["coverage"]
    result["all_up_same_play"] = int(result["all_up"] and am == bm)
    result["all_up_same_coverage"] = int(
        result["all_up"] and left["coverage"] == right["coverage"]
    )
    return result


def compare(left, right):
    need((left["seed"], left["seat"]) == (right["seed"], right["seat"]), "wrong game")
    seat = left["seat"] - 1
    result = Counter(games=1)
    w0, w1 = left["results"][seat] == 1, right["results"][seat] == 1
    result["win_added"] = int(w1 and not w0)
    result["win_lost"] = int(w0 and not w1)
    for (a, am), (b, bm) in zip(
        complete_turns(left), complete_turns(right), strict=True
    ):
        need(before(a) == before(b), "inconsistent starting goals or fog")
        if am != bm or a["orders"] != b["orders"]:
            result.update(classify(a, am, b, bm))
            return result
        need(a == b, "different grades for identical goals and play")
    need(left["results"] == right["results"], "same actions but different outcome")
    result["unchanged"] = 1
    return result


def audit(directory, group):
    report = json.loads((directory / (group + ".json")).read_bytes())
    totals = {}
    for panel in GROUPS[group]:
        data = {}
        for arm, info in report["summary"].items():
            file = directory / panel / (arm + ".json")
            need(digest(file) == info["files"][panel], "changed game records")
            data[arm] = json.loads(file.read_bytes())["games"]
        for base, arm in [
            ("control", "assign"),
            ("control", "protect"),
            ("control", "both"),
            ("assign", "both"),
            ("protect", "both"),
        ]:
            if base not in data or arm not in data:
                continue
            key = f"{arm}-{base}"
            summary = totals.setdefault(key, Counter())
            for pair in zip(data[base], data[arm], strict=True):
                summary.update(compare(*pair))
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=[g for g in GROUPS if g != "speed"])
    p.add_argument("--run", default="r1")
    p.add_argument("--tag", default="pairs2")
    args = p.parse_args()
    need(args.run.isidentifier(), "invalid run")
    root = STUDY / args.run
    pairs = audit(root, args.group)
    need(args.tag.isidentifier(), "invalid tag")
    target = root / (args.group + "_" + args.tag + ".json")
    if target.exists():
        need(json.loads(target.read_bytes()) == pairs, "changed paired results")
    else:
        write(target, pairs)
    for key, count in pairs.items():
        print(key, dict(count))
