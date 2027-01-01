"""Additive whole-turn goal, action, and fog counts for a single game.

Fog footprints are initial hidden-tile sets. Peelability is only a necessary
initial-range scheduling check; it does not establish a legal action sequence.
"""

from collections import Counter
from itertools import groupby

FIELDS = (
    "turns",
    "actions",
    "attacks",
    "all_eligible_turns",
    "all_completed_turns",
    "open_orders",
    "open_completed",
    "explore_eligible_turns",
    "explore_completed_turns",
    "explore_orders",
    "explore_completed",
    "explore_direct_steps",
    "explore_target_tiles",
    "explore_revealed_target_tiles",
    "fog_revealed_tiles",
    "explore_duplicate_orders",
    "unschedulable_turns",
    "original_target_tiles",
    "original_revealed_target_tiles",
    "original_explore_orders",
    "original_unschedulable_turns",
    "assigned_eligible_turns",
    "assigned_completed_turns",
)
PREFIXES = ("inclusive", "ordinary", "victory", "terminal_other")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _tiles(items, size):
    _require(isinstance(items, list), "footprint must be a list")
    _require(all(type(x) is int and 0 <= x < size * size for x in items), "invalid tile")
    _require(len(items) == len(set(items)), "duplicate tile in footprint")
    return set(items)


def _peelable(areas):
    remaining = [s for s in areas if s]
    while remaining:
        for i, area in enumerate(remaining):
            if area.difference(*remaining[:i], *remaining[i + 1 :]):
                remaining.pop(i)
                break
        else:
            return False
    return True


def turns(game):
    groups = groupby(game["traces"], key=lambda trace: trace["turn"])
    for (turn, searches), grade in zip(groups, game["turn_details"], strict=True):
        _require(grade["seat"] == game["seat"] and turn == grade["turn"], "wrong turn or seat")
        moves = []
        for trace in searches:
            plan, used = trace["plan"], trace["used"]
            _require(0 < used <= len(plan) <= 10, "invalid plan length")
            _require(all(m[0] != 10 for m in plan[:-1]), "plan crosses a turn boundary")
            moves.extend(plan[:used])
        _require(all(m[0] != 10 for m in moves[:-1]), "moves after end turn")
        yield grade, moves


def game_stats(game: dict) -> dict:
    """Return integer counts; each category is additive across games and maps."""
    result = {f"{p}_{f}": 0 for p in PREFIXES for f in FIELDS}
    result["games"] = 1
    _require(game["terminal"] is True, "game must be terminal")
    seat, size = game["seat"], game["board_size"]
    _require(seat in (1, 2) and type(size) is int and size > 0, "invalid game identity")
    seen_turns, seen_fog = set(), set()
    assigned, met = [0] * 6, [0] * 6
    action_count = 0
    details = game["turn_details"]
    for index, (grade, moves) in enumerate(turns(game)):
        turn = grade["turn"]
        _require(
            turn not in seen_turns and (not seen_turns or turn > max(seen_turns)),
            "invalid turn ordering",
        )
        seen_turns.add(turn)
        orders, completed, held = (
            grade["orders"],
            grade["completed"],
            grade["initially_met"],
        )
        _require(len(orders) == len(completed) == len(held), "grade lengths differ")
        _require(all(type(x) is bool for x in completed + held), "invalid grade flags")
        _require(
            all(isinstance(o, list) and len(o) == 3 and type(o[0]) is int and 0 <= o[0] < 6 for o in orders),
            "invalid orders",
        )
        _require(
            all(isinstance(m, list) and len(m) >= 3 and type(m[0]) is int and 0 <= m[0] <= 10 for m in moves),
            "invalid actions",
        )
        fog = grade["fog"]
        _require(type(fog["victory"]) is bool, "invalid victory flag")
        end = moves[-1][0] == 10
        _require(
            not fog["victory"] or (not end and index == len(details) - 1 and game["results"][seat - 1] == 1),
            "inconsistent victory",
        )
        _require(end or index == len(details) - 1, "unfinished turn")
        category = "ordinary" if end else "victory" if fog["victory"] else "terminal_other"
        _require(
            end or game["results"][seat - 1] != 1 or fog["victory"],
            "missing terminal victory",
        )
        before = fog["original_orders"] if fog.get("original_orders") is not None else orders
        _require(len(fog["original_targets"]) == len(before), "original target lengths differ")
        targets = [_tiles(a, size) for a in fog["targets"]]
        original = [_tiles(a, size) for a in fog["original_targets"]]
        revealed = _tiles(fog["revealed"], size)
        _require(len(targets) == len(orders), "target lengths differ")
        _require(
            all(not a for a, o in zip(targets, orders) if o[0] != 2),
            "non-exploration footprint",
        )
        _require(not seen_fog.intersection(revealed), "tile revealed twice")
        _require(
            not seen_fog.intersection(set().union(*targets, *original)),
            "target was already revealed",
        )
        seen_fog.update(revealed)
        open_ids = [i for i, h in enumerate(held) if not h]
        explore = [i for i in open_ids if orders[i][0] == 2]
        areas = [targets[i] for i in explore]
        union = set().union(*areas)
        orig_union = set().union(*original)
        duplicates = Counter(frozenset(a) for a in areas if a)
        data = {
            "turns": 1,
            "actions": len(moves),
            "attacks": sum(m[0] == 1 for m in moves),
            "all_eligible_turns": int(bool(open_ids)),
            "all_completed_turns": int(bool(open_ids) and all(completed[i] for i in open_ids)),
            "open_orders": len(open_ids),
            "open_completed": sum(completed[i] for i in open_ids),
            "explore_eligible_turns": int(bool(explore)),
            "explore_completed_turns": int(bool(explore) and all(completed[i] for i in explore)),
            "explore_orders": len(explore),
            "explore_completed": sum(completed[i] for i in explore),
            "explore_direct_steps": sum(any(m[:3] == [2, *orders[i][1:]] for m in moves) for i in explore),
            "explore_target_tiles": len(union),
            "explore_revealed_target_tiles": len(union & revealed),
            "fog_revealed_tiles": len(revealed),
            "explore_duplicate_orders": sum(n for n in duplicates.values() if n > 1),
            "unschedulable_turns": int(not _peelable(areas)),
            "original_target_tiles": len(orig_union),
            "original_revealed_target_tiles": len(orig_union & revealed),
            "original_explore_orders": sum(bool(a) for a in original),
            "original_unschedulable_turns": int(not _peelable(original)),
            "assigned_eligible_turns": int(bool(orders)),
            "assigned_completed_turns": int(bool(orders) and all(completed)),
        }
        for p in ("inclusive", category):
            for k, v in data.items():
                result[f"{p}_{k}"] += v
        for order, done in zip(orders, completed):
            assigned[order[0]] += 1
            met[order[0]] += int(done)
        action_count += len(moves)
    metrics = game["metrics"]
    _require(
        action_count == metrics["actions"] and len(details) == metrics["turns"],
        "action or turn totals differ",
    )
    _require(assigned == metrics["orders"] and met == metrics["met"], "order totals differ")
    _require(
        result["inclusive_all_eligible_turns"] == sum(metrics["required_by_count"][1:]),
        "eligible totals differ",
    )
    _require(
        result["inclusive_all_completed_turns"] == sum(metrics["all_required_met_by_count"][1:]),
        "completion totals differ",
    )
    return result
