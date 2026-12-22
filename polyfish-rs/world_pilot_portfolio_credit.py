"""Outcome labels derived from exact, observed portfolio trajectories."""

import base64

import numpy as np

from world_pilot_graph import BOARD
from world_pilot_portfolio_model import SAVE_FOR_TECH


END_TURN = 10
EXPLORE = 2
VISIBLE_CHANNEL = 38
MAP_SIDE = 11


def action_code(move):
    return move["legal"][move["chosen"]]


def served_kind(row, move):
    slot = move["served"]
    return None if slot is None else row["candidates"][row["selected"][slot]][0]


def retained_and_purchased(first, following):
    """Observe reserve retention, affordability after income, and the same tech bought."""
    first_budget = first.get("funding")
    next_budget = following.get("funding")
    if first_budget is None or next_budget is None or first_budget["target"] != next_budget["target"]:
        return False
    before, after = first_budget["before"], first_budget["after"]
    return (before["gap"] > 0 and after["gap"] > 0
            and after["stars"] >= before["stars"]
            and after["remaining_steps"] == before["remaining_steps"]
            and next_budget["before"]["gap"] == 0
            and next_budget["before"]["stars"] > after["stars"]
            and next_budget["after"]["remaining_steps"] == 0)


def saving_pairs(rows):
    starts = {(row["seat"], row["turn"]): row for row in rows}
    for (seat, turn), first in starts.items():
        following = starts.get((seat, turn + 1))
        if following is not None and retained_and_purchased(first, following):
            yield first, following


def visible_tiles(frame):
    return np.frombuffer(base64.b64decode(frame), dtype="<f4", count=BOARD,
                         offset=4 * BOARD * VISIBLE_CHANNEL) > .5


def discovered_near(move, after, target):
    revealed = np.flatnonzero(visible_tiles(after) & ~visible_tiles(move["before"]))
    tx, ty = target % MAP_SIDE, target // MAP_SIDE
    return bool(((np.abs(revealed % MAP_SIDE - tx) <= 2)
                 & (np.abs(revealed // MAP_SIDE - ty) <= 2)).any())


def annotate_self_play_credit(turns):
    """Mark witnessed positive labels while keeping each recorded portfolio intact."""
    saving = {(first["seat"], first["turn"]) for first, following in saving_pairs(turns)
              if first["funding"]["before"]["stars"] > 0
              and any(served_kind(following, move) == SAVE_FOR_TECH for move in following["moves"])}
    for row in turns:
        selected = row["selected"]
        successful = set()
        for i, move in enumerate(row["moves"]):
            move["self_play_credit"] = False
            slot = move["served"]
            if slot is None or row["initially_met"][slot] or not row["completed"][slot]:
                continue
            order = row["candidates"][selected[slot]]
            if order[0] == EXPLORE:
                after = row["moves"][i + 1]["before"] if i + 1 < len(row["moves"]) else row["end"]
                if not discovered_near(move, after, order[2]):
                    continue
            successful.add(selected[slot])
            move["self_play_credit"] = True
        if (row["seat"], row["turn"]) in saving:
            target = row["funding"]["target"]
            for slot, candidate in enumerate(selected):
                order = row["candidates"][candidate]
                if order[0] != SAVE_FOR_TECH or order[2] != target:
                    continue
                successful.add(candidate)
                end = row["moves"][-1]
                remaining = any(i != slot and not initial and not met
                                for i, (initial, met) in enumerate(zip(row["initially_met"], row["completed"])))
                if (action_code(end)[0] == END_TURN and end["active"][slot]
                        and not remaining and len(end["legal"]) > 1):
                    end["self_play_credit"] = True
        row["self_play_goal_credit"] = sorted(successful)
