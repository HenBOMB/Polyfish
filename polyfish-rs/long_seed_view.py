"""Generate a standalone game-by-game view from verified goal-executor logs."""

import json
import re
from pathlib import Path

from goal_executor_report import turns
from long_seed_arena import ARENA, ARMS, ROOT, manifest
from long_seed_report import details, evaluate


def labels():
    types = (ROOT / "src/types.rs").read_text()
    mapper = (ROOT / "src/ai/mapper.rs").read_text()

    def variants(name):
        body = types.split(f"pub enum {name} {{", 1)[1].split("}", 1)[0]
        return {int(i): v for v, i in re.findall(r"^\s*(\w+)\s*=\s*(-?\d+),", body, re.MULTILINE)}

    options = {}
    for kind, offset in [("StructureType", 0), ("UnitType", 48), ("TechnologyType", 112)]:
        names = [name for i, name in variants(kind).items() if i > 0]
        options.update(enumerate(names, offset))
    for kind, offset in [("AbilityType", 160), ("CityRewardType", 181)]:
        options.update({int(i) + offset: v for v, i in re.findall(kind + r"::(\w+) => (\d+),", mapper)})
    options[191] = "Other reward"
    if options[48] != "Warrior" or options[183] != "Workshop" or options[117] != "Organization":
        raise ValueError("unexpected action mapping")
    return options, variants("TechnologyType")


def pack(game, options, tech):
    entry = details(game)
    rows = []
    for grade, moves in turns(game):
        for kind, s, d, o in moves:
            assert 0 < kind <= 10 and (o == 192 or o in options)
        orders = []
        for (k, s, d), met in zip(grade["orders"], grade["completed"], strict=True):
            orders.append([k, s, tech[d] if k == 4 else d, int(met)])
        rows.append([grade["turn"], orders, moves])
    entry["turns"] = rows
    return entry


def export():
    options, tech = labels()
    bundle = {"options": options, "entries": manifest(), "modes": {}}
    for mode in ("might", "domination"):
        evaluate(mode)
        players = []
        for arm in ARMS:
            data = json.loads((ARENA / mode / f"{arm}.json").read_bytes())
            players.append([pack(g, options, tech) for g in data["games"]])
        bundle["modes"][mode] = players
    raw = json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    html = Path(__file__).with_suffix(".html").read_text()
    (ARENA / "games.html").write_text(html.replace("/*DATA*/", raw))


if __name__ == "__main__":
    export()
