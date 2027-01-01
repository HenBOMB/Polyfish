"""Recursive prediction and goal-directed search for the world_pilot research binary."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "target/release/world_pilot"
SUITE = ROOT / "tests/fixtures/eval_seeds.json"
DIAGNOSTICS = ROOT / "diagnostics/recursive_physics"


def load_seed_file(path=SUITE):
    data = json.loads(path.read_text())
    return {entry["seed"] if isinstance(entry, dict) else entry for entry in data["seeds"]}
