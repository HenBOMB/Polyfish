"""Recursive prediction and goal-directed search for the world_pilot research binary."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "target/release/world_pilot"
SUITE = ROOT / "tests/fixtures/eval_seeds.json"
DIAGNOSTICS = ROOT / "diagnostics/recursive_physics"
