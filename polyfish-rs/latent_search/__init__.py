"""Recursive prediction and goal-directed search for the world_pilot research binary."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "target/release/world_pilot"
SUITE = ROOT / "tests/fixtures/eval_seeds.json"
DIAGNOSTICS = ROOT / "diagnostics/recursive_physics"


def native_env():
    env = os.environ.copy()
    if sys.platform == "darwin":
        import torch

        lib = Path(torch.__file__).resolve().parent / "lib"
        previous = env.get("DYLD_LIBRARY_PATH")
        env["DYLD_LIBRARY_PATH"] = f"{lib}{os.pathsep}{previous}" if previous else str(lib)
    return env
