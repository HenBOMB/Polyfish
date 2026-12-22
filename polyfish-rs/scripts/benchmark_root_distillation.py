"""Compare the original and distilled five-root native actors on the paired arena."""

import argparse
from pathlib import Path

from prepare_action_dependency_corpus import BACKBONE, TUNED
from run_a1_energy_repair import MASKED
from run_action_sequence_experiment import (BASELINE, DIAG, ENGINE_DIR, ac_power, clean_env,
                                            mac_hardware, run_arena_process, write_json)
from world_pilot_latent_arena import DEFER_END_TURN_ENV, MASK_END_TURN_ENV, RANKED_FOLLOWUPS_ENV
from world_pilot_sequence_metrics import paired_arenas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranker", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DIAG / "root_distillation/arena")
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--metal-weights", type=Path, default=BASELINE / "metal_base")
    parser.add_argument("--arena-repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.arena_repetitions < 1:
        parser.error("arena repetition count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    env = {**clean_env(), "POLYFISH_LATENT_PROPOSAL": str(TUNED.with_suffix(".safetensors")),
           "POLYFISH_LATENT_SEQUENCE_GENERATOR": str(MASKED), "POLYFISH_PILOT_A1_DRAFT": "1",
           RANKED_FOLLOWUPS_ENV: "128", MASK_END_TURN_ENV: "0", DEFER_END_TURN_ENV: "0"}
    reports = {}
    hardware = mac_hardware()
    power = ac_power()
    for arm, updates in (("original", {}), ("distilled", {"POLYFISH_PILOT_ROOT_RANKER": str(args.ranker.resolve())})):
        print(f"Running {arm} with five roots", flush=True)
        path = args.output / f"{arm}.json"
        result = run_arena_process(args, "arena", path, None, {**env, **updates})
        if ac_power() != power:
            raise RuntimeError("power mode changed during the paired arena")
        result["hardware"] = {**hardware, "power": power}
        write_json(path, result)
        reports[arm] = result
    summary = paired_arenas(reports["original"], reports["distilled"])
    write_json(args.output / "comparison.json", summary)


if __name__ == "__main__":
    main()
