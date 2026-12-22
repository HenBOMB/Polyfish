"""Audit locked action encodings in the native pilot and time viable arms."""

import argparse
from pathlib import Path

from prepare_action_dependency_corpus import OUT, PANEL, SEED_DIR, TUNED
from report_sequence_refinement import report as summarize
from run_a1_energy_repair import MASKED, check_ranks
from run_a1_teacher_comparison import BACKBONE
from run_action_sequence_experiment import (BASELINE, ENGINE_DIR, EXPERIMENT, ac_power, clean_env,
                                            identity, mac_hardware, read_json, run_arena_process, write_json)
from run_staged_sequence_refinement import paired_fixed_roots
from world_pilot_latent_arena import DEFER_END_TURN_ENV, MASK_END_TURN_ENV, RANKED_FOLLOWUPS_ENV
from world_pilot_sequence_metrics import paired_arenas, repair_transitions


ARMS = ("plain", "id", "structured")


def benchmark(args, arm, part):
    assets = {"engine": args.engine, "checkpoint": args.checkpoint, "proposal": TUNED.with_suffix(".safetensors"),
              "metal_manifest": args.metal_weights / "metal_manifest.json"}
    model_dir = args.models / f"{arm}_scorer"
    masked = MASKED if arm == "plain" else args.models / f"{arm}_repair/step_{args.steps:05d}/masked.safetensors"
    assets["repair"] = masked
    env = {**clean_env(), "POLYFISH_LATENT_PROPOSAL": str(assets["proposal"]),
           "POLYFISH_LATENT_SEQUENCE_GENERATOR": str(masked), "POLYFISH_PILOT_A1_DRAFT": "1",
           RANKED_FOLLOWUPS_ENV: "128", MASK_END_TURN_ENV: "0", DEFER_END_TURN_ENV: "0"}
    if arm != "plain":
        assets.update(scorer=model_dir / f"step_{args.steps:05d}/sequence_scorer.safetensors",
                      calibration=model_dir / "calibration.json", gate=model_dir / "validation_gate.json")
        gate = read_json(assets["gate"])
        if (gate["calibration_sha256"] != identity(assets["calibration"])["sha256"]
                or gate["scorer_sha256"] != identity(assets["scorer"].with_suffix(".pt"))["sha256"]):
            raise ValueError(f"{arm} differs from its validation report")
        env.update(POLYFISH_PILOT_STAGED_SEQUENCE_PASSES="1",
                   POLYFISH_PILOT_SEQUENCE_SCORER=str(assets["scorer"]),
                   POLYFISH_PILOT_SEQUENCE_CALIBRATION=str(assets["calibration"]),
                   POLYFISH_PILOT_A1_REPAIR_DIAGNOSTIC=str(int(not gate["gate"])))
    if part != "arena":
        assets["selection_panel"] = args.panel if part == "balanced" else args.audit_reference
        assets["seeds"] = args.seed_file
    revision = {"assets": {role: identity(asset) for role, asset in assets.items()}, "arm": arm, "part": part,
                "repetitions": args.arena_repetitions if part == "arena" else None}
    path = args.output_dir / arm / f"{part}.json"
    if path.exists():
        result = read_json(path)
        if result["experiment"] != revision:
            raise ValueError(f"{path} was recorded with different inputs")
        return result
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running {arm} on {part}", flush=True)
    before = ac_power()
    result = run_arena_process(args, part, path, args.panel, env, audit_turn=True)
    result["hardware"] = {**mac_hardware(), "power_before": before, "power_after": ac_power()}
    result["experiment"] = revision
    if part == "arena":
        if any(run["end_turn"]["end_turn_executed"][1:] != [0] * 4 for run in result["timed_runs"]):
            raise ValueError("native actor executed a follow-up EndTurn")
    else:
        counts = result["counts"]
        if (counts["endpoint_parity_paths"] != counts["endpoint_progress_matches"]
                or result["max_endpoint_value_error"] > 1e-5):
            raise ValueError("endpoint scoring failed PyTorch replay parity")
        result["rank_parity"] = check_ranks(result)
    write_json(path, result)
    return result


def comparisons(before, after, oracle):
    result = repair_transitions(before["rows"], after["rows"])
    edited_after_failure = 0
    for row, other in zip(before["rows"], after["rows"], strict=True):
        fixed_roots = {path["root_index"]: path for path in other["paths"]}
        for path in row["paths"]:
            changed = fixed_roots[path["root_index"]]
            start = next((i for i, (a, b) in enumerate(zip(path["moves"], changed["moves"])) if a != b), None)
            edited_after_failure += (start is not None and path["legal_prefix"] < len(path["moves"])
                                     and start > path["legal_prefix"])
    return {**paired_fixed_roots(before, after, oracle),
            "repairs": {**result, "edited_only_after_failure": edited_after_failure}}


def diagnostic_case(reports):
    fixture = read_json(ENGINE_DIR / "tests/fixtures/action_dependency_saved_case.json")
    keys = ("seed", "turn", "seat")
    cases = {"reference": fixture}
    for arm, report in reports.items():
        cases[arm] = [row for row in report["rows"]
                      if all(row[k] == fixture[k] for k in keys)]
    for row in cases.get("plain", ()):
        if row["goal"] == fixture["goal"]:
            choice = next(p for p in row["paths"] if p["root_index"] == fixture["root_index"])
            if choice["moves"] != fixture["legal_moves"] or choice["legal_prefix"] != 5:
                raise ValueError("the saved tile-54 diagnostic failed to reproduce its legal A1 draft")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=OUT / "stage_a")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--part", choices=("audit", "arena"), default="audit")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--arena-repetitions", type=int, default=2)
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--metal-weights", type=Path, default=BASELINE / "metal_base")
    parser.add_argument("--replay-input", type=Path, default=PANEL)
    parser.add_argument("--seed-file", type=Path, default=SEED_DIR / "test_seeds.json")
    parser.add_argument("--audit-reference", type=Path, default=EXPERIMENT / "a1_teacher/eval_a1/mask_exact.json")
    parser.add_argument("--panel", type=Path, default=EXPERIMENT / "experiment/balanced_panel.json")
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    args.output_dir = args.output_dir or args.models / "native"
    args.test_maps = len(read_json(args.seed_file)["seeds"])
    for part in ("exact", "balanced") if args.part == "audit" else ("arena",):
        arms = {arm: benchmark(args, arm, part) for arm in args.arms}
        if len({tuple(sorted(result["hardware"].items())) for result in arms.values()}) != 1:
            raise ValueError("native benchmarks ran on different hardware or power")
        if part == "arena":
            summary = {arm: paired_arenas(arms["plain"], result) for arm, result in arms.items()
                       if arm != "plain" and "plain" in arms}
        else:
            oracle = read_json(EXPERIMENT / "sequence_decode_audit" / f"{part}.json")
            summary = {"arms": {arm: summarize(result, oracle) for arm, result in arms.items()},
                       "comparisons": {arm: comparisons(arms["plain"], result, oracle) for arm, result in arms.items()
                                       if arm != "plain" and "plain" in arms}}
            write_json(args.output_dir / f"{part}_seed_90461069.json", diagnostic_case(arms))
        write_json(args.output_dir / f"{part}_summary.json", summary)


if __name__ == "__main__":
    main()
