"""Compare latent A1 drafts with one downstream pass of energy-guided repair."""

import argparse
from pathlib import Path

from report_sequence_refinement import report as summarize
from run_a1_teacher_comparison import BACKBONE, SPLIT, run
from run_action_sequence_experiment import (BASELINE, DIAG, ENGINE_DIR, EXPERIMENT, ac_power, clean_env,
                                            identity, mac_hardware, read_json, run_arena_process, write_json)
from run_staged_sequence_refinement import A1, OUT as STAGED, paired_fixed_roots
from world_pilot_latent_arena import DEFER_END_TURN_ENV, MASK_END_TURN_ENV, RANKED_FOLLOWUPS_ENV
from world_pilot_sequence_metrics import paired_arenas, repair_transitions


OUT = DIAG / "a1_energy_repair"
MASKED = STAGED / "stage2_masked/step_01500/masked.safetensors"
ARMS = ("a1", "a1_energy", "tuned", "tuned_unguided", "tuned_energy")
STEPS = 1500


def train(args):
    features = args.output_dir / "a1_corpus/features"
    destination = args.output_dir / "train"
    if not (destination / f"snapshots/step_{STEPS:05d}/proposals.safetensors").exists():
        run("world_pilot_sequence_train.py", [
            "--checkpoint", args.checkpoint, "--split", SPLIT, "--features", EXPERIMENT / "features_v2",
            "--natural-features", features, "--failed-drafts-only", "--draft-every", "4", "--coherent-teachers",
            "--arm", "ar_control", "--proposal", A1.with_suffix(".pt"), "--output", destination,
            "--continuation-margin", "0.35", "--steps", str(STEPS), "--eval-every", "500",
            "--data-seed", "19297", "--batch", "128", "--device", "mps", "--lr", "0.00015",
            "--checkpoint-snapshots",
        ])
    report = read_json(destination / "training.json")
    if not report.get("eligible_natural_paths") or report["history"][-1]["step"] != STEPS:
        raise ValueError("the proposal did not complete the fixed budget on verified A1 data")


def check_gate(args):
    gate = read_json(args.gate)
    if (gate["scorer_sha256"] != identity(args.scorer.with_suffix(".pt"))["sha256"]
            or gate["calibration_sha256"] != identity(args.calibration)["sha256"]):
        raise ValueError("the scorer and calibration differ from the A1 validation report")
    if not gate["gate"] and not args.diagnostic_energy:
        raise ValueError("the scorer and calibration must pass the locked gate on A1 validation drafts")
    return bool(gate["gate"])


def benchmark(args, arm, part):
    a1 = A1 if arm.startswith("a1") else args.output_dir / f"train/snapshots/step_{STEPS:05d}/proposals.safetensors"
    repair = arm.endswith(("energy", "unguided"))
    env = {
        **clean_env(), "POLYFISH_LATENT_PROPOSAL": str(a1), "POLYFISH_LATENT_SEQUENCE_GENERATOR": str(args.masked),
        "POLYFISH_PILOT_A1_DRAFT": "1", MASK_END_TURN_ENV: "0", DEFER_END_TURN_ENV: "0",
        RANKED_FOLLOWUPS_ENV: str(args.ranked_width),
    }
    files = {"engine": args.engine, "checkpoint": args.checkpoint, "proposal": a1,
             "metal_manifest": args.metal_weights / "metal_manifest.json", "masked": args.masked}
    energy_gate_passed = None
    if repair:
        energy_gate_passed = check_gate(args)
        env.update(POLYFISH_PILOT_STAGED_SEQUENCE_PASSES="1",
                   POLYFISH_PILOT_SEQUENCE_SCORER=str(args.scorer),
                   POLYFISH_PILOT_SEQUENCE_CALIBRATION=str(args.calibration),
                   POLYFISH_PILOT_A1_REPAIR_DIAGNOSTIC=str(int(not energy_gate_passed)))
        files.update(scorer=args.scorer, calibration=args.calibration, gate=args.gate)
    if arm.endswith("unguided"):
        env["POLYFISH_PILOT_UNGUIDED_REPAIR"] = "1"
    if part != "arena":
        files.update(seeds=args.seed_file, panel=args.panel if part == "balanced" else args.audit_reference)
    revision = {"assets": {role: identity(path) for role, path in files.items()}, "arm": arm, "part": part,
                "repetitions": args.arena_repetitions if part == "arena" else None, "ranked_width": args.ranked_width,
                "energy_gate_passed": energy_gate_passed}
    path = args.output_dir / arm / f"{part}.json"
    if path.exists():
        result = read_json(path)
        if result["experiment"] != revision:
            raise ValueError(f"benchmark inputs changed at {path}")
        return result
    print(f"Running {arm} on {part}", flush=True)
    power = ac_power()
    path.parent.mkdir(parents=True, exist_ok=True)
    result = run_arena_process(args, part, path, args.panel, env, audit_turn=True)
    if result.get("ranked_followup_width", 0) != args.ranked_width:
        raise ValueError("native decoder returned the wrong ranked width")
    if part != "arena":
        counts = result["counts"]
        if (counts["endpoint_parity_paths"] != counts["endpoint_progress_matches"]
                or result["max_endpoint_value_error"] > 1e-5):
            raise ValueError("native endpoint scoring diverged from replaying the returned draft")
    result["experiment"] = revision
    result["hardware"] = {**mac_hardware(), "power_before": power, "power_after": ac_power()}
    write_json(path, result)
    return result


def check_ranks(report):
    counts = {"active_rank_heads": 0, "matched_rank_heads": 0}
    for row in report["rows"]:
        draft = row["paths"][0]
        for move, ranks in zip(draft["moves"][1:], draft.get("ranked_followups", ())):
            counts["active_rank_heads"] += 1
            counts["matched_rank_heads"] += bool(ranks and (move == ranks[0] or move[0] == 10 and ranks[0][0] == 12))
    if not counts["active_rank_heads"] or counts["active_rank_heads"] != counts["matched_rank_heads"]:
        raise ValueError(f"ranked actor output differs from its proposed sequence: {counts}")
    return counts


def evaluate(args):
    summary_path = args.output_dir / "benchmark.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    parts = {"all": ("exact", "balanced", "arena"), "audit": ("exact", "balanced"), "arena": ("arena",)}[args.part]
    pairs = (("a1", "tuned"), ("a1", "a1_energy"), ("tuned", "tuned_energy"), ("tuned_unguided", "tuned_energy"))
    for part in parts:
        reports = {arm: benchmark(args, arm, part) for arm in args.arms}
        if any(report["hardware"] != reports[args.arms[0]]["hardware"] for report in reports.values()):
            raise ValueError("matched arms ran on different hardware or power settings")
        if part == "arena":
            summary[part] = {f"{control}_vs_{candidate}": paired_arenas(reports[control], reports[candidate])
                             for control, candidate in pairs if control in reports and candidate in reports}
        else:
            oracle = read_json(EXPERIMENT / "sequence_decode_audit" / f"{part}.json")
            panel = {arm: summarize(result, oracle) for arm, result in reports.items()}
            if args.ranked_width:
                for arm, report in reports.items():
                    panel[arm]["rank_readback"] = check_ranks(report)
            summary[part] = {
                "arms": panel, "comparisons": {
                    f"{control}_vs_{candidate}": {
                        **paired_fixed_roots(reports[control], reports[candidate], oracle),
                        "repairs": repair_transitions(reports[control]["rows"], reports[candidate]["rows"]),
                    }
                    for control, candidate in pairs if control in reports and candidate in reports
                },
            }
        write_json(summary_path, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("train", "audit", "arena", "all"), default="all")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--masked", type=Path, default=MASKED)
    parser.add_argument("--scorer", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--diagnostic-energy", action="store_true", help="measure a scorer that missed the A1 gate")
    parser.add_argument("--metal-weights", type=Path, default=BASELINE / "metal_base")
    parser.add_argument("--replay-input", type=Path, default=DIAG / "strategist_20261207/fresh_training_panel")
    parser.add_argument("--seed-file", type=Path, default=DIAG / "goal_execution_20261207/test_seeds.json")
    parser.add_argument("--audit-reference", type=Path, default=EXPERIMENT / "a1_teacher/eval_a1/mask_exact.json")
    parser.add_argument("--panel", type=Path, default=EXPERIMENT / "experiment/balanced_panel.json")
    parser.add_argument("--arena-repetitions", type=int, default=2)
    parser.add_argument("--ranked-width", type=int, default=128)
    args = parser.parse_args()
    if args.arena_repetitions < 1 or not 0 <= args.ranked_width <= 6506:
        parser.error("arena repetitions must be positive and ranked width must be 0 through 6506")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    scorer_dir = args.output_dir / "a1_corpus/a1_scorer"
    args.scorer = args.scorer or scorer_dir / "step_02000/sequence_scorer.safetensors"
    args.calibration = args.calibration or scorer_dir / "calibration.json"
    args.gate = args.gate or scorer_dir / "a1_validation_gate.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.test_maps = len(read_json(args.seed_file)["seeds"])
    if args.part in ("train", "all"):
        train(args)
    if args.part != "train":
        evaluate(args)


if __name__ == "__main__":
    main()
