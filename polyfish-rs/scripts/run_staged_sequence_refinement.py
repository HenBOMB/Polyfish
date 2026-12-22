"""Evaluate frozen staged sequence checkpoints on the fixed Polyfish panels and arena."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from report_sequence_refinement import report as summarize, root_key
from run_action_sequence_experiment import (BASELINE, DIAG, ENGINE_DIR, EXPERIMENT, ac_power, clean_env,
                                            identity, mac_hardware, read_json, run_arena_process, write_json)
from world_pilot_sequence_metrics import paired_arenas, paired_rate, repair_transitions


OUT = DIAG / "staged_sequence_refinement"
BASE = EXPERIMENT / "a1_teacher/train_a1/snapshots/step_01500/generator.safetensors"
PROPOSAL = DIAG / "latent_actor_search_20261207/learned_proposals/proposals.safetensors"
A1 = EXPERIMENT / "trained/supervised_a1/proposals.safetensors"
ARMS = ("baseline", "stage1_control", "stage1_duplicate", "stage2_control", "masked0", "masked1", "transformer_ar",
        "A1", "scored0", "guided1", "guided2", "guided4", "unguided1", "unguided2", "unguided4")


def energy_transitions(before, after):
    counts = Counter()
    for old, new in zip(before, after, strict=True):
        originals = {path["root_index"]: path for path in old["paths"]}
        for path in new["paths"]:
            draft = originals[path["root_index"]]
            direction = path["draft_energy"] - draft["draft_energy"]
            prior_legal = draft["legal_prefix"] == draft["length"]
            legal = path["legal_prefix"] == path["length"]
            changed = draft["moves"] != path["moves"]
            counts["evaluated"] += 1
            counts["changed"] += changed
            counts["energy_lower"] += direction < -1e-5
            counts["energy_higher"] += direction > 1e-5
            counts["lower_energy_fixed"] += direction < -1e-5 and legal and not prior_legal
            counts["lower_energy_damaged"] += direction < -1e-5 and prior_legal and not legal
            counts["lower_energy_new_goal"] += direction < -1e-5 and path["fulfilled"] and not draft["fulfilled"]
            counts["changed_verified_prefix"] += (draft["moves"][:draft["legal_prefix"]]
                                                   != path["moves"][:draft["legal_prefix"]])
    return counts


def paired_fixed_roots(before, after, oracle):
    keys = {root_key(row, row["root_index"], row["root"]) for row in oracle["rows"]
            if row["restricted"]["status"] == "found"}

    def totals(audit):
        legality, completion = defaultdict(Counter), defaultdict(Counter)
        for row in audit["rows"]:
            completion[row["seed"]].update({"wins": int(row["played_turn"]["achieved"]), "n": 1})
            for path in row["paths"]:
                if root_key(row, path["root_index"], path["moves"][0]) not in keys:
                    continue
                legal = path["legal_prefix"] == len(path["moves"]) == 5 and all(move[0] != 10 for move in path["moves"])
                legality[row["seed"]].update({"wins": int(legal), "n": 1})
        return ({seed: (totals["wins"], totals["n"]) for seed, totals in mapping.items()}
                for mapping in (legality, completion))

    left = totals(before)
    right = totals(after)
    return {name: paired_rate(a, b) for name, a, b in zip(("legal_five", "whole_turn_goal"), left, right, strict=True)}


def settings(arm, root):
    names = {"stage1_control": ("stage1_control", "generator"), "stage1_duplicate": ("stage1_duplicate", "generator"),
             "transformer_ar": ("transformer_ar", "autoregressive"), "stage2_control": ("stage2_control", "masked")}
    proposal = A1 if arm == "A1" else PROPOSAL
    generator = None if arm == "A1" else BASE
    scorer = None
    if arm in names:
        folder, name = names[arm]
        generator = root / folder / "snapshots/step_01500" / f"{name}.safetensors"
        if arm == "stage2_control":
            generator = root / folder / "step_01500/masked.safetensors"
    if arm.startswith(("masked", "scored", "guided", "unguided")):
        generator = root / "stage2_masked/step_01500/masked.safetensors"
    passes = int(arm[-1]) if arm.startswith(("masked", "guided", "unguided")) else 0
    calibration = None
    if arm.startswith(("scored", "guided", "unguided")):
        score_dir = root / "stage3_length_matched"
        calibration = score_dir / "calibration.json"
        if not read_json(calibration)["gate"]:
            raise ValueError("staged scoring failed the locked validation gate")
        validation = read_json(score_dir / "training.json")["history"][-1]
        scorer = score_dir / f"step_{validation['step']:05d}/sequence_scorer.safetensors"
        if identity(scorer.with_suffix(".pt"))["sha256"] != read_json(calibration)["scorer_sha256"]:
            raise ValueError("calibrated checkpoint differs from the validated scorer")
    return proposal, generator, scorer, calibration, passes, arm.startswith("unguided")


def evaluate(args, arm, part):
    proposal, generator, scorer, calibration, passes, unguided = settings(arm, args.output_dir)
    path = args.output_dir / arm / f"{part}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    exp = {"engine": identity(args.engine), "checkpoint": identity(args.checkpoint),
           "proposal": identity(proposal), "generator": identity(generator) if generator else None,
           "scorer": identity(scorer) if scorer else None, "passes": passes, "unguided": unguided,
           "output": part, "panel": identity(args.panel), "seeds": identity(args.seed_file)}
    if part == "arena":
        exp["arena_repetitions"] = args.arena_repetitions
    if calibration:
        exp["calibration"] = identity(calibration)
    if path.exists():
        result = read_json(path)
        if result["experiment"] != exp:
            raise ValueError(f"frozen benchmark inputs changed at {path}")
    else:
        env = {**clean_env(), "PYTORCH_ENABLE_MPS_FALLBACK": "0", "POLYFISH_LATENT_PROPOSAL": str(proposal)}
        if generator:
            env.update(POLYFISH_LATENT_SEQUENCE_GENERATOR=str(generator), POLYFISH_LATENT_SEQUENCE_MASK_FOLLOWUP_ENDTURN="1")
        if passes:
            env["POLYFISH_PILOT_STAGED_SEQUENCE_PASSES"] = str(passes)
        if scorer:
            env["POLYFISH_PILOT_SEQUENCE_SCORER"] = str(scorer)
        if calibration:
            env["POLYFISH_PILOT_SEQUENCE_CALIBRATION"] = str(calibration)
        if unguided:
            env["POLYFISH_PILOT_UNGUIDED_REPAIR"] = "1"
        print(f"Running {arm} {part}", flush=True)
        power = ac_power()
        result = run_arena_process(args, part, path, args.panel, env, audit_turn=True)
        result["experiment"] = exp
        result["hardware"] = {**mac_hardware(), "power_before": power, "power_after": ac_power()}
        write_json(path, result)
    if part == "arena":
        control = args.output_dir / "stage1_control/arena.json"
        if control.exists() and arm != "stage1_control":
            write_json(path.with_name("paired_arena.json"), paired_arenas(read_json(control), result))
        return
    oracle = read_json(EXPERIMENT / "sequence_decode_audit" / f"{part}.json")
    metrics = summarize(result, oracle)
    if passes:
        before = args.output_dir / ("scored0" if scorer else "masked0") / f"{part}.json"
        if before.exists():
            old_rows = read_json(before)["rows"]
            metrics["repair_transitions"] = repair_transitions(old_rows, result["rows"])
            if scorer:
                metrics["energy_transitions"] = energy_transitions(old_rows, result["rows"])
    if arm.startswith("guided"):
        control = args.output_dir / f"unguided{passes}" / f"{part}.json"
        if control.exists():
            metrics["paired_vs_unguided"] = paired_fixed_roots(read_json(control), result, oracle)
    write_json(path.with_name(f"{part}_report.json"), metrics)
    print(arm, part, metrics["oracle_feasible_fixed_roots"]["strict_no_endturn_exact_five"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    parser.add_argument("--part", choices=("audit", "arena", "all"), default="audit")
    parser.add_argument("--arena-repetitions", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=DIAG / "slow_joint_sigreg_20261121/run400/ema.pt")
    parser.add_argument("--metal-weights", type=Path, default=BASELINE / "metal_base")
    parser.add_argument("--replay-input", type=Path, default=DIAG / "strategist_20261207/fresh_training_panel")
    parser.add_argument("--seed-file", type=Path, default=DIAG / "goal_execution_20261207/test_seeds.json")
    parser.add_argument("--audit-reference", type=Path, default=EXPERIMENT / "a1_teacher/eval_a1/mask_exact.json")
    parser.add_argument("--panel", type=Path, default=EXPERIMENT / "experiment/balanced_panel.json")
    args = parser.parse_args()
    if args.arena_repetitions < 1:
        parser.error("arena repetitions must be positive")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    args.test_maps = len(read_json(args.seed_file)["seeds"])
    parts = {"audit": ("exact", "balanced"), "arena": ("arena",), "all": ("exact", "balanced", "arena")}[args.part]
    for arm in args.arms:
        for part in parts:
            evaluate(args, arm, part)


if __name__ == "__main__":
    main()
