"""Replay live legality corrections into the sequence generator and measure transfer."""

import argparse
from collections import Counter
from pathlib import Path

from run_a1_teacher_comparison import BACKBONE, SPLIT, TRAIN_SEEDS, audit_capture, run
from run_action_sequence_experiment import (BASELINE, DIAG, ENGINE_DIR, EXPERIMENT, ac_power, clean_env,
                                            identity, mac_hardware, read_json, run_arena_process, write_json)
from run_staged_sequence_refinement import BASE, PROPOSAL, paired_fixed_roots, summarize
from world_pilot_latent_arena import DEFER_END_TURN_ENV, MASK_END_TURN_ENV, RANKED_FOLLOWUPS_ENV
from world_pilot_sequence_metrics import paired_arenas, paired_rate


ARMS = {"imitation": 0., "correction": 1.}
STEPS = 600
RANK_WIDTH = 128
FEATURES = EXPERIMENT / "features_v2"


def model_env(generator, ranked):
    return {"POLYFISH_LATENT_PROPOSAL": str(PROPOSAL),
            "POLYFISH_LATENT_SEQUENCE_GENERATOR": str(generator),
            RANKED_FOLLOWUPS_ENV: str(RANK_WIDTH if ranked else 0),
            MASK_END_TURN_ENV: "1", DEFER_END_TURN_ENV: "0"}


def collect(args):
    capture = args.output_dir / "capture.json"
    corpus = args.output_dir / "corpus"
    seeds = read_json(SPLIT)["train"]
    if not capture.exists():
        run("world_pilot_latent_arena.py", [
            "--variant", "latent", "--engine", args.engine, "--checkpoint", args.checkpoint,
            "--metal-weights", args.metal_weights, "--seed-file", TRAIN_SEEDS, "--maps", str(len(seeds)),
            "--threads", "12", "--batch", "64", "--max-turns", "30", "--opponent", "strategist",
            "--actor-chunks-split", SPLIT, "--actor-chunks-output", corpus / "train", "--output", capture,
        ], **model_env(BASE, ranked=True))
    report = read_json(capture)
    assets = {"checkpoint": args.checkpoint, "metal_manifest": args.metal_weights / "metal_manifest.json",
              "proposal": PROPOSAL, "sequence_generator": BASE,
              "seed_manifest": TRAIN_SEEDS, "actor_chunks_split": SPLIT}
    if (report.get("ranked_followup_width") != RANK_WIDTH
            or any(report["artifacts"][name]["sha256"] != identity(path)["sha256"] for name, path in assets.items())):
        raise ValueError("the saved correction capture uses different inputs")
    audit = audit_capture(corpus / "train", seeds, report, teacher="guided")
    if not audit.get("corrections"):
        raise ValueError("capture contains no verified corrections")
    write_json(args.output_dir / "capture_audit.json", audit)
    return audit


def train(args):
    audit = collect(args)
    features = args.output_dir / "features"
    train_features = features / "train/manifest.json"
    if not train_features.is_file():
        run("world_pilot_sequence_data.py", [
            "--checkpoint", args.checkpoint, "--split", SPLIT, "--corpus", args.output_dir / "corpus",
            "--output", features, "--part", "train", "--batch", "128", "--device", "mps",
        ])
    manifest = read_json(train_features)
    for seed, shard in manifest["shards"].items():
        source = args.output_dir / "corpus/train" / f"{seed}.jsonl.gz"
        if shard["source_sha256"] != identity(source)["sha256"]:
            raise ValueError(f"cached correction features differ from recorded moves on map {seed}")
    repairs = sum(shard["sources"].get("model_repair", 0) for shard in manifest["shards"].values())
    if repairs != audit["corrections"]:
        raise ValueError("a recorded correction did not reach the training features")
    for arm, weight in ARMS.items():
        destination = args.output_dir / arm
        if not checkpoint(args, arm).is_file():
            run("world_pilot_sequence_train.py", [
                "--checkpoint", args.checkpoint, "--split", SPLIT, "--features", FEATURES,
                "--natural-features", features, "--failed-drafts-only", "--draft-every", "8",
                "--arm", "generator", "--init", BASE.with_suffix(".pt"), "--output", destination,
                "--stop-sequences", "--coherent-teachers", "--continuation-margin", "0.35",
                "--correction-weight", str(weight), "--steps", str(STEPS), "--eval-every", "200",
                "--data-seed", "19297", "--batch", "64", "--device", "mps", "--lr", "0.00015",
                "--checkpoint-snapshots",
            ])
        report = read_json(destination / "training.json")
        if report["eligible_natural_paths"] != repairs or report["configuration"]["correction_weight"] != weight:
            raise ValueError(f"{arm} did not train on the expected corrections")


def checkpoint(args, arm):
    if arm == "frozen":
        return BASE
    return args.output_dir / arm / f"snapshots/step_{STEPS:05d}/generator.safetensors"


def compare_arenas(control, candidate):
    def correction_rates(rows):
        counts = {}
        for row in rows:
            counts.setdefault(row["seed"], Counter()).update(row["actor"])
        return {seed: (totals["ranked_corrections"], totals["ranked_followups"])
                for seed, totals in counts.items()}

    comparisons = paired_arenas(control, candidate)
    for paired, before, after in zip(comparisons, control["timed_runs"], candidate["timed_runs"], strict=True):
        paired["paired_map_intervals"]["corrections_per_executed_followup"] = paired_rate(
            correction_rates(before["game_results"]), correction_rates(after["game_results"]))
    return comparisons


def evaluate(args):
    comparison = {}
    for part in ("exact", "balanced", "arena"):
        reports = {}
        for arm in ("frozen", *ARMS):
            generator = checkpoint(args, arm)
            path = args.output_dir / f"{arm}_{part}.json"
            env = model_env(generator, ranked=True)
            assets = {"engine": args.engine, "checkpoint": args.checkpoint, "generator": generator,
                      "proposal": PROPOSAL, "metal_manifest": args.metal_weights / "metal_manifest.json"}
            if part != "arena":
                assets["seeds"] = args.seed_file
                assets["panel"] = args.panel if part == "balanced" else args.audit_reference
            experiment = {"assets": {name: identity(asset) for name, asset in assets.items()}, "options": env,
                          "repetitions": args.arena_repetitions if part == "arena" else None}
            if path.exists():
                result = read_json(path)
                if result["experiment"] != experiment:
                    raise ValueError(f"benchmark inputs changed at {path}")
            else:
                print(f"Evaluating {arm} on {part}", flush=True)
                power = ac_power()
                result = run_arena_process(args, part, path, args.panel, {**clean_env(), **env}, audit_turn=True)
                if result.get("ranked_followup_width") != RANK_WIDTH:
                    raise ValueError("ranked follow-up outputs were disabled")
                result["experiment"] = experiment
                result["hardware"] = {**mac_hardware(), "power_before": power, "power_after": ac_power()}
                write_json(path, result)
            reports[arm] = result
        if len({tuple(sorted(report["hardware"].items())) for report in reports.values()}) != 1:
            raise ValueError("matched arms ran on different hardware or power settings")
        if part == "arena":
            comparison[part] = {arm: compare_arenas(reports[control], reports[candidate])
                                for arm, control, candidate in (("vs_frozen", "frozen", "correction"),
                                                                ("vs_imitation", "imitation", "correction"))}
        else:
            oracle = read_json(EXPERIMENT / "sequence_decode_audit" / f"{part}.json")
            comparison[part] = {
                "arms": {arm: summarize(result, oracle) for arm, result in reports.items()},
                "vs_frozen": paired_fixed_roots(reports["frozen"], reports["correction"], oracle),
                "vs_imitation": paired_fixed_roots(reports["imitation"], reports["correction"], oracle),
            }
        write_json(args.output_dir / "correction_comparisons.json", comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("collect", "train", "evaluate", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT / "ranked_followup_live")
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--metal-weights", type=Path, default=BASELINE / "metal_base")
    parser.add_argument("--replay-input", type=Path, default=DIAG / "strategist_20261207/fresh_training_panel")
    parser.add_argument("--seed-file", type=Path, default=DIAG / "goal_execution_20261207/test_seeds.json")
    parser.add_argument("--audit-reference", type=Path, default=EXPERIMENT / "a1_teacher/eval_a1/mask_exact.json")
    parser.add_argument("--panel", type=Path, default=EXPERIMENT / "experiment/balanced_panel.json")
    parser.add_argument("--arena-repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.arena_repetitions < 1:
        parser.error("arena repetitions must be positive")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.test_maps = len(read_json(args.seed_file)["seeds"])
    if args.part == "collect":
        collect(args)
    if args.part in ("train", "all"):
        train(args)
    if args.part in ("evaluate", "all"):
        evaluate(args)


if __name__ == "__main__":
    main()
