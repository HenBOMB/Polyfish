"""Record A1's actual moves and compare matched A1 and Strategist teachers."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys

from run_action_sequence_experiment import BASELINE, DIAG, ENGINE_DIR, EXPERIMENT, clean_env, identity, read_json, write_json
from run_endturn_experiment import AUTOREGRESSIVE, compare_fixed_batches, compare_own_turns
from world_pilot_actor_search import END_TURN
from world_pilot_sequence_data import decision_paths, read_shard
from world_pilot_sequence_metrics import paired_arenas, paired_audit

TEACHERS = ("strategist", "a1")
STRATEGIST = EXPERIMENT / "strategist_chunks"
SPLIT = DIAG / "slow_joint_sigreg_20261121/run400/split.json"
TRAIN_SEEDS = DIAG / "goal_execution_20261207/train_seeds.json"
BACKBONE = SPLIT.with_name("ema.pt")
PARTS = ("exact", "balanced", "arena")


def run(script, arguments, **env):
    subprocess.run([sys.executable, ENGINE_DIR / script, *arguments], cwd=ENGINE_DIR,
                   env={**clean_env(), "PYTORCH_ENABLE_MPS_FALLBACK": "0", **env}, check=True)


def audit_capture(corpus, seeds, capture, teacher="a1"):
    totals = Counter()
    lengths = Counter()
    for seed in seeds:
        turns = defaultdict(list)
        boundaries = {}
        for row in read_shard(corpus / f"{seed}.jsonl.gz"):
            if row["teacher"] != teacher:
                raise ValueError("actor capture contains a different teacher")
            if row["type"] == "counts":
                continue
            key = (row["turn"], row["seat"])
            if row["type"] == "turn_boundary":
                if key in boundaries:
                    raise ValueError(f"duplicate turn boundary on {seed}")
                boundaries[key] = row["pre_end"]
                totals["end_turns"] += int(row["end_turn"])
            else:
                if row["type"] != "decision" or len(row["paths"]) != 1:
                    raise ValueError(f"invalid demonstration record on {seed}")
                moves = row["paths"][0]["moves"]
                if any(code[0] == END_TURN for code in moves):
                    raise ValueError(f"an EndTurn leaked into teacher actions on {seed}")
                list(decision_paths(row))
                if teacher == "guided":
                    totals["corrections"] += len(row.get("corrections", ()))
                turns[key].append((row["ply"], len(moves)))
                lengths[len(moves)] += 1
        if turns.keys() - boundaries.keys():
            raise ValueError(f"actor turn is missing its boundary on {seed}")
        for key, end in boundaries.items():
            offset = 0
            for ply, size in sorted(turns[key]):
                if ply != offset:
                    raise ValueError(f"teacher chunks overlap or omit actions on {seed}")
                offset += size
            if offset != end:
                raise ValueError(f"actor turn coverage differs from its boundary on {seed}")
            totals["actions"] += end
        totals["turns"] += len(boundaries)
    if totals["actions"] != capture["actor"]["non_end_actions"]:
        raise ValueError("capture did not cover every executed non-EndTurn action")
    if totals["end_turns"] != sum(capture["end_turn"]["end_turn_executed"]):
        raise ValueError("capture did not record every real EndTurn boundary")
    if totals["corrections"] != capture["actor"].get("ranked_corrections", 0):
        raise ValueError("capture did not record every committed correction")
    expected = {(seed, seat) for seed in seeds for seat in (1, 2)}
    if capture["games"] != len(expected) or {(row["seed"], row["seat"]) for row in capture["rows"]} != expected:
        raise ValueError("capture did not run both seats on every training map")
    return {"training_maps": len(seeds), "games": capture["games"], "lengths": lengths,
            "chunks": sum(lengths.values()), **totals}


def collect(args, seeds):
    capture_path = args.output_dir / "capture.json"
    corpus = args.output_dir / "corpus/train"
    if not capture_path.exists():
        run("world_pilot_latent_arena.py", [
            "--variant", "latent", "--engine", args.capture_engine, "--checkpoint", BACKBONE,
            "--metal-weights", BASELINE / "metal_base", "--seed-file", TRAIN_SEEDS,
            "--maps", str(len(seeds)), "--threads", "12", "--batch", "64", "--max-turns", "30",
            "--opponent", "strategist", "--actor-chunks-split", SPLIT, "--actor-chunks-output", corpus,
            "--output", capture_path,
        ], POLYFISH_LATENT_PROPOSAL=str(AUTOREGRESSIVE))
    summary = audit_capture(corpus, seeds, read_json(capture_path))
    write_json(args.output_dir / "capture_audit.json", summary)
    print(f"Verified {summary['actions']} executed non-EndTurn actions in {summary['chunks']} A1 chunks", flush=True)


def teacher_budget(feature_dirs, seeds, output):
    paths = {name: features / "train/manifest.json" for name, features in feature_dirs.items()}
    manifests = {name: read_json(path) for name, path in paths.items()}
    for manifest in manifests.values():
        if manifest["seeds"] != seeds or set(manifest["shards"]) != {str(seed) for seed in seeds}:
            raise ValueError("teacher manifests do not cover the same training maps")
    counts = {str(seed): min(m["shards"][str(seed)]["paths"] for m in manifests.values()) for seed in seeds}
    data = {"counts": counts, "unique_paths_per_teacher": sum(counts.values()),
            "features": {name: identity(path) for name, path in paths.items()},
            "available_paths": {name: sum(shard["paths"] for shard in m["shards"].values())
                                for name, m in manifests.items()}}
    if output.exists() and read_json(output) != data:
        raise ValueError("teacher matching changed")
    write_json(output, data)
    print(f"Matched {data['unique_paths_per_teacher']} distinct chunks per teacher by map", flush=True)
    return data


def train(args, seeds):
    features = args.output_dir / "features"
    manifest = features / "train/manifest.json"
    if manifest.exists():
        cache = read_json(manifest)
        for seed in seeds:
            shard = args.output_dir / "corpus/train" / f"{seed}.jsonl.gz"
            if cache["shards"][str(seed)]["source_sha256"] != identity(shard)["sha256"]:
                raise ValueError(f"cached A1 features differ from the captured shard for seed {seed}")
    else:
        run("world_pilot_sequence_data.py", [
            "--checkpoint", BACKBONE, "--split", SPLIT, "--corpus", args.output_dir / "corpus",
            "--output", features, "--part", "train", "--batch", "128", "--device", "mps",
        ])
    feature_dirs = {"strategist": STRATEGIST / "features", "a1": features}
    budget = args.output_dir / "teacher_map_budget.json"
    matched = teacher_budget(feature_dirs, seeds, budget)
    initial = Path(read_json(EXPERIMENT / "extension/validation/selection_B.json")["selected"]["asset"]["path"])
    for teacher in TEACHERS:
        dest = args.output_dir / f"train_{teacher}"
        if not (dest / "snapshots/step_01500/generator.safetensors").exists():
            run("world_pilot_sequence_train.py", [
                "--checkpoint", BACKBONE, "--split", SPLIT, "--features", EXPERIMENT / "features_v2",
                "--arm", "generator", "--init", initial.with_suffix(".pt"), "--output", dest,
                "--teacher-features", feature_dirs[teacher], "--teacher-map-budget", budget,
                "--stop-sequences", "--coherent-teachers", "--draft-every", "4",
                "--continuation-margin", "0.35", "--steps", "1500", "--eval-every", "500",
                "--data-seed", "19297", "--batch", "128", "--device", "mps", "--lr", "0.00015",
                "--checkpoint-snapshots",
            ])
        report = read_json(dest / "training.json")
        if report["eligible_teacher_paths"] != matched["unique_paths_per_teacher"]:
            raise ValueError("training used a different teacher sample budget")


def evaluate(args):
    budget = identity(args.output_dir / "teacher_map_budget.json")
    runs = [read_json(args.output_dir / f"train_{t}/training.json") for t in TEACHERS]
    for key in ("initial_checkpoint_sha256", "backbone_sha256", "eligible_teacher_paths", "teacher_map_budget_sha256"):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"training input mismatch: {key}")
    if runs[0]["teacher_map_budget_sha256"] != budget["sha256"]:
        raise ValueError("training reports do not use the locked teacher matching")
    for key in ("steps", "batch", "seed", "data_seed", "lr", "continuation_margin", "draft_every",
                "stop_sequences", "coherent_teachers"):
        if runs[0]["configuration"][key] != runs[1]["configuration"][key]:
            raise ValueError(f"training config mismatch: {key}")
    for teacher in TEACHERS:
        checkpoint = args.output_dir / f"train_{teacher}/snapshots/step_01500/generator.safetensors"
        run("scripts/run_endturn_experiment.py", [
            "--part", "all", "--arms", "mask", "--generator", checkpoint,
            "--engine", args.eval_engine, "--output-dir", args.output_dir / f"eval_{teacher}",
        ])

    comparisons = {}
    for part in PARTS:
        left, right = [read_json(args.output_dir / f"eval_{t}/mask_{part}.json") for t in TEACHERS]
        common = ("engine", "checkpoint", "metal_manifest", "proposal", "seed_manifest", "audit_panel", "treatment")
        if any(left["experiment"].get(k) != right["experiment"].get(k) for k in common):
            raise ValueError("teacher checkpoints were evaluated under different configurations")
        if part == "arena":
            if left["hardware"] != right["hardware"]:
                raise ValueError("matched arenas ran under different hardware or power")
            comparisons[part] = paired_arenas(left, right)
        else:
            comparisons[part] = {"drafts": paired_audit(left["rows"], right["rows"]),
                                 "played_turns": compare_own_turns(left["rows"], right["rows"])}
            if part == "exact":
                comparisons[part]["fixed_batch_latency"] = compare_fixed_batches(left, right)
    write_json(args.output_dir / "paired_teacher_comparisons.json", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("collect", "train", "evaluate", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT / "a1_teacher")
    parser.add_argument("--capture-engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--eval-engine", type=Path, default=EXPERIMENT / "endturn/longer_eval/engine/world_pilot")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = read_json(SPLIT)["train"]
    if args.part in ("collect", "all"):
        collect(args, seeds)
    if args.part in ("train", "all"):
        train(args, seeds)
    if args.part in ("evaluate", "all"):
        evaluate(args)


if __name__ == "__main__":
    main()
