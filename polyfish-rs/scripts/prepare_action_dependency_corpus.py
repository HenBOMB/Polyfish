"""Replay natural tuned-A1 drafts for the action-dependency experiments."""

import argparse
from pathlib import Path
import subprocess

from run_a1_teacher_comparison import BACKBONE, SPLIT, run
from run_action_sequence_experiment import DIAG, ENGINE_DIR, EXPERIMENT, clean_env, identity, read_json, write_json


OUT = DIAG / "action_dependencies"
TUNED = DIAG / "a1_energy_repair/train/snapshots/step_01500/proposals.pt"
PANEL = DIAG / "strategist_20261207/fresh_training_panel"
SEED_DIR = DIAG / "goal_execution_20261207"
REFERENCE = EXPERIMENT / "features_v2"


def exact(args, part, output, drafts=None):
    output.mkdir(parents=True, exist_ok=True)
    split = read_json(args.split)
    manifest = args.seed_dir / f"{part}_seeds.json"
    entries = read_json(manifest)["seeds"]
    seeds = [entry["seed"] if isinstance(entry, dict) else entry for entry in entries]
    wanted = split[part]
    if set(seeds) != set(wanted) or len(seeds) != len(wanted):
        raise ValueError(f"{part} seed manifest does not describe the locked split")
    remaining = [entry for seed, entry in zip(seeds, entries, strict=True)
                 if not (output / f"{seed}.jsonl.gz").is_file()]
    if not remaining:
        return
    pending = output / "pending_seeds.json"
    write_json(pending, {"seeds": remaining})
    command = [args.engine, "graph-sequence-corpus", "--output", output, "--seed-file", pending,
               "--games", str(len(remaining)), "--max-turns", "30", "--fixed-policy", "strategist",
               "--replay-input", args.panel]
    if drafts:
        command.extend(("--sequence-draft-input", drafts))
    subprocess.run(command, cwd=ENGINE_DIR, env=clean_env(), check=True)
    pending.unlink()
    if not all((output / f"{seed}.jsonl.gz").is_file() for seed in wanted):
        raise ValueError(f"exact replay did not cover all {part} seeds")


def prepare(args, part):
    corpus = args.output_dir
    reference = args.reference
    rows = read_json(args.split)[part]
    if not (reference / part / "manifest.json").is_file():
        root_replay = corpus / "root_replay"
        exact(args, part, root_replay / part)
        reference = corpus / "reference"
        run("world_pilot_sequence_data.py", [
            "--checkpoint", args.checkpoint, "--corpus", root_replay, "--output", reference,
            "--split", args.split, "--part", part, "--device", args.device,
        ])
    drafts = corpus / "drafts" / part
    draft_manifest = drafts / "manifest.json"
    if not draft_manifest.is_file():
        run("world_pilot_sequence_drafts.py", [
            "--a1-backbone", args.checkpoint, "--checkpoint", args.proposal, "--split", args.split,
            "--features", reference, "--output", drafts, "--part", part, "--device", args.device,
            "--roots-per-board", str(args.roots_per_board),
        ])
    recorded = read_json(draft_manifest)
    if (recorded["generator"] != identity(args.proposal)["sha256"] or recorded[f"{part}_seeds"] != rows
            or recorded["features_sha256"] != identity(reference / part / "manifest.json")["sha256"]):
        raise ValueError("the archived drafts use different proposal weights, split or positions")
    exact(args, part, corpus / "verified" / part, drafts)
    run("world_pilot_sequence_data.py", [
        "--checkpoint", args.checkpoint, "--corpus", corpus / "verified", "--output", corpus / "features",
        "--split", args.split, "--part", part, "--reuse-features", reference, "--device", args.device,
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT / "corpus")
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--seed-dir", type=Path, default=SEED_DIR)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--proposal", type=Path, default=TUNED)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--roots-per-board", type=int, default=2)
    parser.add_argument("--parts", nargs="+", choices=("train", "validation", "test"),
                        default=("train", "validation", "test"))
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    split = read_json(args.split)
    seeds = [seed for part in ("train", "validation", "test") for seed in split[part]]
    if len(set(seeds)) != len(seeds):
        parser.error("training, validation and test maps must be disjoint")
    for part in args.parts:
        prepare(args, part)


if __name__ == "__main__":
    main()
