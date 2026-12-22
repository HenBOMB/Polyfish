"""Fit matched masked-repair and sequence-scoring arms on frozen A1 drafts."""

import argparse
from pathlib import Path

from prepare_action_dependency_corpus import OUT, REFERENCE
from run_a1_energy_repair import MASKED
from run_a1_teacher_comparison import BACKBONE, SPLIT, run
from run_action_sequence_experiment import read_json


REPRESENTATIONS = ("id", "structured_v1")


def train(args, representation, head):
    name = "structured" if representation == "structured_v1" else representation
    directory = args.output_dir / f"{name}_{head}"
    mode, kind = ("score_length_matched", "sequence_scorer") if head == "scorer" else ("masked", "masked")
    destination = directory / f"step_{args.steps:05d}" / f"{kind}.pt"
    if not destination.exists():
        arguments = [
            "--backbone", args.checkpoint, "--features", args.reference, "--natural", args.corpus / "features",
            "--validation-natural", args.corpus / "features", "--split", args.split, "--init", MASKED.with_suffix(".pt"),
            "--output", directory, "--mode", mode, "--steps", str(args.steps), "--eval-every", str(args.interval),
            "--batch", "128", "--device", args.device, "--action-representation", representation,
            "--reset-action-input",
        ]
        if args.preserve_clean:
            arguments.append("--preserve-clean")
        if args.balanced_natural:
            arguments.append("--balanced-natural")
        if args.reference_split is not None:
            arguments.extend(("--reference-split", args.reference_split))
        run("world_pilot_staged_sequence.py", arguments)
    stats = read_json(directory / "training.json")
    if stats["history"][-1]["step"] != args.steps:
        raise ValueError(f"{directory} has an incomplete matched run")
    if head == "scorer" and not (directory / "validation_gate.json").is_file():
        run("scripts/check_a1_sequence_corpus.py", [
            "--backbone", args.checkpoint, "--split", args.split, "--corpus", args.corpus,
            "--scorer", destination, "--fit-calibration", directory / "calibration.json",
            "--output", directory / "validation_gate.json",
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=OUT / "corpus")
    parser.add_argument("--output-dir", type=Path, default=OUT / "stage_a")
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--reference-split", type=Path, help="retain the original teacher corpus across natural-data arms")
    parser.add_argument("--representations", nargs="+", choices=REPRESENTATIONS, default=REPRESENTATIONS)
    parser.add_argument("--heads", nargs="+", choices=("scorer", "repair"), default=("scorer", "repair"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--preserve-clean", action="store_true")
    parser.add_argument("--balanced-natural", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.interval) < 1:
        parser.error("steps and interval must be positive")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    for head in args.heads:
        for representation in args.representations:
            train(args, representation, head)


if __name__ == "__main__":
    main()
