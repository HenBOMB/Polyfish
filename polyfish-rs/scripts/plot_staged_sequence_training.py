"""Plot the locked training histories for the staged action sequence pilot."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig, grid = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    panels = [
        (grid[0, 0], "One-shot and autoregressive", "Validation action loss", [
            ("stage1_control", "Parallel control", ("validation", "action_loss")),
            ("stage1_duplicate", "Duplicate penalty", ("validation", "action_loss")),
            ("transformer_ar", "Autoregressive", ("validation", "action_loss")),
        ]),
        (grid[0, 1], "Masked reconstruction", "All-masked validation loss", [
            ("stage2_control", "All-masked control", ("validation", "all_masked_loss")),
            ("stage2_masked", "Mixed masks", ("validation", "all_masked_loss")),
        ]),
        (grid[1, 0], "Whole-draft energy", "Correctly ranked pairs", [
            ("stage3_synthetic", "Synthetic only", ("validation", "pair_rank")),
            ("stage3_natural", "Includes natural errors", ("validation", "pair_rank")),
            ("stage3_length_matched", "Length-matched real errors", ("validation", "pair_rank")),
        ]),
        (grid[1, 1], "Local error scores", "First error at rank one", [
            ("stage3_synthetic", "Synthetic only", ("validation", "first_error_top1")),
            ("stage3_natural", "Includes natural errors", ("validation", "first_error_top1")),
            ("stage3_length_matched", "Length-matched real errors", ("validation", "first_error_top1")),
        ]),
    ]
    for ax, title, ylabel, series in panels:
        for arm, name, (section, metric) in series:
            history = args.directory / arm / "training.json"
            if history.exists():
                rows = json.loads(history.read_text())["history"]
                ax.plot([row["step"] for row in rows], [row[section][metric] for row in rows], "o-", label=name)
        ax.set(title=title, xlabel="Updates", ylabel=ylabel)
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend(frameon=False)
    grid[1, 0].axhline(0.7, linestyle="--", linewidth=1, color="0.55")
    grid[1, 1].axhline(0.55, linestyle="--", linewidth=1, color="0.55")
    calibration = args.directory / "stage3_length_matched/calibration.json"
    if calibration.exists():
        value = json.loads(calibration.read_text())["validation"]["original_generator"]["calibrated"]
        for ax, metric in ((grid[1, 0], "pair_rank"), (grid[1, 1], "first_error_top1")):
            ax.plot([1000], [value[metric]], "D", label="Calibrated")
            ax.legend(frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)


if __name__ == "__main__":
    main()
