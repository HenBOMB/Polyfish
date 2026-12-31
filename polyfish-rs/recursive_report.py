"""Create the per-depth tables, figure, and portable checkpoint bundle."""

import csv
import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from recursive_audit import ARMS
from recursive_data import OUT, ROOT


def summarize():
    rows = []
    for panel, folder in [("test", OUT), ("confirmation", OUT / "confirmation")]:
        for name in [*ARMS, "reset", "unchanged", "exact"]:
            stats = json.loads((folder / f"{name}_metrics.json").read_text())
            for depth, entries in stats.items():
                for group, metrics in entries.items():
                    selected = {k: v for k, v in metrics.items() if k not in ("path", "length", "seed")}
                    rows.append(dict(panel=panel, arm=name, cohort=group, depth=int(depth), **selected))
    with (OUT / "metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["panel"] == "confirmation" and row["cohort"] == "fixed":
            print(
                row["arm"],
                row["depth"],
                *[
                    round(row[k], 4)
                    for k in ("unit", "layout", "hp_mae", "stars", "legal_f1", "spatial_rmse", "units_wrong")
                ],
            )


def plot():
    stats = json.loads((OUT / "confirmation/prefix.json").read_text())
    fig, ax = plt.subplots(figsize=(9.4, 4.95), dpi=180)
    fig.subplots_adjust(left=0.085, right=0.81, bottom=0.18, top=0.81)
    fig.text(
        0.028,
        0.918,
        "How long does the imagined board stay accurate?",
        size=17,
        weight="bold",
        color="#112f40",
    )
    fig.text(
        0.03,
        0.858,
        "Exact unit location, type and owner at each depth  ·  202 sequences across 62 fresh maps",
        size=10,
        color="#455b6a",
    )
    styles = [
        ("combined2", "Latent + board", "#00796b"),
        ("latent2", "Latent only", "#5a5cc0"),
        ("baseline", "One-step fit", "#bf502e"),
    ]
    for model, label, color in styles:
        y = [100 * r["endpoint"] / r["n"] for r in stats[model]]
        ax.plot(range(1, 11), y, lw=2.5, marker="o", ms=5, color=color)
        level = {"combined2": 30, "latent2": 43, "baseline": 2}[model]
        ax.annotate(
            f"{y[-1]:.1f}%   {label}",
            (10, y[-1]),
            (10.45, level),
            va="center",
            ha="left",
            color=color,
            size=9.5,
            weight="bold",
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1.1},
        )
    ax.set_xticks(range(1, 11))
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlim(0.85, 10.15)
    ax.set_ylim(-3, 103)
    ax.tick_params(length=0, pad=7, labelsize=9, colors="#455b6a")
    ax.grid(axis="y", color="#dae3e6", lw=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Consecutive actions from the same observation", size=10, labelpad=9, color="#112f40")
    fig.text(
        0.03,
        0.025,
        "The two recursive models received 800 updates each. HP and economic errors are scored separately.",
        size=8.5,
        color="#455b6a",
    )
    fig.savefig(OUT / "fidelity.png", bbox_inches="tight", pad_inches=0.2)


def archive():
    paths = [
        OUT / f"{k}.pt"
        for k in [
            "representation",
            "stars",
            "units",
            "city",
            "single",
            "legality",
            "latent",
            "combined",
            "latent2",
            "combined2",
        ]
    ]
    all_files = paths + [OUT / "metrics.csv", OUT / "fidelity.png", OUT / "anchors.json"]
    for folder in [OUT, OUT / "confirmation"]:
        all_files += list(folder.glob("*_metrics.json")) + list(folder.glob("*_counts.json"))
        all_files += [folder / f for f in ("prefix.json", "intervals.json", "split.json")]
        all_files += list(folder.glob("*.npz"))
    all_files += list(OUT.glob("*.jsonl"))
    metadata = {
        "source": "61f52cff",
        "files": {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in all_files},
    }
    (OUT / "manifest.json").write_text(json.dumps(metadata, indent=2))
    with ZipFile(OUT / "physics_bundle.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in all_files + [OUT / "manifest.json"]:
            archive.write(path, path.relative_to(ROOT))
        for path in [
            *ROOT.glob("recursive_*.py"),
            *ROOT.glob("world_pilot_*.py"),
            ROOT / "tests/test_recursive_physics.py",
        ]:
            archive.write(path, path.relative_to(ROOT))
        for path in [ROOT.parent / "docs/experiments/recursive_physics.md"]:
            if path.exists():
                archive.write(path, path.name)


if __name__ == "__main__":
    summarize()
    plot()
    archive()
