"""Visualize quality at fixed roots and score differences on paired maps."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from recursive_search import SEARCH


def draw(folder):
    full = json.loads((folder / "summary.json").read_text())
    sweep = json.loads((folder / "horizons/metrics.json").read_text())["five"]
    navy, blue, teal, orange, muted = "#172e41", "#3754bd", "#007664", "#aa531f", "#476173"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.25), dpi=160)
    fig.subplots_adjust(left=0.069, right=0.96, top=0.712, bottom=0.22, wspace=0.75)
    fig.text(0.028, 0.905, "Does a longer search improve the first attack?", color=navy, weight="bold", size=18)
    n = full["outcomes"]["raw"]["count"]
    fig.text(
        0.03,
        0.833,
        f"{sweep['n']:,} positions with a five-attack option    /    {n // 2} fresh maps    /    Both seats against Strategist",
        color=muted,
        size=11,
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor=navy, labelsize=10)
        ax.set_axisbelow(True)
    a.set_title(
        "Best first attack by the five-step engine score",
        loc="left",
        color=navy,
        size=11,
        weight="bold",
        pad=12,
    )
    a.grid(axis="y", color="#dce6ee")
    a.set(ylim=(0.35, 1.04), xlim=(0.95, 5.8), xticks=range(1, 6), yticks=[0.4, 0.6, 0.8, 1])
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_xlabel("Maximum attacks considered", color=muted, labelpad=10)
    for arm, color, label, marker in (
        ("engine", orange, "Rust engine", "s"),
        ("local", teal, "Combat model", "^"),
        ("raw", blue, "Full latent model", "o"),
    ):
        y = [r["optimal"] for r in sweep[arm]]
        a.plot(range(1, 6), y, color=color, marker=marker, ms=6, lw=2, label=label)
        a.text(
            5.14,
            y[-1] + (0.012 if arm == "engine" else -0.014 if arm == "local" else 0),
            f"{y[-1]:.1%}",
            va="center",
            color=color,
            size=10,
            weight="bold",
        )
    a.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.055, -0.435),
        ncol=3,
        fontsize=9,
        columnspacing=1.1,
        handlelength=1.7,
    )
    b.set_title(
        "Game score difference in percentage points", loc="left", color=navy, size=11, weight="bold", pad=12
    )
    b.axvline(0, color="#96a9b5", lw=1, ls="--")
    b.grid(axis="x", color="#e8eef3")
    pairs = [
        ("raw-engine", "Latent vs engine", blue),
        ("raw-raw1", "Latent vs 1 attack", blue),
        ("local-local1", "Combat vs 1 attack", teal),
        ("engine-greedy", "Engine vs 1 attack", orange),
    ]
    b.set(
        ylim=(-0.55, 3.55),
        xlim=(-2.2, 3.1),
        xticks=range(-2, 4),
        yticks=[3, 2, 1, 0],
        yticklabels=[x[1] for x in pairs],
    )
    for i, (pair, _, color) in enumerate(pairs):
        c = full["contrasts"][pair]
        x, lo, hi = [100 * c[k] for k in ("diff", "lo", "hi")]
        b.errorbar(x, 3 - i, xerr=[[x - lo], [hi - x]], color=color, fmt="o", ms=6, lw=2, capsize=4)
        b.text(x, 3 - i + 0.26, f"{x:+.2f}", ha="center", va="bottom", color=color, size=9.5, weight="bold")
    b.set_xlabel("95% paired intervals by map", color=muted, labelpad=10)
    fig.text(0.595, 0.041, "All game comparisons include both seats and all turns.", size=9, color=muted)
    fig.savefig(folder / "search.png")
    plt.close(fig)


if __name__ == "__main__":
    draw(SEARCH / sys.argv[1])
