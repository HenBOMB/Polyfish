"""Plot three matched trajectories on the same long held-out replay sequences."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from recursive_hour_data import RUN


def draw(folder, name, path):
    report = json.loads((RUN / folder / "evaluation.json").read_text())
    old, new = report["combined2"], report[name]
    n = new["fixed10"]["n"]
    maps = new["fixed10"]["maps"]
    floor = max(0, 5*int(min(old[f"fixed{i}"]["clean"] for i in range(1,11)) * 20)-5)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.1), dpi=165, sharey=True)
    fig.subplots_adjust(left=.068, right=.965, bottom=.22, top=.71, wspace=.10)
    navy, blue, teal, gray = "#142B40", "#4D59B6", "#007B67", "#A3532B"
    fig.text(.028, .91, "How well do unit predictions survive repeated actions?", weight="bold", size=18, color=navy)
    fig.text(.03, .835, f"Same {n} sequences across {maps} held-out maps at every depth   /   Fog enabled   /   Supplied legal actions",
             size=10.5, color="#385164")
    for ax, title, key in zip(axes, ["Exact at that action", "Exact at every action so far"], ["unit", "clean"]):
        ax.set_title(title, fontsize=12, color=navy, weight="bold", loc="left", pad=10)
        for series, field, color, label in [
            (old, key, gray, "Previous model with unit memory"),
            (new, "raw_"+key, blue, "New latent readout"),
            (new, key, teal, "New structured forecast"),
        ]:
            y = [series[f"fixed{i}"][field] * 100 for i in range(1,11)]
            ax.plot(range(1,11), y, marker="o" if color != teal else "s", label=label, color=color,
                    ms=4.5, lw=2.2, markeredgecolor="white", markeredgewidth=.55)
        ax.set_xticks(range(1,11))
        ax.set_ylim(floor,101)
        ax.set_xlim(.8,10.2)
        ax.set_yticks(range(floor,101,5))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6EC", lw=.85)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.tick_params(length=0, pad=5, colors="#465F73")
        ax.set_xlabel("Consecutive actions", color=navy, labelpad=5)
        for edge in ax.spines.values():
            edge.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.50,.055), frameon=False,
               labelcolor=navy, fontsize=10)
    fig.text(.028,.018,"Exact requires matching type and owner on every visible tile, including empty tiles. HP is scored separately.",
             size=9, color="#445B70")
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    draw(sys.argv[1], sys.argv[2], RUN / sys.argv[3])
