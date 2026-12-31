"""Direct, paired differences between the frozen arms, split by evaluation suite."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from long_budget_turns import summarize
from long_dual_arena import ROOT
from long_dual_audit import expected
from long_school import digest


def integer(value):
    x = float(value)
    if not x.is_integer():
        raise ValueError("non-integral grade")
    return int(x)


def counts(path, panels, names):
    key = [(panel, seed, side) for panel in panels for seed, side in expected(panel)]
    if len(set(key)) != len(key) or len({s for _, s, _ in key}) * 2 != len(key):
        raise ValueError("duplicate or unpaired games")
    records = {name: {} for name in names}
    with path.open() as f:
        for record in csv.DictReader(f):
            uid = record["panel"], int(record["seed"]), int(record["seat"])
            data = records[record["arm"]]
            if uid in data:
                raise ValueError("repeated game")
            win, num, den = (
                integer(record[k])
                for k in ("result", "all_new_orders_met", "eligible_turns")
            )
            if not (0 <= num <= den and win in (-1, 0, 1)):
                raise ValueError("invalid gameplay grade")
            data[uid] = [win == 1, 1, num, den]
    if any(set(data) != set(key) for data in records.values()):
        raise ValueError("missing or unexpected outcomes")
    return {
        name: np.asarray([data[uid] for uid in key], dtype=np.float64)
        .reshape(-1, 2, 4)
        .sum(axis=1)
        for name, data in records.items()
    }


def rates(totals):
    return totals[..., ::2] / totals[..., 1::2]


def differences(samples, reference):
    x = samples - reference
    return {
        "delta": x[0].tolist(),
        "ci95": np.quantile(x[1:], [0.025, 0.975], axis=0).T.tolist(),
    }


def timing(panels, arm, runs):
    totals = {}
    for panel, row in zip(panels, runs, strict=True):
        data = json.loads((ROOT / panel / (arm + ".json")).read_bytes())
        if data["sha256"] != row["sha"] or data["elapsed"] != row["elapsed"]:
            raise ValueError("saved run differs from report")
        perf = data["performance"]
        values = {k: perf[k] for k in ("batches", "prepare", "search", "apply")}
        values.update(scorer=data["usage"]["seconds"], calls=data["usage"]["calls"])
        for key, value in values.items():
            totals[key] = totals.get(key, 0) + value
    return totals


def compare(panels, names, selection):
    stem = ROOT / ("-".join(panels) + "__" + "-".join(names))
    results = json.loads(stem.with_suffix(".json").read_bytes())
    totals = counts(stem.with_suffix(".csv"), panels, names)
    if set(results) != set(names):
        raise ValueError("wrong reporting arms")
    n = len(totals["base"])
    ids = np.random.default_rng(832).integers(n, size=(10000, n))
    samples, work, rows = {}, {}, {}
    for name in names:
        arm = results[name]
        for panel, row in zip(panels, arm["runs"], strict=True):
            if panel != row["panel"]:
                raise ValueError("panel order changed")
            frozen = selection["identities"][name]
            if any(
                row["sha"][k] != v
                for k, v in frozen.items()
                if k not in ("maps", "split")
            ):
                raise ValueError("post-selection change")
            if (
                panel.startswith("match")
                and row["sha"]["maps"] != selection["fixture_hashes"][panel]
            ):
                raise ValueError("different seeds")
        summary = summarize(name, panels)
        work[name] = summary["forecast_edges"]
        if work[name] != sum(q["forecast_edges"] for q in arm["runs"]):
            raise ValueError("inconsistent compute count")
        data = totals[name]
        samples[name] = rates(np.vstack((data.sum(0), data[ids].sum(axis=1))))
        np.testing.assert_allclose(samples[name][0], arm["win_goal_score"][:2])
        if (summary["eligible"], summary["incomplete"]) != (
            int(data[:, 3].sum()),
            int((data[:, 3] - data[:, 2]).sum()),
        ):
            raise ValueError("bad whole-turn completion")
        rows[name] = {
            "wdl": arm["wdl"],
            "rates": arm["win_goal_score"][:2],
            "per_panel": [r["wdl"][0] for r in arm["runs"]],
            "loop": [r["elapsed"] for r in arm["runs"]],
            "median": arm["median_loop"],
            "wall": arm["median_wall"],
            "searches": sum(r["searches"] for r in arm["runs"]),
            "protected_lost": sum(r["held_lost"][1] for r in arm["runs"]),
            "matched": {
                k: sum(r["matched_orders"][k] for r in arm["runs"])
                for k in ("eligible", "lost", "gained")
            },
            "turns": summary,
            "timing": timing(panels, name, arm["runs"]),
        }
    for arm, row in rows.items():
        row["vs"] = {
            k: {
                **differences(samples[arm], samples[k]),
                "edge_fraction": work[arm] / work[k] - 1,
            }
            for k in names
        }
        np.testing.assert_allclose(
            row["vs"]["base"]["ci95"], results[arm]["paired_vs_base"]["ci"][:2]
        )
    return {
        "panels": panels,
        "maps": n,
        "arms": rows,
        "results": stem.name,
        "sources": {
            suffix: digest(stem.with_suffix(suffix)) for suffix in (".csv", ".json")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panels", nargs="+")
    p.add_argument("--arms", nargs="+")
    p.add_argument("--output", type=Path, required=True)
    opt = p.parse_args()
    selection = json.loads((ROOT / "selection.json").read_bytes())
    arms = opt.arms or selection["selection"]["arms"]
    data = compare(opt.panels, arms, selection)
    with opt.output.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    for arm, row in data["arms"].items():
        print(arm, row["wdl"], row["rates"], row["turns"]["forecast_edges"])
