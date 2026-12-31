"""Verify complete 240-game records against the archived full-recursion games."""

import argparse
import json
from statistics import median

from long_executor import RUN


def compare(split, label, reference="base_full"):
    folder = RUN / split
    before, after = [json.loads((folder / f"{name}.json").read_bytes()) for name in (reference, label)]
    for key in ("base", "maps", "workers", "rank"):
        assert before[key] == after[key], key
    assert len(before["games"]) == len(after["games"]) == 240

    def search_config(data):
        return {"reference": False} | {
            k: v for k, v in data["config"].items() if k not in ("binary", "overlap")
        }

    assert search_config(before) == search_config(after)
    diffs = []
    for a, b in zip(before["games"], after["games"], strict=True):
        if a == b:
            continue
        if {k: v for k, v in a.items() if k != "traces"} != {k: v for k, v in b.items() if k != "traces"}:
            raise ValueError(f"{split} game summary differs on seed {a['seed']} seat {a['seat']}")
        changed = [{"before": x, "after": y} for x, y in zip(a["traces"], b["traces"], strict=True) if x != y]
        diffs.append({"seed": a["seed"], "seat": a["seat"], "plans": changed})
    stats = {}
    for section, exclude in (
        ("performance", ("prepare", "search", "apply", "refresh_seconds")),
        ("usage", ("seconds",)),
    ):
        for key, value in before[section].items():
            if key not in exclude and after[section][key] != value:
                stats[f"{section}.{key}"] = [value, after[section][key]]
    record = {
        "split": split,
        "games": 240,
        "identical": 240 - len(diffs),
        "plan_differences": diffs,
        "counter_differences": stats,
        "requests": after["usage"]["calls"],
        "prefixes": sum(after["usage"]["steps"].values()),
        "candidates": after["usage"]["candidates"],
    }
    for name, result in (("before", before), ("after", after)):
        record[name] = dict(
            loop=result["elapsed"],
            wall=result["wall"],
            rank=result["usage"]["seconds"],
            **{k: result["performance"][k] for k in ("prepare", "search", "apply")},
        )
    for name, tag in (("after", label), ("before", reference)):
        log = RUN / "perf" / f"{tag}_{split}.log"
        if not log.exists():
            log = RUN / "catalog" / log.name
        if not log.exists():
            log = RUN / "generator" / log.name
        if log.exists():
            for line in log.read_text().splitlines():
                if line.startswith("real "):
                    record[name]["command"] = float(line.split()[1])
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--reference", default="base_full")
    parser.add_argument("--trials", nargs="+", default=[])
    parser.add_argument("--report-differences", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["final", "verify", "repeat"])
    args = parser.parse_args()
    labels = [args.label, *args.trials]
    records = [dict(compare(split, tag, args.reference), label=tag) for tag in labels for split in args.splits]
    for row in records:
        print(row["label"], row["split"], row["identical"], "identical games")
        if row["plan_differences"] or row["counter_differences"]:
            print("differences", row["plan_differences"], row["counter_differences"])
        for arm in ("before", "after"):
            print(arm, {k: round(v, 3) for k, v in row[arm].items()})
    ratios = [median(row[key]["loop"] for row in records) for key in ("before", "after")]
    print("median speedup", round(ratios[0] / ratios[1], 3))
    folder = RUN / "perf"
    folder.mkdir(exist_ok=True)
    tag = "_".join(labels)
    (folder / f"{tag}_vs_{args.reference}.json").write_text(json.dumps(records, indent=2) + "\n")
    for split in (*args.splits, "all"):
        trials = [r["after"] for r in records if split == "all" or r["split"] == split]
        for metric in ("loop", "command", "rank"):
            times = [trial[metric] for trial in trials if metric in trial]
            if times:
                print(split, metric, "median", round(median(times), 3), "times", [round(t, 3) for t in times])
    if not args.report_differences and any(
        row["plan_differences"] or row["counter_differences"] for row in records
    ):
        raise SystemExit("different game records or search counts")


if __name__ == "__main__":
    main()
