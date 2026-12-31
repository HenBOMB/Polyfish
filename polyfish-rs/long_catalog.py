"""Audit legal action turnover and compare matched full-recursion experiments."""

import argparse
import gzip
import json
from collections import Counter
from statistics import median

from long_executor import FROZEN_GENERATOR, RUN, SPLITS
from long_pruning import KINDS
from long_report import compare
from recursive_data import OUT
from world_pilot_common import parse_json

FOLDER = RUN / "catalog"


def turnover(source=OUT):
    counts = Counter()
    types = Counter()
    after = Counter()
    seeds = json.loads((source / "split.json").read_text())["test"]
    for seed in seeds:
        with gzip.open(source / "frames" / f"{seed}.jsonl.gz", "rb") as stream:
            for raw in stream:
                row = parse_json(raw)
                if row["type"] == "result":
                    break
                assert row["seed"] == seed and row["factual"]
                plies = row["turn"]["plies"]
                legal = [[tuple(c) for c in p["legal"]] for p in plies]
                actions = [codes[p["chosen"]] for codes, p in zip(legal, plies, strict=True)]
                assert not any(c[0] == 10 for c in actions[:-1])
                if not actions or actions[-1][0] != 10:
                    counts["terminal_or_partial"] += 1
                    continue
                counts["turns"] += 1
                root = set(legal[0])
                dynamic = False
                changed = False
                for i, code in enumerate(actions[:-1]):
                    counts["actions"] += 1
                    if code not in root:
                        dynamic = True
                        counts["new_actions"] += 1
                        types[KINDS[code[0]]] += 1
                    added = set(legal[i + 1]) - set(legal[i])
                    if any(c[0] != 10 for c in added):
                        changed = True
                        after[KINDS[code[0]]] += 1
                counts["turns_playing_new"] += int(dynamic)
                counts["turns_adding_options"] += int(changed)
    return {"maps": len(seeds), "counts": counts, "played_new": types, "new_options_after": after}


def paired(splits, control, variant):
    timings = {}
    seeds = set()
    for training in ("continuation", "check"):
        manifest = json.loads((RUN.parent / training / "manifest.json").read_text())
        seeds.update(g["seed"] for g in manifest["games"])
    for split in splits:
        start, n = SPLITS[split]
        block = set(range(start, start + n))
        if not block.isdisjoint(seeds):
            raise ValueError(f"duplicate map block {split}")
        seeds.update(block)
    model = None
    for split in splits:
        a, b = [json.loads((RUN / split / f"{name}.json").read_bytes()) for name in (control, variant)]
        assert a["rank"] == b["rank"] == "full"
        assert a["workers"] == b["workers"] == 8
        exclude = {
            "combat_vacancies",
            "refresh",
            "diverse",
            "open_margin",
            "envelope",
            "generator",
            "transitions",
            "reach",
            "overlap",
            "pruning",
        }
        assert {k: v for k, v in a["config"].items() if k not in exclude} == {
            k: v for k, v in b["config"].items() if k not in exclude
        }
        if b["config"].get("pruning"):
            assert a["generator_sha256"] == b["generator_sha256"] == FROZEN_GENERATOR
            for key in (
                "generator",
                "envelope",
                "transitions",
                "overlap",
                "reach",
                "refresh",
                "combat_vacancies",
                "diverse",
                "open_margin",
            ):
                assert a["config"].get(key) == b["config"].get(key), key
            if a["config"].get("pruning"):
                assert b["config"]["pruning"] == (a["config"]["pruning"] | {"after_goals": True})
            if timings:
                first = next(iter(timings.values()))
                assert a["config"].get("pruning") == first["control_pruning"]
                assert b["config"]["pruning"] == first["switches"]["pruning"]
        perf = b["performance"]
        if b["config"].get("generator"):
            generator = b["config"]["generator"]
            if model is not None and generator != model:
                raise ValueError("generator changed across splits")
            model = generator
            if not b["config"].get("refresh"):
                assert not any(perf[k] for k in ("expanded", "appended", "refresh_seconds"))
            assert not any(b["config"].get(k) for k in ("diverse", "open_margin", "teach"))
        timings[split] = {k: perf[k] for k in ("expanded", "appended", "refresh_seconds", "roots")}
        timings[split]["loop"] = [d["elapsed"] for d in (a, b)]
        timings[split]["control_pruning"] = a["config"].get("pruning")
        for arm, field in ((variant, "command"), (control, "control_command")):
            log = RUN / "generator" / f"{arm}_{split}.log"
            if not log.exists():
                log = RUN / "beam" / log.name
            if log.exists():
                elapsed = [
                    float(row.split()[1]) for row in log.read_text().splitlines() if row.startswith("real ")
                ]
                if len(elapsed) == 1:
                    timings[split][field] = elapsed[0]
        timings[split]["switches"] = {k: b["config"].get(k) for k in sorted(exclude)}
    report = compare(splits, (control, variant), ((variant, control),))
    report["refresh"] = timings
    for name, field in ((control, "control_command"), (variant, "command")):
        values = [time[field] for time in timings.values() if field in time]
        if len(values) == len(splits):
            report["arms"][name]["command_seconds"] = median(values)
        report["arms"][name]["loops_under_14"] = sum(
            run["elapsed"] < 14 for run in report["arms"][name]["runs"].values()
        )
    print(timings)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant")
    p.add_argument("--control", default="fast")
    p.add_argument("--splits", nargs="+", default=["final", "verify", "repeat"])
    args = p.parse_args()
    FOLDER.mkdir(exist_ok=True)
    if args.variant:
        name = "_".join((args.variant, "vs", args.control, *args.splits))
        result = paired(args.splits, args.control, args.variant)
    else:
        name = "turnover"
        result = turnover()
        print(result)
    (FOLDER / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
