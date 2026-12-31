"""Paired Might and serial timing panels for the dual-readout study."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from goal_executor import OUT, SPLITS
from goal_executor_report import audit, paired
from long_adaptive_arena import CONFIRM, matched_orders, settings
from long_executor import FROZEN_GENERATOR, RUN, stream
from long_fork_data import PLAY, SHARDS, STUDY, reserve
from long_school import SETS, weights
from long_seed_arena import GENERATOR, SUITE, check_games, config, digest, manifest
from long_seed_report import common_plans

ROOT = RUN / "dual"
BINARY = ROOT / "arena_pilot"
FRESH = {
    "dev1": (99001000, 72),
    "dev2": (99002000, 72),
    **{f"match{i}": (99002000 + 1000 * i, 120) for i in range(1, 7)},
    "speeddev": (99009000, 120),
}
TIMING = ("speeddev", "guard1", "guard2", "guard3")
PANELS = (*FRESH, "fixed", "guard1", "guard2", "guard3")
BUILTINS = {
    "base": {},
    "anchored": {"actor": str(STUDY / "anchored/policy")},
    "own": {"readout": str(STUDY / "c4/own/readout.pt")},
    "reply": {"readout": str(STUDY / "c2/reply/readout.pt")},
}


def reserve_seeds():
    reserve()
    used = {e["seed"] for e in manifest()}
    for base, n in (
        *SETS.values(),
        *SPLITS.values(),
        *SHARDS.values(),
        *PLAY.values(),
        *((s, 100) for s in CONFIRM.values()),
    ):
        used.update(range(base, base + n))
    for name, (base, n) in FRESH.items():
        seeds = set(range(base, base + n))
        if not seeds.isdisjoint(used):
            raise ValueError(f"overlapping seeds for {name}")
        used.update(seeds)
    SPLITS["dual_speeddev"] = FRESH["speeddev"]


def arms_config():
    file = ROOT / "arms.json"
    custom = json.loads(file.read_text()) if file.exists() else {}
    if not isinstance(custom, dict) or set(custom) & set(BUILTINS):
        raise ValueError("custom arms must be an object and cannot override builtins")
    all_arms = BUILTINS | custom
    for name, spec in all_arms.items():
        if not re.fullmatch(r"[A-Za-z0-9_+-]+", name) or not isinstance(spec, dict):
            raise ValueError("invalid arm name or definition")
        if set(spec) - {"actor", "readout", "cap"}:
            raise ValueError(f"unknown arm setting: {name}")
        for key in ("actor", "readout"):
            if key in spec and (
                not isinstance(spec[key], str) or not Path(spec[key]).is_absolute()
            ):
                raise ValueError(f"{name} {key} must be an absolute path")
        if "cap" in spec and (type(spec["cap"]) is not int or spec["cap"] < 10):
            raise ValueError(f"{name} cap must be an integer of at least 10")
    return all_arms


def paths(spec):
    return Path(spec.get("actor", OUT)), Path(spec.get("readout", RUN / "readout.pt"))


def seeds(panel):
    if panel == "fixed":
        return SUITE
    base, n = FRESH[panel]
    old = manifest()
    offset = (int(panel[5:]) - 1) % 3 if panel.startswith("match") else 0
    entries = [dict(old[(i + 20 * offset) % len(old)], seed=base + i) for i in range(n)]
    file = ROOT / panel / "seeds.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.exists():
        with file.open("x") as f:
            json.dump({"seeds": entries}, f, indent=2)
    if manifest(file) != entries:
        raise ValueError("seed manifest changed")
    return file


def identity(spec, panel, seed_file):
    actor, head = paths(spec)
    frozen = weights()
    if frozen[GENERATOR.name] != FROZEN_GENERATOR:
        raise ValueError("generator changed")
    split = FRESH.get(panel) if panel == "speeddev" else SPLITS.get(panel)
    budget_hash = (
        digest(Path(__file__).with_name("long_edge_budget.py"))
        if "cap" in spec
        else None
    )
    return dict(
        frozen,
        binary=digest(BINARY),
        maps=digest(seed_file) if seed_file else None,
        policy=digest(actor / "actor.f32"),
        readout=digest(head),
        cap=spec.get("cap"),
        executor=digest(Path(__file__).with_name("long_executor.py")),
        scorer=digest(Path(__file__).with_name("long_spatial.py")),
        edge_budget=budget_hash,
        split=list(split) if split else None,
    )


def configuration(panel, actor):
    cfg = settings("base", panel) if panel in TIMING else config("latent", "might")
    return dict(cfg, directory=str(actor))


def validate(data, panel, spec, seed_file):
    actor, _ = paths(spec)
    if data["sha256"] != identity(spec, panel, seed_file) or data[
        "config"
    ] != configuration(panel, actor):
        raise ValueError("wrong weights or settings")
    games = data["games"]
    if "cap" in spec and data["usage"].get("budget", {}).get("cap") != spec["cap"]:
        raise ValueError("wrong edge budget")
    if panel in TIMING:
        base, n = FRESH[panel] if panel == "speeddev" else SPLITS[panel]
        if (
            data["base"] != base
            or [(g["seed"], g["seat"]) for g in games]
            != [(s, p) for s in range(base, base + n) for p in (1, 2)]
            or any(
                g["game_mode"] != 2
                or g["goal_bound_opponent"]
                or g["opponent"] != "strategist"
                or not g["terminal"]
                for g in games
            )
        ):
            raise ValueError("wrong timing games")
        if data["usage"]["device"] != "mps" or data["usage"]["source"] != "long1":
            raise ValueError("wrong inference backend")
        split = "dual_speeddev" if panel == "speeddev" else panel
        audit_args = {"split": split}
    else:
        entries = manifest(seed_file)
        check_games(data, entries, "latent", "might")
        audit_args = {"seeds": [e["seed"] for e in entries]}
    data["stats"] = {
        k: np.sum([g["metrics"][k] for g in games], axis=0).tolist()
        for k in ("orders", "met")
    }
    maps, stats = audit(data, **audit_args)
    used = [t["used"] for g in games for t in g["traces"]]
    if len(used) != data["performance"]["roots"] or any(x > 3 for x in used):
        raise ValueError("inconsistent traces")
    wins = (
        np.array([g["results"][g["seat"] - 1] == 1 for g in games], dtype=int)
        .reshape(-1, 2)
        .sum(1)
    )
    blocks = np.column_stack([wins, np.full(len(wins), 2), maps[:, :2], maps[:, -2:]])
    row = {
        k: stats[k]
        for k in ("wdl", "elapsed", "held_lost", "counts", "rates", "suffix_legal")
    }
    row.update(
        panel=panel,
        wall=data["wall"],
        sha=data["sha256"],
        searches=len(used),
        moves=sum(g["metrics"]["actions"] for g in games),
        forecast_edges=sum(data["usage"]["steps"].values()),
        scored_roots=data["usage"]["roots"],
        scorer_seconds=data["usage"]["seconds"],
    )
    return row, blocks


def run(panel, arm, spec, report_only=False):
    seed_file = None if panel in TIMING else seeds(panel)
    actor, head = paths(spec)
    target = ROOT / panel / f"{arm}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        data = json.loads(target.read_bytes())
    elif report_only:
        raise FileNotFoundError(target)
    else:
        cfg = configuration(panel, actor)
        n = (
            (FRESH[panel] if panel == "speeddev" else SPLITS[panel])[1]
            if panel in TIMING
            else len(manifest(seed_file))
        )
        kwargs = {"readout": head, "binary": BINARY}
        if "cap" in spec:
            kwargs["edge_cap"] = spec["cap"]
        if seed_file is not None:
            kwargs["seed_file"] = seed_file
        split = (
            ("dual_speeddev" if panel == "speeddev" else panel)
            if panel in TIMING
            else None
        )
        hashes = identity(spec, panel, seed_file)
        start = perf_counter()
        data = stream(split, cfg, n, "full", **kwargs)
        data.update(sha256=hashes, wall=perf_counter() - start)
        validate(data, panel, spec, seed_file)
        with target.open("x") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
    row, blocks = validate(data, panel, spec, seed_file)
    print(panel, arm, "loop", row.get("elapsed"), "wall", row.get("wall"), flush=True)
    return data, row, blocks


def report(panels, names, definitions, report_only=False):
    if (
        "base" not in names
        or len(set(names)) != len(names)
        or any(a not in definitions for a in names)
    ):
        raise ValueError("need distinct known arms including base")
    if len(set(panels)) != len(panels):
        raise ValueError("duplicate panels")
    if len(panels) > 1 and not (
        all(p.startswith("match") for p in panels)
        or all(p in ("guard1", "guard2", "guard3") for p in panels)
    ):
        raise ValueError("pool distinct panels of one benchmark only")
    rows = {a: [] for a in names}
    blocks = {a: [] for a in names}
    records = []
    for i, panel in enumerate(panels):
        loaded = {}
        for arm in names[i % len(names) :] + names[: i % len(names)]:
            loaded[arm] = run(panel, arm, definitions[arm], report_only)
        baseline = loaded["base"][0]["games"]
        for arm in names:
            data, row, block = loaded[arm]
            row["common"] = common_plans(baseline, data["games"])
            row["matched_orders"] = matched_orders(baseline, data["games"])
            rows[arm].append(row)
            blocks[arm].append(block)
            for g in data["games"]:
                records.append(
                    [
                        panel,
                        g["seed"],
                        g["seat"],
                        arm,
                        g["results"][g["seat"] - 1],
                        sum(g["metrics"]["required_by_count"][1:]),
                        sum(g["metrics"]["all_required_met_by_count"][1:]),
                        g["metrics"]["actions"],
                        len(g["traces"]),
                    ]
                )
    ref = np.concatenate(blocks["base"])
    summary = {}
    for arm in names:
        maps = np.concatenate(blocks[arm])
        runs = rows[arm]
        summary[arm] = {
            "wdl": np.sum([r["wdl"] for r in runs], axis=0).tolist(),
            "win_goal_score": (maps.sum(0)[::2] / maps.sum(0)[1::2]).tolist(),
            "paired_vs_base": paired(maps, ref),
            "median_loop": median(r["elapsed"] for r in runs),
            "median_wall": median(r["wall"] for r in runs),
            "runs": runs,
        }
        for comparison in ("anchored", "own"):
            if comparison in blocks:
                summary[arm]["paired_vs_" + comparison] = paired(
                    maps, np.concatenate(blocks[comparison])
                )
    prefix = ROOT / ("-".join(panels) + "__" + "-".join(names))
    prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with prefix.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "panel",
                "seed",
                "seat",
                "arm",
                "result",
                "eligible_turns",
                "all_new_orders_met",
                "own_actions",
                "searches",
            ]
        )
        writer.writerows(sorted(records))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panels", nargs="+", choices=PANELS)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    reserve_seeds()
    result = report(args.panels, args.arms, arms_config(), args.report)
    for arm, row in result.items():
        print(arm, row["wdl"], row["win_goal_score"], row["paired_vs_base"], flush=True)


if __name__ == "__main__":
    main()
