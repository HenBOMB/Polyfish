"""Evaluate commitment rules without changing production or the original fixed arena."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from goal_executor import ROOT, SPLITS
from goal_executor_report import audit, grade_row, paired, turns
from long_executor import FROZEN_GENERATOR, RUN, stream
from long_school import DATA, SETS, weights
from long_seed_arena import (
    ARENA,
    GENERATOR,
    SUITE,
    check_games,
    config,
    digest,
    manifest,
)
from long_seed_report import common_plans

OUT = RUN / "adaptive"
ARMS = ("base", "single", "consensus", "energy", "student", "consensus_fast")
CONFIRM = {"confirm1": 98703000, "confirm2": 98704000, "confirm3": 98705000}
PANELS = ("might", *CONFIRM, "guard1", "guard2", "guard3", "guard4", "guard5", "pilot")


def confirmation(panel):
    original = manifest()
    if len(original) != 100:
        raise ValueError("confirmation needs the original 100 ordered pairings")
    seeds = set(range(CONFIRM[panel], CONFIRM[panel] + len(original)))
    if seeds.intersection(e["seed"] for e in original) or any(
        not seeds.isdisjoint(range(base, base + n))
        for base, n in (*SETS.values(), *SPLITS.values())
    ):
        raise ValueError("overlapping validation and development seeds")
    return [dict(e, seed=seed) for seed, e in zip(sorted(seeds), original, strict=True)]


def suite_for(panel):
    if panel == "might":
        return SUITE
    if panel not in CONFIRM:
        return None
    target = OUT / panel / "seeds.json"
    entries = confirmation(panel)
    if not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("x") as f:
            json.dump({"seeds": entries}, f, indent=2)
    if manifest(target) != entries:
        raise ValueError("confirmation file changed")
    return target


def settings(arm, panel):
    full = panel == "might" or panel in CONFIRM
    cfg = config("latent", "might" if full else "domination")
    cfg["full_strategist"] = full
    if arm in ("consensus", "energy", "consensus_fast"):
        cfg.update(adaptive=arm, burst=5)
        if arm == "energy":
            cfg["energy_margin"] = 0.05
    elif arm == "single":
        cfg.update(burst=1)
    elif arm == "student":
        cfg.update(directory=str(DATA / "student"))
    elif arm != "base":
        raise ValueError(arm)
    return cfg


def validate(data, arm, panel):
    assert data["config"] == settings(arm, panel)
    assert data["usage"]["device"] == "mps" and data["usage"]["source"] == "long1"
    data["stats"] = {
        k: np.sum([game["metrics"][k] for game in data["games"]], axis=0).tolist()
        for k in ("orders", "met")
    }
    if panel == "might" or panel in CONFIRM:
        path = suite_for(panel)
        entries = manifest(path)
        if panel in CONFIRM and digest(path) != data["map_sha256"]:
            raise ValueError("confirmation manifest digest changed")
        check_games(data, entries, "latent", "might")
        maps, stats = audit(data, seeds=[e["seed"] for e in entries])
    else:
        assert all(
            g["game_mode"] == 2
            and not g["goal_bound_opponent"]
            and g["opponent"] == "strategist"
            for g in data["games"]
        )
        maps, stats = audit(data, split=panel)
    perf = data["performance"]
    used = [t["used"] for g in data["games"] for t in g["traces"]]
    assert max(used) <= data["config"]["burst"] and len(used) == perf["roots"]
    row = {k: stats[k] for k in ("wdl", "elapsed", "games_s", "own_actions_s")}
    row.update(
        required=stats["counts"][:2],
        adherence=stats["rates"][0],
        held_lost=stats["held_lost"],
        misses=stats["misses"],
        suffix_legal=stats["suffix_legal"],
        scored_roots=data["usage"]["roots"],
        rank_seconds=data["usage"]["seconds"],
        actor_sha256=data["sha256"]["active_actor"],
        map_sha256=data.get("map_sha256"),
        searches=len(used),
        actions=sum(used),
        forecast_steps=sum(data["usage"]["steps"].values()),
        commits=np.bincount(used, minlength=6).tolist()[1:6],
        wall=data["wall"],
    )
    if "adaptive" in data["config"]:
        gate = perf["adaptive"]
        assert (
            gate["splits"]
            == gate["confident"] + gate["stopped"]
            == gate["corrected_splits"] + gate["compact_splits"]
        )
        assert not arm.startswith("consensus") or gate["confident"] == 0
        assert gate["single"] + gate["agreed"] + gate["confident"] == sum(
            perf["attempts"][1:]
        )
        row["gate"] = gate
    else:
        assert "adaptive" not in perf
    wins = (
        np.array([g["results"][g["seat"] - 1] == 1 for g in data["games"]], dtype=int)
        .reshape(-1, 2)
        .sum(1)
    )
    return row, np.column_stack(
        [wins, np.full(len(wins), 2), maps[:, :2], maps[:, -2:]]
    )


def run(arm, panel, folder_root=OUT):
    cfg = settings(arm, panel)
    folder = folder_root / panel
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / f"{arm}.json"
    if target.exists():
        raise FileExistsError(target)
    seed_file = suite_for(panel)
    fixed = seed_file is not None
    sha = weights()
    assert sha[GENERATOR.name] == FROZEN_GENERATOR
    sha.update(
        binary=digest(ROOT / "target/release/world_pilot"),
        suite=digest(SUITE),
        active_actor=digest(Path(cfg["directory"]) / "actor.f32"),
    )
    for module in ("long_executor.py", "long_spatial.py", "recursive_local.py"):
        sha[module] = digest(ROOT / module)
    n = len(manifest(seed_file)) if fixed else SPLITS[panel][1]
    start = perf_counter()
    data = stream(None if fixed else panel, cfg, n, "full", seed_file=seed_file)
    data.update(sha256=sha, wall=perf_counter() - start)
    if seed_file:
        data["map_sha256"] = digest(seed_file)
    row, _ = validate(data, arm, panel)
    with target.open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
    print(panel, arm, row, flush=True)


def actor_check(arm, hashes, actors):
    active = hashes["active_actor"]
    if (active == hashes["actor.f32"]) != (arm != "student"):
        raise ValueError(f"unexpected actor for {arm}")
    if actors.setdefault(arm, active) != active:
        raise ValueError(f"mixed actor versions for {arm}")


def parity(data, arm, panel):
    if panel == "might" and arm in ("base", "single"):
        old = "might/latent.json" if arm == "base" else "branches/single.json"
        path = ARENA / old
    elif panel.startswith("guard") and arm == "base":
        path = RUN / panel / "bmguard.json"
    else:
        return None
    if not path.exists():
        return None
    reference = json.loads(path.read_bytes())
    same = sum(
        a["seed"] == b["seed"]
        and a["seat"] == b["seat"]
        and all(a[k] == b[k] for k in ("results", "traces", "turn_details"))
        for a, b in zip(data["games"], reference["games"], strict=True)
    )
    return {
        "reference": str(path.relative_to(RUN)),
        "identical": same,
        "total": len(data["games"]),
    }


def matched_orders(base, variant):
    # Compare only the first differing whole turn on each game history.
    counts = {"eligible": 0, "gained": 0, "lost": 0}
    for a, b in zip(base, variant, strict=True):
        for (u, moves), (v, other) in zip(turns(a), turns(b)):
            if moves == other:
                continue
            if (u["orders"], u["initially_met"]) != (v["orders"], v["initially_met"]):
                raise ValueError("unmatched initial goals")
            before, after = grade_row(u), grade_row(v)
            counts["eligible"] += int(before[1])
            counts["gained"] += int(after[0] > before[0])
            counts["lost"] += int(after[0] < before[0])
            break
    return counts


def replay_check(reference, data):
    same_games = same_records = 0
    for earlier, later in zip(reference["games"], data["games"], strict=True):
        if (earlier["seed"], earlier["seat"]) != (later["seed"], later["seat"]):
            raise ValueError("unmatched repeat")
        same_records += int(earlier == later)
        same_games += int(
            earlier["results"] == later["results"]
            and earlier["outcome"] == later["outcome"]
            and list(turns(earlier)) == list(turns(later))
        )
    return {
        "games": len(data["games"]),
        "same_play": same_games,
        "same_records": same_records,
        "previous_seconds": reference["elapsed"],
        "previous_steps": sum(reference["usage"]["steps"].values()),
    }


def paired_rows(panel, arm, games):
    path = suite_for(panel)
    entries = {e["seed"]: e for e in manifest(path)} if path else {}
    for g in games:
        seat = g["seat"]
        pair = entries.get(g["seed"], {})
        yield {
            "panel": panel,
            "seed": g["seed"],
            "seat": seat,
            "tribe": pair.get(f"tribe{seat}"),
            "opponent_tribe": pair.get(f"tribe{3 - seat}"),
            "arm": arm,
            "result": {1: "W", 0: "D", -1: "L"}[g["results"][seat - 1]],
            "own_turns": g["metrics"]["turns"],
            "eligible_turns": sum(g["metrics"]["required_by_count"][1:]),
            "all_new_orders_met": sum(g["metrics"]["all_required_met_by_count"][1:]),
            "own_actions": g["metrics"]["actions"],
            "searches": len(g["traces"]),
        }


def report(panels, arms, folder_root=OUT):
    if "base" not in arms or len(set(arms)) != len(arms):
        raise ValueError("need distinct arms including base")
    comparable = all(p.startswith("guard") for p in panels) or all(
        p in CONFIRM for p in panels
    )
    if (len(panels) > 1 and not comparable) or len(set(panels)) != len(panels):
        raise ValueError("pool distinct splits of one benchmark only")
    rows = {a: [] for a in arms}
    by_map = {a: [] for a in arms}
    hashes = None
    actors = {}
    records = []
    for panel in panels:
        baseline = json.loads((folder_root / panel / "base.json").read_bytes())
        for arm in arms:
            data = json.loads((folder_root / panel / f"{arm}.json").read_bytes())
            actor_check(arm, data["sha256"], actors)
            unique = {k: v for k, v in data["sha256"].items() if k != "active_actor"}
            if hashes is None:
                hashes = unique
            if hashes != unique:
                raise ValueError("mismatched model or build")
            row, maps = validate(data, arm, panel)
            records.extend(paired_rows(panel, arm, data["games"]))
            row["matched"] = common_plans(baseline["games"], data["games"])
            row["matched_orders"] = matched_orders(baseline["games"], data["games"])
            row["parity"] = parity(data, arm, panel)
            if folder_root != OUT:
                original = "consensus" if arm == "consensus_fast" else arm
                reference = json.loads((OUT / panel / f"{original}.json").read_bytes())
                if any(
                    data["sha256"][k] != v
                    for k, v in reference["sha256"].items()
                    if k != "binary" and not k.endswith(".py")
                ):
                    raise ValueError("model or seed file changed for speed check")
                row["repeat"] = replay_check(reference, data)
            rows[arm].append(row)
            by_map[arm].append(maps)
    ref = np.concatenate(by_map["base"])
    summary = {}
    for arm in arms:
        results = rows[arm]
        maps = np.concatenate(by_map[arm])
        means = maps.sum(0)[::2] / maps.sum(0)[1::2]
        summary[arm] = {
            "wdl": np.sum([r["wdl"] for r in results], axis=0).tolist(),
            "win_goal_score": means.tolist(),
            "paired_vs_base": paired(maps, ref),
            "median_loop": median(r["elapsed"] for r in results),
            "under_14": sum(r["elapsed"] < 14 for r in results),
            "median_wall": median(r["wall"] for r in results),
            "roots": sum(r["searches"] for r in results),
            "actions": sum(r["actions"] for r in results),
            "runs": results,
        }
        print(
            arm,
            summary[arm]["wdl"],
            means,
            summary[arm]["median_loop"],
            summary[arm]["paired_vs_base"],
        )
    path = folder_root / ("_".join(panels) + "_summary.json")
    path.write_text(
        json.dumps(
            {"panels": panels, "sha": hashes, "actor_sha": actors, "arms": summary},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    with (folder_root / ("_".join(panels) + "_games.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(
            sorted(records, key=lambda x: (x["panel"], x["seed"], x["seat"]))
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panels", nargs="+", choices=PANELS)
    p.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    p.add_argument("--report", action="store_true")
    p.add_argument("--speed-check", action="store_true")
    args = p.parse_args()
    root = OUT / "optimized" if args.speed_check else OUT
    if args.report:
        report(args.panels, args.arms, root)
    else:
        for i, panel in enumerate(args.panels):
            offset = i % len(args.arms)
            for arm in args.arms[offset:] + args.arms[:offset]:
                run(arm, panel, root)
