"""Matched live Might games, identical search except for the indicated row or value head."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from goal_executor import OUT
from goal_executor_report import audit, paired
from long_adaptive_arena import matched_orders
from long_executor import FROZEN_GENERATOR, RUN, stream
from long_fork_data import PLAY, STUDY, reserve
from long_school import BINARY, DATA, weights
from long_seed_arena import GENERATOR, SUITE, check_games, config, digest, manifest
from long_seed_report import common_plans

ARENA = STUDY / "arena"


def seeds(panel):
    if panel == "fixed":
        return SUITE
    base, n = PLAY[panel]
    old = manifest()
    offset = int(panel[-1]) - 1 if panel.startswith("match") else 0
    pairings = [
        dict(old[(i + 20 * offset) % len(old)], seed=base + i) for i in range(n)
    ]
    folder = ARENA / panel
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "seeds.json"
    if not file.exists():
        with file.open("x") as f:
            json.dump({"seeds": pairings}, f, indent=2)
    if manifest(file) != pairings:
        raise ValueError("unexpected pairing")
    return file


def paths(arm):
    actor, head = OUT, RUN / "readout.pt"
    for item in arm.split("+"):
        if item == "base":
            continue
        if item == "prior":
            actor = DATA / "student"
            continue
        cycle, kind = item.split("_")
        if not cycle.isalnum() or kind not in ("policy", "own", "reply", "backup"):
            raise ValueError(arm)
        if kind == "policy":
            actor = STUDY / cycle / kind
        else:
            head = STUDY / cycle / kind / "readout.pt"
    return actor, head


def info(arm, file):
    actor, head = paths(arm)
    frozen = weights()
    if frozen[GENERATOR.name] != FROZEN_GENERATOR:
        raise ValueError("generator changed")
    return dict(
        frozen,
        binary=digest(BINARY),
        maps=digest(file),
        policy=digest(actor / "actor.f32"),
        readout=digest(head),
        scorer=digest(Path(__file__).with_name("long_spatial.py")),
    )


def run(arm, panel):
    file = seeds(panel)
    actor, head = paths(arm)
    folder = ARENA / panel
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (arm + ".json")
    hashes = info(arm, file)
    if path.exists():
        if json.loads(path.read_bytes())["sha256"] != hashes:
            raise ValueError("mismatched repeat")
        return
    entries = manifest(file)
    cfg = dict(config("latent", "might"), directory=str(actor))
    start = perf_counter()
    data = stream(None, cfg, len(entries), "full", seed_file=file, readout=head)
    data.update(sha256=hashes, wall=perf_counter() - start)
    check_games(data, entries, "latent", "might")
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
    print(panel, arm, round(data["elapsed"], 2), flush=True)


def report(panels, arms):
    if "base" not in arms or len(set(arms)) != len(arms):
        raise ValueError("need unique arms including base")
    if len(set(panels)) != len(panels) or (
        len(panels) > 1 and not all(s.startswith("match") for s in panels)
    ):
        raise ValueError("pool distinct fresh tests only")
    blocks = {a: [] for a in arms}
    results = {a: [] for a in arms}
    game_rows = []
    for panel in panels:
        file = seeds(panel)
        entries = manifest(file)
        folder = ARENA / panel
        base = json.loads((folder / "base.json").read_bytes())["games"]
        for arm in arms:
            d = json.loads((folder / (arm + ".json")).read_bytes())
            if d["sha256"] != info(arm, file) or d["config"] != dict(
                config("latent", "might"), directory=str(paths(arm)[0])
            ):
                raise ValueError("wrong weights or settings")
            check_games(d, entries, "latent", "might")
            games = d["games"]
            d["stats"] = {
                k: np.sum([g["metrics"][k] for g in games], axis=0).tolist()
                for k in ("orders", "met")
            }
            maps, stats = audit(d, seeds=[e["seed"] for e in entries])
            row = {
                k: stats[k]
                for k in (
                    "wdl",
                    "elapsed",
                    "held_lost",
                    "counts",
                    "rates",
                    "suffix_legal",
                )
            }
            row.update(
                panel=panel,
                sha=d["sha256"],
                common=common_plans(base, games),
                matched_orders=matched_orders(base, games),
                searches=d["performance"]["roots"],
                steps=sum(d["usage"]["steps"].values()),
            )
            results[arm].append(row)
            wins = []
            for g in games:
                seat = g["seat"]
                result = g["results"][seat - 1]
                wins.append(int(result == 1))
                game_rows.append(
                    [
                        panel,
                        g["seed"],
                        seat,
                        arm,
                        {1: "W", 0: "D", -1: "L"}[result],
                        sum(g["metrics"]["required_by_count"][1:]),
                        sum(g["metrics"]["all_required_met_by_count"][1:]),
                        g["metrics"]["actions"],
                        len(g["traces"]),
                    ]
                )
            blocks[arm].append(
                np.column_stack(
                    [
                        np.asarray(wins).reshape(-1, 2).sum(1),
                        np.full(len(maps), 2),
                        maps[:, :2],
                        maps[:, -2:],
                    ]
                )
            )
    summary = {}
    ref = np.concatenate(blocks["base"])
    for arm in arms:
        runs = results[arm]
        maps = np.concatenate(blocks[arm])
        means = maps.sum(0)[::2] / maps.sum(0)[1::2]
        row = {
            "wdl": np.sum([r["wdl"] for r in runs], axis=0).tolist(),
            "win_goal_score": means.tolist(),
            "paired_vs_base": paired(maps, ref),
            "median_loop": median(r["elapsed"] for r in runs),
            "runs": runs,
        }
        if "prior" in blocks:
            row["paired_vs_prior"] = paired(maps, np.concatenate(blocks["prior"]))
        if "extended_policy" in blocks and "anchored_policy" in blocks:
            row["paired_vs_anchored"] = paired(maps, np.concatenate(blocks["anchored_policy"]))
        summary[arm] = row
        print(arm, row["wdl"], means, row["paired_vs_base"]["ci"][:2], flush=True)
    prefix = ARENA / ("-".join(panels) + "__" + "-".join(arms))
    prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with prefix.with_suffix(".csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(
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
        w.writerows(sorted(game_rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panels", nargs="+", choices=[*PLAY, "fixed"])
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    reserve()
    if not args.report:
        for i, panel in enumerate(args.panels):
            arms = args.arms
            for arm in arms[i % len(arms) :] + arms[: i % len(arms)]:
                run(arm, panel)
    report(args.panels, args.arms)
