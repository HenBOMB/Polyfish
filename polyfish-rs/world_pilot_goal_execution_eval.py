"""Compare archived and revised goal execution on exactly matched Rust forks."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from world_pilot_common import parse_json
from world_pilot_graph import BOARD, SCHEMA
from world_pilot_slow_eval import paired_interval

UNIT_OWNER = 25
STEP, ATTACK, CAPTURE = 2, 1, 3


def unit(frame, tile):
    return frame["observation"][UNIT_OWNER * BOARD + tile]


def closest(frame, tile):
    return min((max(abs(site % 11 - tile % 11), abs(site // 11 - tile // 11))
                for site in range(BOARD) if unit(frame, site) > 0), default=11)


def secured(frame, tile):
    friendly = any(node[0] == 2 and node[1] == 1 and node[2] == tile for node in frame["nodes"])
    return friendly and unit(frame, tile) >= 0


def read(path):
    roots, results = defaultdict(list), {}
    with gzip.open(path, "rb") as stream:
        for line in stream:
            row = parse_json(line)
            if row["schema"] != SCHEMA:
                raise ValueError(f"wrong archive schema in {path}")
            if row["type"] == "result":
                results[row["id"]] = row["result"]
            else:
                roots[(row["seed"], row["seat"], row["root"])].append(row)
    for rows in roots.values():
        rows.sort(key=lambda row: row["chosen"])
        for row in rows:
            if row["factual"]:
                row["result"] = results[row["id"]]
    return roots


def conditions(row):
    goal = row["catalog"][row["chosen"]]
    tile, hold = goal["tile"], goal["reserve"]
    turn = row["turn"]
    frames = turn["states"][:turn["pre_end"] + 1]
    before, after = frames[0], frames[-1]
    legal = turn["plies"][0]["legal"]
    active = len(frames) > 1
    if goal["kind"] == 2:
        free_action = any(move[0] in (STEP, ATTACK, CAPTURE) for move in legal)
        actions = {command["type"] for command in row["commands"]}
        return "bank", {"active": active, "free_action": free_action,
                        "active_if_free": free_action and active,
                        "moved": "step" in actions, "attacked": "attack" in actions,
                        "reserve_violation": any(round(f["strategic"][0] * 30) < hold for f in frames)}
    if goal["kind"] == 0:
        direct = any(move[0] == STEP and move[2] == tile for move in legal)
        end = unit(after, tile) > 0
        ever = any(unit(f, tile) > 0 for f in frames)
        return "reach", {"reached": end, "ever_reached": ever, "direct_legal": direct,
                         "reached_if_direct": direct and end, "left_target": ever and not end,
                         "progress_without_direct_step": not direct and closest(after, tile) < closest(before, tile)}
    return "defend", {"garrisoned_start": unit(before, tile) > 0,
                      "garrisoned_end": unit(after, tile) > 0,
                      "secure_after_reply": secured(turn["reply"], tile)}


def score_runs(report, labels, expected):
    runs = []
    for fit in report["reply"]["predicted"]["per_seed"]:
        scored = []
        for row in fit:
            key = (row["seed"], row["seat"], row["turn"])
            if key not in labels:
                continue
            if row["labels"] != expected[key]:
                raise ValueError(f"recorded forecast order differs at {key}")
            scores = np.asarray(row["scores"])
            selected = scores == scores.max()
            outcome = np.asarray(labels[key])
            regret = (outcome.max() - outcome) / 2
            scored.append({"seed": key[0], "seat": key[1], "turn": key[2],
                           "regret": float(regret[selected].mean()),
                           "best": float((regret[selected] == 0).mean()), "random": float(regret.mean()),
                           "rankable": bool(outcome.max() != outcome.min())})
        runs.append(scored)
    return {"roots_data": [
        {**rows[0], **{key: float(np.mean([row[key] for row in rows])) for key in ("regret", "best")}}
        for rows in zip(*runs, strict=True)]}


def stats(rows, distinct=False):
    maps = defaultdict(list)
    for row in rows["roots_data"]:
        if not distinct or row["rankable"]:
            maps[row["seed"]].append(row)
    return {k: float(np.mean([np.mean([r[k] for r in rows]) for rows in maps.values()]))
            for k in ("regret", "best", "random")}


def ranking(report, labels, source, refit=None):
    a, b = score_runs(report, source, source), score_runs(report, labels, source)
    if not a["roots_data"]:
        raise ValueError("no revised roots have saved test scores")
    result = {"roots": len(a["roots_data"]), "archive": stats(a), "revised": stats(b),
              "archive_distinct": stats(a, distinct=True), "revised_distinct": stats(b, distinct=True),
              "paired_regret": paired_interval(b, a, "regret")}
    if refit is not None:
        refit_scores = score_runs(refit, labels, labels)
        result.update({"refit_revised": stats(refit_scores), "refit_distinct": stats(refit_scores, distinct=True),
                       "refit_vs_frozen": paired_interval(refit_scores, b, "regret")})
    return result


def compare(archive, revised, forecast, seeds=None, refit=None):
    totals = {arm: defaultdict(Counter) for arm in ("archive", "revised")}
    root_stats = Counter()
    before_labels, after_labels = {}, {}
    files = (sorted(revised.glob("*.jsonl.gz")) if seeds is None else
             [revised / f"{item['seed']}.jsonl.gz" for item in seeds["seeds"]])
    if not files:
        raise ValueError("no revised shards")
    for path in files:
        before, after = read(archive / path.name), read(path)
        if before.keys() != after.keys():
            raise ValueError(f"forks differ in {path.name}")
        for key, olds in before.items():
            news = after[key]
            if len(olds) != len(news):
                raise ValueError(f"branch count changed at {key}")
            old, new = [], []
            root_stats["roots"] += 1
            for a, b in zip(olds, news, strict=True):
                if (a["chosen"] != b["chosen"] or a["catalog"] != b["catalog"]
                        or a["turn"]["states"][0] != b["turn"]["states"][0]):
                    raise ValueError(f"root or goal changed at {key}")
                old.append(a["result"])
                new.append(b["result"])
                root_stats["branches"] += 1
                root_stats["changed_results"] += a["result"] != b["result"]
                root_stats["changed_commands"] += a["commands"] != b["commands"]
                for name, row in (("archive", a), ("revised", b)):
                    goal, metrics = conditions(row)
                    totals[name][goal].update({"n": 1, **metrics})
            a, b = np.asarray(old), np.asarray(new)
            root_stats["archive_rankable"] += len(set(old)) > 1
            root_stats["revised_rankable"] += len(set(new)) > 1
            root_stats["roots_with_changed_best_set"] += bool(np.any((a == a.max()) != (b == b.max())))
            before_labels[key], after_labels[key] = old, new
    result = {"maps": len(files), "forks": root_stats, **totals}
    if forecast is not None:
        result["reply_ranking"] = ranking(forecast, after_labels, before_labels, refit)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "revised", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--forecast", type=Path)
    parser.add_argument("--refit", type=Path)
    parser.add_argument("--seed-file", type=Path)
    args = parser.parse_args()
    if args.refit and not args.forecast:
        parser.error("--refit requires --forecast")
    forecast = json.loads(args.forecast.read_text()) if args.forecast else None
    seeds = json.loads(args.seed_file.read_text()) if args.seed_file else None
    refit = json.loads(args.refit.read_text()) if args.refit else None
    report = compare(args.archive, args.revised, forecast, seeds, refit)
    text = json.dumps(report, indent=2) + "\n"
    args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
