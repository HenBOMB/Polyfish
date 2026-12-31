"""Replay exact deployed disagreements, preserving each recorded game trajectory."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from goal_executor import OUT, request
from long_continuation_targets import require
from long_fork_cycle import checked
from long_fork_data import SHARDS, STUDY, reserve
from long_fork_value import DEFAULT, Panel, digest, dump, load, readout
from long_regret import trace_index
from long_school import BINARY, RUN, weights

ROOT = RUN / "dual/target"
HEADS = {
    "base": DEFAULT,
    "c4_own": STUDY / "c4/own/readout.pt",
    "c2_reply": STUDY / "c2/reply/readout.pt",
}


def select(panel, model):
    # The live bridge adds each float forecast to the compact score in double precision.
    values = panel.predict(model).double()
    scores = panel.score.double() + torch.where(
        panel.active, values - panel.base.double(), 0.0
    )
    require(scores.isfinite().all(), "nonfinite scores")
    return scores[panel.index].masked_fill(~panel.present, -torch.inf).argmax(1)


def issue(traces, data, picks, exhaustive):
    jobs = {}
    paths = []
    stats = Counter()
    groups = []
    offset = 0
    for uid, size, selected in zip(
        data["ids"].tolist(), data["lengths"].tolist(), picks, strict=True
    ):
        trace, orders = traces[tuple(uid)]
        lines = [
            list(filter(lambda a: a[0], path))
            for path in data["paths"][offset : offset + size].tolist()
        ]
        require(trace["plan"] in lines, "teacher path missing")
        selected[0] = lines.index(trace["plan"])
        unique = [lines.index(path) for path in lines]
        selected = [unique[i] for i in selected]
        choices = sorted(set(selected))
        stats["ranked"] += 1
        stats["disagreements"] += int(len(choices) > 1)
        if len(choices) > 1:
            stats["same_opening_only"] += (
                len({tuple(lines[i][0]) for i in choices}) == 1
            )
            stats["old_coverage"] += int(
                data["reply"][torch.tensor(choices) + offset].isfinite().all()
            )
        if exhaustive or len(choices) > 1:
            wanted = sorted(set(unique)) if exhaustive else choices
            trace["targets"] = [(i, lines[i]) for i in wanted]
            jobs[tuple(uid)] = (offset, dict(trace["targets"]), orders)
        groups.append(selected)
        paths.append(unique)
        offset += size
    return (
        jobs,
        torch.tensor(groups),
        torch.tensor([i for group in paths for i in group]),
        stats,
    )


def outcome(branch, path, key):
    if not branch["legal"]:
        return "illegal"
    require(
        branch["own"][: len(path)] == path and branch["used"] == len(path),
        "wrong legal replay",
    )
    if branch["terminal"]:
        return "terminal"
    if branch["fallback"]:
        return "fallback"
    for moves in (branch["own"], branch["reply"]):
        require(
            moves and moves[-1][0] == 10 and all(a[0] != 10 for a in moves[:-1]),
            "incomplete handoff",
        )
    require(branch["own"] == path, "inexact selected line")
    if branch["key"] != key:
        return "goal"
    return "exact"


def cache(split, workers, exhaustive):
    started = perf_counter()
    folder = STUDY / split
    dest = ROOT / split
    dest.mkdir(parents=True, exist_ok=False)
    teacher = folder / "teacher.json"
    d = json.loads(teacher.read_bytes())
    require(d["sha256"] == weights(), "teacher weights changed")
    ledger = json.loads((folder / "replay.json").read_bytes())
    require(ledger["source_sha256"] == digest(teacher), "trajectory changed")
    source = checked(split, "value")
    data = load(source)
    chosen = []
    for path in HEADS.values():
        model, state = readout(path)
        view = Panel(data, state["scale"])
        chosen.append(select(view, model))
    games = d["games"]
    jobs, picks, alias, stats = issue(
        trace_index(games), data, torch.stack(chosen, 1).tolist(), exhaustive
    )
    labels = torch.full_like(data["reply"], torch.nan)
    done = torch.full_like(data["key"], -1)
    cfg = {
        "kind": "target",
        "directory": str(OUT),
        "burst": 1,
        "width": 12,
        "depth": 10,
        "follow": None,
        "audit": True,
        "full_strategist": True,
        "might": True,
    }
    with TemporaryDirectory(dir=dest) as temp:
        path = Path(temp) / "targets.json"
        path.write_text(json.dumps(games, separators=(",", ":")))
        cfg.update(follow=str(path), panel=str(Path(temp) / "unused"))
        response = request(
            "fork_" + split, cfg, workers=workers, games=SHARDS[split][1]
        )
    with (dest / "replies.jsonl").open("x") as out:
        for replay, game in zip(response["games"], games, strict=True):
            require(
                replay["summary"] == {k: v for k, v in game.items() if k != "traces"},
                "trajectory changed",
            )
            for row in replay["labels"]:
                offset, requested, orders = jobs.pop(tuple(row["id"]))
                require(row["orders"] == orders, "orders changed")
                for b in row["branches"]:
                    line = b["line"]
                    i = offset + line
                    status = outcome(b, requested.pop(line), int(data["key"][i]))
                    stats[status] += 1
                    if status == "exact":
                        labels[i] = b["value"]
                        done[i] = b["done"]
                        if data["reply"][i].isfinite():
                            require(
                                abs(float(labels[i] - data["reply"][i])) < 1e-5,
                                "old label changed",
                            )
                            stats["reproduced"] += 1
                require(not requested, "missing targeted reply")
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out)
    require(not jobs, "missing roots")
    torch.save(
        {
            "reply": labels,
            "done": done,
            "selected": picks,
            "alias": alias,
            "ids": data["ids"],
        },
        dest / "panel.pt",
    )
    meta = {
        "split": split,
        "exhaustive": exhaustive,
        "counts": dict(stats),
        "source": ledger["value_sha256"],
        "teacher": ledger["source_sha256"],
        "binary": digest(BINARY),
        "games": len(games),
        "heads": {k: digest(v) for k, v in HEADS.items()},
        "panel": digest(dest / "panel.pt"),
        "replies": digest(dest / "replies.jsonl"),
        "seconds": perf_counter() - started,
    }
    dump(dest / "manifest.json", meta)
    print(split, meta["counts"], round(meta["seconds"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "splits",
        nargs="+",
        choices=["smoke", "valid", *[f"train{i:02}" for i in range(1, 21)]],
    )
    p.add_argument("--all", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(2)
    reserve()
    for split in args.splits:
        cache(split, args.workers, args.all)
