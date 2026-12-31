"""Replay each teacher trajectory and cache aligned labels for the three fits."""

import argparse
import json
import math
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from goal_executor import OUT, request
from long_continuation_targets import require, vector
from long_fork_data import PILOT, SHARDS, STUDY, reserve
from long_regret import trace_index
from long_school import BINARY, config, digest, weights
from long_spatial import Reranker


def supported(line):
    real = line["real"]
    path = line["path"]
    return (
        real["used"] == len(path)
        and real["key"] == line["key"]
        and real["prefix"] is not None
        and line["n"] == sum(c[0] != 10 for c in path)
    )


def labels(row, stats):
    tier = row["lines"][: row["tie"]]
    require(
        len(tier) >= 2 and all(l["key"] == tier[0]["key"] for l in tier),
        "invalid goal tier",
    )
    own = [l["real"]["prefix"] if supported(l) else math.nan for l in tier]
    reply = [math.nan] * len(tier)
    fork = row["downstream"]
    branches = fork["branches"]
    eligible = {}
    require(len({b["line"] for b in branches}) == len(branches), "duplicate branch")
    stats["branches"] += len(branches)
    if branches:
        require(fork["before"] == row["training"]["state"], "mismatched visible state")
    for branch in branches:
        i = branch["line"]
        require(0 <= i < len(tier) and i not in eligible, "invalid line number")
        if not branch["legal"] or not math.isfinite(own[i]):
            stats["ineligible"] += 1
            continue
        path = tier[i]["path"]
        require(branch["used"] == len(path), "incomplete replay")
        require(
            branch["own"][: len(path)] == path, "branch mismatched the requested line"
        )
        if branch["terminal"]:
            stats["terminal"] += 1
            continue
        require(
            branch["own"]
            and branch["reply"]
            and branch["own"][-1][0] == 10
            and branch["reply"][-1][0] == 10,
            "missing handoff",
        )
        require(
            all(m[0] != 10 for m in branch["own"][:-1] + branch["reply"][:-1]),
            "extra end turn",
        )
        require(math.isfinite(branch["value"]), "nonfinite target")
        eligible[i] = branch
    if eligible:
        best_key = max(b["key"] for b in eligible.values())
        eligible = {i: b for i, b in eligible.items() if b["key"] == best_key}
    if len({tuple(tier[i]["path"][0]) for i in eligible}) >= 2:
        for i, b in eligible.items():
            reply[i] = b["value"]
            stats["fallback"] += int(b["fallback"])
        stats["reply_roots"] += 1
        stats["reply_lines"] += len(eligible)
        stats["decisive"] += int(
            max(b["value"] for b in eligible.values())
            - min(b["value"] for b in eligible.values())
            > 1e-5
        )
    stats["own_lines"] += sum(map(math.isfinite, own))
    return own, reply


def cache(source, dest, games):
    roots = trace_index(games)
    results = {(g["seed"], g["seat"]): g["results"][g["seat"] - 1] for g in games}
    rank = Reranker("full", OUT)
    stats = Counter()
    chunks = []
    ids, lengths, first, paths, lines, keys = [], [], [], [], [], []
    ready_ids, ready_x, ready_y = [], [], []
    with (
        source.open() as f,
        (dest / "follow.jsonl").open("x") as out,
        (dest / "starts.jsonl").open("x") as starts,
    ):
        while batch := list(map(json.loads, islice(f, 128))):
            active = [
                {
                    "packed": r["packed"],
                    "lines": r["lines"][: r["tie"]],
                    "tie": r["tie"],
                }
                for r in batch
                if r["rerank_eligible"]
            ]
            scored = iter(())
            if active:
                decisions, features = rank.choose(
                    active, with_scores=True, return_features=True
                )
                chunks.append(features)
                scored = iter(decisions)
            for row in batch:
                uid = tuple(row["id"])
                trace, orders = roots.pop(uid)
                require(
                    orders == row["orders"] and trace["used"] == 1, "unaligned trace"
                )
                training = row["training"]
                ready_ids.append(uid)
                ready_x.append(
                    vector(training["state"], 12) + vector(training["ready"], 16)
                )
                ready_y.append(results[uid[:2]])
                tier = row["lines"][: row["tie"]]
                picked = [l["path"] for l in tier].index(trace["plan"])
                row["long_scores"] = None
                if row["rerank_eligible"]:
                    chosen, scores = next(scored)
                    if tier[chosen]["path"] != trace["plan"]:
                        require(
                            scores[chosen] - scores[picked] <= 1e-5,
                            f"score misalignment at {uid}",
                        )
                        stats["ties"] += 1
                    row["long_scores"] = scores
                    if uid[-1] == 0:
                        print(
                            json.dumps(
                                {k: v for k, v in row.items() if k != "training"},
                                separators=(",", ":"),
                                allow_nan=False,
                            ),
                            file=starts,
                        )
                    own, reply = labels(row, stats)
                    ids.append(uid)
                    lengths.append(len(tier))
                    for i, l in enumerate(tier):
                        path = l["path"]
                        first.append(path[0])
                        paths.append(path + [[0, 0, 0, 0]] * (10 - len(path)))
                        keys.append(l["key"])
                        lines.append([l["n"], l["base"], l["score"], own[i], reply[i]])
                    stats["ranked"] += 1
                else:
                    require(picked == 0, "invalid compact pick")
                row.pop("packed", None)
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out)
                stats["rows"] += 1
            require(next(scored, None) is None, "unused decisions")
    require(not roots and chunks, "incomplete replay")
    x = torch.cat(chunks)
    require(
        x.isfinite().all() and len(x) == sum(lengths) == len(lines), "feature mismatch"
    )
    n, base, score, own, reply = torch.tensor(lines, dtype=torch.float32).T.contiguous()
    tensors = {
        "x": x,
        "ids": torch.tensor(ids),
        "lengths": torch.tensor(lengths),
        "seeds": torch.tensor(ids)[:, 0].contiguous(),
        "n": n.long(),
        "base": base,
        "score": score,
        "y": own,
        "reply": reply,
        "first": torch.tensor(first),
        "paths": torch.tensor(paths),
        "key": torch.tensor(keys),
    }
    torch.save(tensors, dest / "value.pt")
    torch.save(
        {
            "x": torch.tensor(ready_x, dtype=torch.float32),
            "ids": torch.tensor(ready_ids),
            "y": torch.tensor(ready_y, dtype=torch.float32),
        },
        dest / "ready.pt",
    )
    return dict(stats)


def replay(split):
    start = perf_counter()
    folder = STUDY / split
    source = folder / "teacher.json"
    files = ("follow.jsonl", "starts.jsonl", "value.pt", "ready.pt", "replay.json")
    if any((folder / f).exists() for f in files):
        raise FileExistsError(folder)
    data = json.loads(source.read_bytes())
    require(
        data["sha256"] == weights() and data["binary_sha256"] == digest(PILOT),
        "teacher changed",
    )
    require(
        data["config"] == dict(config("latent", "might"), burst=1),
        "invalid configuration",
    )
    with TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp)
        raw = dest / "raw.jsonl"
        cfg = dict(
            data["config"],
            follow=str(source),
            panel=str(raw),
            rerank=False,
            overlap=False,
            binary=False,
            training_rows=True,
            downstream=True,
        )
        check = request("fork_" + split, cfg, games=SHARDS[split][1])
        require(
            check["games"] == data["games"],
            "trajectory mismatch after instrumenting forks",
        )
        print(split, "replayed", perf_counter() - start, flush=True)
        stats = cache(raw, dest, data["games"])
        require(
            stats["rows"] == data["performance"]["roots"]
            and stats["ranked"] == data["usage"]["roots"],
            "root counts differ",
        )
        stats.update(
            source_sha256=digest(source),
            panel_sha256=digest(dest / "follow.jsonl"),
            binary_sha256=digest(BINARY),
            value_sha256=digest(dest / "value.pt"),
            ready_sha256=digest(dest / "ready.pt"),
            seconds=perf_counter() - start,
        )
        (dest / "replay.json").write_text(json.dumps(stats, indent=2) + "\n")
        for f in files:
            (dest / f).rename(folder / f)
        print(split, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=SHARDS)
    reserve()
    for part in p.parse_args().splits:
        replay(part)
