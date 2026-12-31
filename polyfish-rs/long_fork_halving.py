"""Compare equal-edge search schedules on fresh completed turn proposals."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from long_fork_value import DEFAULT, EPS, check_split, digest, dump, load, readout
from long_halving_panel import RUN, candidates, prefixes
from long_halving_report import METHODS, replay
from long_spatial import CHECKPOINT, Spatial


def starts(path, counts):
    seen = set()
    with path.open() as stream:
        for raw in stream:
            row = json.loads(raw)
            uid = tuple(row["id"])
            if uid in seen or uid[3]:
                raise ValueError("duplicate or mid-turn root")
            seen.add(uid)
            counts["starts"] += 1
            reason = candidates(row)
            counts[reason] += 1
            if reason == "eligible":
                yield row


@torch.inference_mode()
def cache(source, output, threads):
    engine = Spatial(device="cpu", optimized=False)
    torch.set_num_threads(threads)
    counts, ids, chunks, sizes = Counter(), [], [], []
    rows = starts(source, counts)
    started = perf_counter()
    while batch := list(islice(rows, 16)):
        queries = []
        for row in batch:
            lines = [{"path": p, "n": len(p)} for p in prefixes(row)]
            queries.append({"packed": row["packed"], "lines": lines, "tie": len(lines)})
            sizes.append(len(lines))
            ids.append(row["id"])
        chunks.append(engine.features(queries))
    if not chunks or engine.model.name != "long1":
        raise ValueError("missing observations or wrong forecaster")
    x = torch.cat(chunks)
    if not x.isfinite().all() or len(x) != sum(sizes):
        raise ValueError("bad prefix features")
    check_split({}, load(RUN / "panel/latent.pt")["seeds"].tolist(), {uid[0] for uid in ids})
    info = {
        "panel": digest(source),
        "trunk": digest(CHECKPOINT),
        "counts": dict(counts),
        "edges": len(x),
        "cpu_s": perf_counter() - started,
        "threads": threads,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as f:
        torch.save({"info": info, "ids": ids, "sizes": sizes, "x": x}, f)
    print(info, flush=True)


@torch.inference_mode()
def forecasts(data, paths):
    maps = {uid[0] for uid in data["ids"]}
    results = {}
    for saved in paths:
        head, state = readout(saved)
        check_split(state, [], maps)
        pred = head((data["x"] / state["scale"]).clamp(-8, 8)).flatten()
        if not pred.isfinite().all():
            raise ValueError("nonfinite strength")
        results[str(saved)] = [v.tolist() for v in pred.split(data["sizes"])]
    return results


def compare(row, values, width=4):
    initial = {arm: replay(row, score, width) for arm, score in values.items()}
    baseline = next(iter(initial.values()))["full"]
    cap = min(r[method]["edges"] for r in initial.values() for method in METHODS)
    exact = {}
    for line in row["lines"]:
        real = line["real"]
        if real["used"] == len(line["path"]):
            exact[tuple(map(tuple, line["path"][:-1]))] = (real["key"], real["value"])
    ref_key, ref_strength = max(exact.values(), default=(None, None))
    best = {p for p, (k, s) in exact.items() if k == ref_key and ref_strength - s <= EPS}
    openings = {p[:1] for p in best}
    record = {"id": row["id"], "budget": cap, "original_full": baseline, "arms": {}}
    for arm, score in values.items():
        result = replay(row, score, width, cap)
        for key in ("decisive", "all_keys_match", "edges", "plans"):
            record[key] = result[key]
        full = result["full"]
        trials = {}
        for method in (*METHODS, "full"):
            if method == "full":
                plan = full
                edges = result["edges"]
            else:
                plan = result[method]["plan"]
                edges = result[method]["edges"]
                if edges != cap:
                    raise ValueError("mismatched edge budget")
            trials[method] = {
                "plan": plan,
                "edges": edges,
                "reached": plan is not None,
                "own_winner": plan == full,
                "own_opening": plan is not None and plan[:1] == full[:1],
                "original_winner": plan == baseline,
                "original_opening": plan is not None and plan[:1] == baseline[:1],
                "engine_winner": plan in best,
                "engine_opening": plan is not None and plan[:1] in openings,
                "lost_goal": result[method]["lost_goal"] if method != "full" else False,
                "regret": ref_strength - exact[plan][1]
                if plan in exact and exact[plan][0] == ref_key
                else None,
            }
        record["arms"][arm] = trials
    return record


def stats(rows):
    result = {
        "turns": len(rows),
        "maps": len({r["id"][0] for r in rows}),
        "budget": sum(r["budget"] for r in rows),
        "available": sum(r["edges"] for r in rows),
        "arms": {},
    }
    if not rows:
        return result
    for name in rows[0]["arms"]:
        trials = {}
        for method in (*METHODS, "full"):
            selected = [r["arms"][name][method] for r in rows]
            gaps = [v["regret"] for v in selected if v["regret"] is not None]
            counts = {
                k: sum(v[k] for v in selected) for k in selected[0] if k not in ("plan", "regret")
            }
            trials[method] = dict(counts, measured=len(gaps), regret=mean(gaps) if gaps else None)
        result["arms"][name] = trials
    return result


def run(args):
    torch.set_num_threads(args.threads)
    if not args.cache.exists():
        cache(args.source, args.cache, args.threads)
    if args.cache_only:
        return
    data = load(args.cache)
    if data["info"]["panel"] != digest(args.source) or data["info"]["trunk"] != digest(CHECKPOINT):
        raise ValueError("stale panel or long1 features")
    paths = [DEFAULT, *args.readout]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate checkpoint")
    estimates = forecasts(data, paths)
    records = []
    counts = Counter()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "choices.jsonl").open("x") as log:
        for i, (row, uid) in enumerate(zip(starts(args.source, counts), data["ids"], strict=True)):
            if row["id"] != uid:
                raise ValueError("mismatched frame identity")
            rec = compare(row, {k: v[i] for k, v in estimates.items()}, args.width)
            records.append(rec)
            print(json.dumps(rec, allow_nan=False, separators=(",", ":")), file=log)
    if counts != data["info"]["counts"]:
        raise ValueError("changed filters")
    complete = [
        r for r in records if all(d[m]["reached"] for d in r["arms"].values() for m in METHODS)
    ]
    report = {
        "info": data["info"],
        "width": args.width,
        "sha256": {str(p): digest(p) for p in paths},
        "all": stats(records),
        "verified": stats([r for r in records if r["all_keys_match"]]),
        "decisive": stats([r for r in records if r["decisive"]]),
        "complete_decisive": stats([r for r in complete if r["decisive"]]),
    }
    dump(args.output / "summary.json", report)
    print(json.dumps(report["complete_decisive"], allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--readout", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not args.cache_only and not args.output:
        parser.error("--output required to save comparisons")
    run(args)


if __name__ == "__main__":
    main()
