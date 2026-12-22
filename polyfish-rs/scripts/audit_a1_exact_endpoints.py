"""Re-rank the A1 pass diagnostic slates using exact pre-EndTurn endpoints."""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path

import torch

from prepare_action_dependency_corpus import BACKBONE, PANEL, SEED_DIR
from run_action_sequence_experiment import BASELINE, DIAG, ENGINE_DIR, identity, read_json, write_json
from world_pilot_actor_search import END_TURN, engine_session, fulfilled
from world_pilot_graph_eval import load
from world_pilot_latent_arena import encode


DATA = DIAG / "a1_width12"


def engine_args(args, panel, archived):
    flags = [args.engine, "graph-actor-search-probe", "--native-workers", "12",
             "--native-batch-size", str(args.batch), "--search-width", "12",
             "--search-depth", "5", "--model", args.checkpoint, "--native-model", args.metal_weights]
    if panel == "saved":
        seeds = read_json(args.seed_file)["seeds"]
        flags.extend(["--games", str(len(seeds)), "--seed-file", args.seed_file,
                      "--replay-input", args.replay_input])
    else:
        seeds = {row["seed"] for row in archived}
        if seeds != set(range(min(seeds), min(seeds) + len(seeds))):
            raise ValueError("the archived opening seeds must be contiguous")
        flags.extend(["--games", str(len(seeds)), "--base-seed", str(min(seeds))])
    return list(map(str, flags))


def key(row):
    return row["seed"], row["turn"], row["seat"]


def exact_values(model, records, batch_size):
    # Many candidates share an endpoint when their first invalid action is early.
    frames = list(dict.fromkeys(row["endpoint_packed"] for row in records))
    values = {}
    for start in range(0, len(frames), batch_size):
        group = frames[start:start + batch_size]
        _, z = encode(model, [{"packed": frame} for frame in group], "cpu")
        values.update(zip(group, model.value(z).flatten().tanh().tolist(), strict=True))
    return values


def combine(candidates, values, prefixes, real_bursts):
    scores = []
    for predicted, prefix, burst in zip(candidates, prefixes, real_bursts, strict=True):
        row = {name: predicted[name] for name in ("moves", "root_index", "progress", "value")}
        for label, exact in (("legal_prefix", prefix), ("replan_prefix", burst)):
            endpoint = exact["endpoint_packed"]
            row[label] = {name: exact[name] for name in
                          ("start_progress", "end_progress", "legal_prefix", "stop_reason")}
            row[label]["value"] = values[endpoint]
        scores.append(row)
    return scores


def evaluate(candidates, endpoint_name):
    def endpoint(index):
        return candidates[index][endpoint_name]

    def pass_at(index):
        return candidates[index]["moves"][0][0] == END_TURN

    # Retain native order for exact ties to isolate changes caused by rescoring.
    indices = range(len(candidates))
    winner = max(indices, key=lambda i: (endpoint(i)["end_progress"], endpoint(i)["value"]))
    progress_only = max(indices, key=lambda i: (endpoint(i)["end_progress"], candidates[i]["value"]))
    start = endpoint(0)["start_progress"]
    before_progress = endpoint(0)["end_progress"]
    after_progress = endpoint(winner)["end_progress"]
    pass_before, pass_after = pass_at(0), pass_at(winner)
    if pass_before and before_progress != start:
        raise ValueError("an immediate pass changed the pre-EndTurn state")
    return {
        "winner": winner, "progress_only_winner": progress_only,
        "start_progress": start, "before_progress": before_progress, "after_progress": after_progress,
        "progress_gain": after_progress - before_progress,
        "pass_before": pass_before, "pass_after": pass_after,
        "pass_before_gained_progress": (pass_before and not pass_after and after_progress > before_progress),
        "pass_before_tied_progress": (pass_before and not pass_after and after_progress == before_progress),
        "progress_only_pass_after": pass_at(progress_only),
    }


def summarize(rows, endpoint):
    counts = Counter()
    for row in rows:
        result = row[endpoint]
        counts["boards"] += 1
        counts["candidates"] += len(row["candidates"])
        counts["winner_changed"] += result["winner"] != 0
        counts["goal_progress_improved"] += result["progress_gain"] > 0
        goal_kind = row["goal"]["kind"]
        counts["goal_newly_completed"] += (
            not fulfilled(goal_kind, result["before_progress"]) and fulfilled(goal_kind, result["after_progress"])
        )
        counts["total_progress_gain"] += result["progress_gain"]
        counts["pass_before"] += result["pass_before"]
        counts["pass_after"] += result["pass_after"]
        counts["passes_avoided"] += result["pass_before"] and not result["pass_after"]
        counts["new_passes"] += not result["pass_before"] and result["pass_after"]
        counts["passes_avoided_with_progress"] += result["pass_before_gained_progress"]
        counts["passes_avoided_on_value_at_equal_progress"] += result["pass_before_tied_progress"]
        counts["passes_avoided_using_exact_progress_alone"] += (
            result["pass_before"] and not result["progress_only_pass_after"])
        counts["fully_replayed_paths"] += sum(
            candidate[endpoint]["legal_prefix"] == len(candidate["moves"])
            for candidate in row["candidates"])
    return dict(counts)


def audit_batch(model, request, boards, archived, batch_size):
    goals = [board["goals"].index(row["goal"]) for board, row in zip(boards, archived, strict=True)]
    if request("native_plan", choices=goals) != goals:
        raise ValueError("failed to restore the archived goal")
    drafts = request("native_search")
    for board, native, old in zip(boards, drafts, archived, strict=True):
        distinct = {tuple(code) for code in board["moves"]}
        if len(native) != min(12, len(distinct)) or len({tuple(path["moves"][0]) for path in native}) != len(native):
            raise ValueError(f"{key(old)} did not produce the expected root slate")
        previous = old["chosen12"]
        if any(native[0][field] != previous[field] for field in ("moves", "progress")):
            raise ValueError(f"{key(old)} did not reproduce the archived winner")
    paths = [[path["moves"] for path in choices] for choices in drafts]
    prefixes = request("audit_many", sequences=paths, capture_endpoint=True)
    bursts = request("audit_many", sequences=paths, capture_endpoint=True, stop_at_replan=True)
    values = exact_values(model, [row for result in (prefixes, bursts) for group in result for row in group], batch_size)
    output = []
    for native, old, baseline, burst in zip(drafts, archived, prefixes, bursts, strict=True):
        scored = combine(native, values, baseline, burst)
        output.append({"seed": old["seed"], "turn": old["turn"], "seat": old["seat"],
                       "goal": old["goal"], "candidates": scored,
                       "legal_prefix": evaluate(scored, "legal_prefix"),
                       "replan_prefix": evaluate(scored, "replan_prefix")})
    return output


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    model, _ = load(args.checkpoint, "cpu")
    reference = read_json(args.reference)
    assets = {"reference": args.reference, "engine": args.engine, "checkpoint": args.checkpoint,
              "metal_manifest": args.metal_weights / "metal_manifest.json"}
    for role, environment in (("proposal", "POLYFISH_LATENT_PROPOSAL"),
                              ("generator", "POLYFISH_LATENT_SEQUENCE_GENERATOR")):
        if value := os.getenv(environment):
            assets[role] = Path(value)
    report = {"artifacts": {role: identity(path) for role, path in assets.items()}, "width": 12,
              "depth": 5, "panels": {}}
    for panel in ("first", "saved"):
        archived = reference[panel]["rows"]
        results = []
        with engine_session(engine_args(args, panel, archived)) as (request, roots):
            if panel == "first":
                live = request("arena_begin", compact=False)
                if list(map(key, live)) != list(map(key, archived)):
                    raise ValueError("the first-turn boards differ from the archive")
                results.extend(audit_batch(model, request, live, archived, args.batch))
            else:
                root_ids = {key(row): row["id"] for row in roots}
                for start in range(0, len(archived), args.batch):
                    block = archived[start:start + args.batch]
                    boards = request("begin", roots=[root_ids[key(row)] for row in block])
                    results.extend(audit_batch(model, request, boards, block, args.batch))
        with gzip.open(args.output / f"{panel}.jsonl.gz", "wt", compresslevel=3) as stream:
            for row in results:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        report["panels"][panel] = {name: summarize(results, name)
                                    for name in ("legal_prefix", "replan_prefix")}
        print(panel, json.dumps(report["panels"][panel]), flush=True)
    write_json(args.output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--metal-weights", type=Path, default=BASELINE / "metal_base")
    parser.add_argument("--seed-file", type=Path, default=SEED_DIR / "test_seeds.json")
    parser.add_argument("--replay-input", type=Path, default=PANEL)
    parser.add_argument("--reference", type=Path, default=DATA / "pass_diagnostic.json")
    parser.add_argument("--output", type=Path, default=DATA / "exact_endpoints")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch size must be positive")
    run(args)


if __name__ == "__main__":
    main()
