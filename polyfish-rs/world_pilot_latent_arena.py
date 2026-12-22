"""Matched full-game benchmark and exact offline audit for latent move sequences."""

import argparse
import base64
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from world_pilot_actor_search import (
    UNPROFILED, actor_orders, engine_session, fulfilled, goal_progress, packed, require_device,
    search, select_goals, transitions,
)
from world_pilot_graph import BOARD, OBS, PACKED, goal_codes
from world_pilot_graph_eval import load
from world_pilot_sequence_metrics import GOAL_NAMES, arena_game_results, replay_metrics, start_key

PATHS = DEPTH = 5
NATIVE_SEARCH_WIDTH = 12
MAX_SEARCH_WIDTH = MAX_SEARCH_DEPTH = 16
BALANCED_SCHEMA = "polyfish-sequence-balanced-audit-v1"
DEFER_END_TURN_ENV = "POLYFISH_PILOT_DEFER_FOLLOWUP_ENDTURN"
MASK_END_TURN_ENV = "POLYFISH_LATENT_SEQUENCE_MASK_FOLLOWUP_ENDTURN"
RANKED_FOLLOWUPS_ENV = "POLYFISH_LATENT_SEQUENCE_RANKED_FOLLOWUPS"
END_TURN_SLOT_COUNTS = ("end_turn_proposed", "end_turn_selected", "end_turn_executed")
ARENA_INPUT_SCHEMA = "polyfish-native-latent-arena-v1"
ARENA_CONFIG_FIELDS = {
    "variant": "variant", "maps": "maps", "base_seed": "base_seed", "turn_cap": "max_turns",
    "threads": "threads", "native_batch": "batch", "opponent": "opponent", "tensor_bucket": "tensor_bucket",
    "single_move": "single_move", "search_width": "search_width", "search_depth": "search_depth",
}
ARENA_ENV_PREFIXES = ("POLYFISH_", "DYLD_", "LD_", "MTL_", "METAL_", "MPS_", "PYTORCH_", "TORCH_",
                      "LIBTORCH", "RAYON_", "OMP_", "MKL_", "VECLIB_")


def end_turn_summary(rows, actor, depth=DEPTH):
    """Aggregate separate draft, selection, and execution counts from Rust."""
    if not rows or all(key not in rows[0] for key in END_TURN_SLOT_COUNTS):
        return None
    tally = {}
    for key in END_TURN_SLOT_COUNTS:
        series = [row[key] for row in rows]
        if any(len(counts) != depth for counts in series):
            raise ValueError("malformed native per-slot EndTurn counts")
        tally[key] = [sum(counts) for counts in zip(*series, strict=True)]
    if sum(tally["end_turn_executed"]) + actor["non_end_actions"] != actor["actions"]:
        raise ValueError("native EndTurn and non-EndTurn action counts disagree")
    for proposed, selected, executed in zip(*(tally[key] for key in END_TURN_SLOT_COUNTS), strict=True):
        if not 0 <= executed <= selected <= proposed:
            raise ValueError("native EndTurn counts disagree across generation and execution")
    return {
        **tally,
        "non_end_actions_per_turn": actor["non_end_actions"] / actor["turns"] if actor["turns"] else None,
        "root_end_turn_on_replan_rate": (
            actor["root_end_turn_on_replan"] / actor["mid_turn_replans"] if actor["mid_turn_replans"] else None
        ),
        "end_turn_after_defer_rate": (
            actor["end_turn_after_defer"] / actor["end_turn_deferred"] if actor["end_turn_deferred"] else None
        ),
        "goal_completion_rate": (
            actor["goals_achieved"] / actor["goal_turns_finished"] if actor["goal_turns_finished"] else None
        ),
    }


def encode(model, boards, device):
    if "packed" in boards[0]:
        array = np.zeros((len(boards), PACKED), dtype=np.float32)
        for i, row in enumerate(boards):
            compact = np.frombuffer(base64.b64decode(row["packed"]), dtype="<f4")
            if not OBS + BOARD <= len(compact) <= PACKED:
                raise ValueError("invalid packed observation length")
            array[i, :len(compact) - BOARD] = compact[:-BOARD]
            array[i, -BOARD:] = compact[-BOARD:]
        obs = torch.from_numpy(array).to(device)
    else:
        obs = packed((row["frame"] for row in boards), device, UNPROFILED)
    return model.encode_packed(obs)[:2]


def exact_actions(request, model, rows, goals_by_board, targets_by_board, device, bucket):
    live = [i for i, row in enumerate(rows) if row["moves"]]
    fresh = [j for j, i in enumerate(live) if rows[i].get("goals") is not None]
    h, z = encode(model, [rows[i] for i in live], device)
    if fresh:
        boards = [live[j] for j in fresh]
        choices, goals, targets = select_goals(
            model, h[fresh], z[fresh], [rows[i]["goals"] for i in boards], UNPROFILED)
        selected = [None] * len(rows)
        for i, choice, goal, target in zip(boards, choices, goals, targets, strict=True):
            selected[i] = choice
            goals_by_board[i] = goal
            targets_by_board[i] = target
        request("goals", choices=selected)
    goals = torch.stack([goals_by_board[i] for i in live])
    targets = torch.stack([targets_by_board[i] for i in live])
    moves = [rows[i]["moves"] for i in live]
    root_choices = actor_orders(model, h, z, goals, targets, moves, PATHS, bucket=bucket)
    selected = [None] * len(rows)
    multiple = [j for j, choices in enumerate(root_choices) if len(choices) > 1]
    for i, choices in zip(live, root_choices, strict=True):
        selected[i] = choices[0]
    if multiple:
        picked, _ = search(request, model, h[multiple], z[multiple], goals[multiple], targets[multiple],
                            [live[j] for j in multiple], [moves[j] for j in multiple],
                            [root_choices[j] for j in multiple], DEPTH, bucket=bucket)
        for j, choice in zip(multiple, picked, strict=True):
            selected[live[j]] = choice
    return selected, len(multiple)


def arena(args, request, model):
    mode = args.variant
    start = time.monotonic()
    rows = request("arena_begin", compact=True, packed=mode == "exact")
    if len(rows) != 2 * args.maps:
        raise ValueError("arena did not start both seats for every requested map")
    goals = [None] * len(rows)
    targets = [None] * len(rows)
    replans = 0
    candidate_paths = 0
    burst_lengths = Counter()
    burst_lengths_by_stop = {}
    update = start
    for _ in range(128 * (args.max_turns + 1)):
        if all(row.get("terminal", False) for row in rows):
            break
        if mode == "exact":
            choices, calls = exact_actions(request, model, rows, goals, targets, args.device, args.tensor_bucket)
            replans += calls
            rows = request("arena_commit", choices=choices)
        elif mode == "plain-strategist":
            rows = request("arena_strategist", choices=[None] * len(rows), standalone=True)
        else:
            if any(row.get("goals") is not None for row in rows):
                selected = request("native_plan")
            if mode == "strategist":
                rows = request("arena_strategist", choices=selected)
            else:
                rows = request("arena_native_step", single_move=args.single_move)
                applied = [row["applied"] for row in rows if "applied" in row]
                replans += len(applied)
                candidate_paths += sum(row.get("candidates", 0) for row in rows)
                burst_lengths.update(applied)
                for row in rows:
                    if "burst_stop" in row:
                        burst_lengths_by_stop.setdefault(row["burst_stop"], Counter())[row["applied"]] += 1
        now = time.monotonic()
        if now - update >= 25:
            print(json.dumps({"variant": mode, "completed": sum(row.get("terminal", False) for row in rows),
                              "games": len(rows), "replans": replans, "seconds": round(now - start, 1)}),
                  flush=True)
            update = now
    if not all(row.get("terminal", False) for row in rows):
        raise RuntimeError("arena exceeded its per-game action guard")
    duration = time.monotonic() - start
    outcomes = Counter(row["outcome"] for row in rows)
    actor = Counter()
    for row in rows:
        actor.update(row.get("actor", {}))
    report = {"variant": mode, "maps": args.maps, "games": len(rows), "seconds": duration,
              "games_per_second": len(rows) / duration, "outcomes": outcomes, "replans": replans,
              "actions_per_second": actor["actions"] / duration, "replans_per_second": replans / duration,
              "burst_lengths": burst_lengths, "actor": actor, "rows": rows, "rust_timings": request("timings"),
              "base_seed": args.base_seed, "turn_cap": args.max_turns, "opponent": args.opponent,
              "threads": args.threads, "native_batch": args.batch, "tensor_bucket": args.tensor_bucket,
              "exact_device": args.device if mode == "exact" else None, "single_move": args.single_move}
    if mode == "latent":
        stops = Counter()
        for row in rows:
            stops.update(row.get("burst_stops", {}))
        if candidate_paths < replans or sum(stops.values()) != replans:
            raise ValueError("native search metrics are incomplete; rebuild the arena engine")
        report.update(candidate_paths=candidate_paths, candidate_paths_per_second=candidate_paths / duration,
                      actions_per_replan=actor["actions"] / replans if replans else None,
                      one_action_fraction=burst_lengths[1] / replans if replans else None,
                      burst_stops=stops, burst_lengths_by_stop=burst_lengths_by_stop)
        report.update(search_width=args.search_width, search_depth=args.search_depth)
        counts = end_turn_summary(rows, actor, args.search_depth)
        if counts is not None:
            report["end_turn"] = counts
    if mode in ("strategist", "latent"):
        report["metal_timings"] = request("native_timings")
    return report


METAL_COUNTERS = ("compiles", "compile_seconds", "prep_seconds", "submit_seconds",
                  "wait_seconds", "readback_seconds")
SHAPE_KEYS = ("states", "actor_states", "goals", "moves", "spatial_moves",
              "shared_boards", "graph_nodes", "sequence_width", "sequence_paths", "sequence_depth")
GPU_COUNTERS = ("timed_dispatches", "missing_dispatches", "timeline_seconds",
                "split_timed_dispatches", "split_timeline_seconds", "boundary_timed_dispatches",
                "boundary_buffer_seconds", "between_boundary_buffers_seconds")


def gpu_timing_delta(current, previous):
    return {**current, **{key: current[key] - (previous.get(key) or 0)
                          for key in GPU_COUNTERS if current.get(key) is not None}}


def metal_delta(current, previous):
    prior = {tuple(row.get(key) for key in SHAPE_KEYS): row for row in previous.get("shape_profiles", [])}
    profiles = []
    for row in current["shape_profiles"]:
        old = prior.get(tuple(row.get(key) for key in SHAPE_KEYS), {})
        if row["dispatches"] > old.get("dispatches", 0):
            entry = {key: value if key in SHAPE_KEYS else value - old.get(key, 0)
                     for key, value in row.items() if key != "gpu_timing"}
            if "gpu_timing" in row:
                entry["gpu_timing"] = gpu_timing_delta(row["gpu_timing"], old.get("gpu_timing", {}))
            profiles.append(entry)
    report = {
        **current,
        **{key: current[key] - previous.get(key, 0) for key in METAL_COUNTERS},
        "shape_profiles": profiles,
        "sequence_dispatches": sum(row["dispatches"] for row in profiles if row["sequence_width"]),
    }
    if "gpu_timing" in current:
        report["gpu_timing"] = gpu_timing_delta(current["gpu_timing"], previous.get("gpu_timing", {}))
    return report


def repeated_arena(args, request):
    model = load(args.checkpoint, args.device)[0] if args.variant == "exact" else None
    metal_before = {}
    timed = []
    warmup = []
    limit = args.warmup + args.repetitions + (8 if args.require_warmed else 0)
    for index in range(limit):
        report = arena(args, request, model)
        if "metal_timings" in report:
            cumulative = report["metal_timings"]
            report["metal_timings"] = metal_delta(cumulative, metal_before)
            metal_before = cumulative
        compiles = report.get("metal_timings", {}).get("compiles")
        learning_shapes = args.require_warmed and compiles != 0
        is_warmup = index < args.warmup or learning_shapes
        (warmup if is_warmup else timed).append(report)
        if args.warmup or args.repetitions > 1:
            kind = "warmup" if is_warmup else "timed"
            print(json.dumps({"run": index + 1, "kind": kind, "seconds": report["seconds"],
                              "outcomes": report["outcomes"], "compiles": compiles}), flush=True)
        if len(timed) == args.repetitions:
            break
    if len(timed) != args.repetitions:
        raise RuntimeError("native arena did not stabilize to warmed graphs")
    final = timed[-1]
    if args.warmup or args.repetitions > 1:
        def run_summary(row):
            return {
                **{key: value for key, value in row.items() if key not in ("rows", "rust_timings")},
                "game_results": arena_game_results(row["rows"]),
            }

        timings = [row["seconds"] for row in timed]
        return {
            **final,
            "warmup_runs": [run_summary(row) for row in warmup],
            "timed_runs": [run_summary(row) for row in timed],
            "timed_median_seconds": statistics.median(timings),
            "timed_min_seconds": min(timings),
            "timed_max_seconds": max(timings),
            "repeated_rows_identical": all(row["rows"] == final["rows"] for row in [*warmup, *timed]),
        }
    return final


def profile_saved_batches(roots, request):
    sizes = (8, 16, 64)
    root_ids = [row["id"] for row in roots[:max(sizes)]]
    if len(root_ids) != max(sizes):
        raise ValueError("fixed-size profiling requires at least 64 saved starts")
    batches = []
    samples_per_batch = 10
    for size in sizes:
        samples = []
        native_wait = 0.
        for offset in range(0, len(root_ids), size):
            request("begin", roots=root_ids[offset:offset + size])
            request("native_plan")
            request("native_search")
            before = request("native_timings")
            for _ in range(samples_per_batch):
                start = time.monotonic()
                request("native_search")
                samples.append(1000 * (time.monotonic() - start))
            measured = metal_delta(request("native_timings"), before)
            if measured["compiles"] or measured["sequence_dispatches"] != samples_per_batch:
                raise RuntimeError("fixed-size search did not use one warmed sequence dispatch")
            native_wait += measured["wait_seconds"]
        batches.append({"boards": size, "samples": len(samples), "median_wall_ms": statistics.median(samples),
                        "p90_wall_ms": statistics.quantiles(samples, n=10, method="inclusive")[-1],
                        "mean_native_wait_ms": 1000 * native_wait / len(samples)})
    return {"root_ids": root_ids, "batches": batches}


def validate_balanced_panel(panel, roots):
    if panel["schema"] != BALANCED_SCHEMA:
        raise ValueError("unknown balanced audit panel schema")
    entries = panel["rows"]
    indexed = {row["id"]: row for row in roots}
    if len({row["id"] for row in entries}) != len(entries):
        raise ValueError("balanced audit repeats a start")
    if Counter(row["goal"]["kind"] for row in entries) != dict.fromkeys(range(len(GOAL_NAMES)), panel["per_goal"]):
        raise ValueError("balanced audit has different goal counts")
    for row in entries:
        root = indexed.get(row["id"], {})
        if any(root.get(field) != row[field] for field in ("seed", "turn", "seat")):
            raise ValueError("balanced audit root differs from the source archive")
    return entries


def play_saved_turns(request, expected):
    """Play each saved own turn with the real actor and execution guards."""
    pending = set(expected)
    complete = {}
    for _ in range(128):
        rows = request("arena_native_step", single_move=False, stop_after_turn=True)
        if [row["id"] for row in rows] != expected:
            raise ValueError("saved turn execution changed the root order")
        for row in rows:
            root_id = row["id"]
            if root_id not in pending:
                continue
            if row.get("applied", 0) <= 0:
                raise RuntimeError(f"native decision made no real progress at saved root {root_id}")
            if row["turn_done"]:
                if "achieved" not in row or "progress" not in row:
                    raise ValueError(f"native own-turn result is incomplete at saved root {root_id}")
                pending.remove(root_id)
                complete[root_id] = row
        if not pending:
            return [complete[root_id] for root_id in expected]
    raise RuntimeError("saved own turn exceeded the native action guard")


def audit(args, request, roots):
    exact = args.variant == "audit-exact"
    balanced = args.audit_panel is not None
    if balanced:
        roots = validate_balanced_panel(json.loads(args.audit_panel.read_text()), request("dense_roots"))
    device = args.device if exact else "cpu"
    model = load(args.checkpoint, device)[0]
    stats = Counter()
    value_error = 0.
    examples = []
    start = time.monotonic()
    for i in range(0, len(roots), args.batch):
        block = roots[i:i + args.batch]
        boards = request("begin", roots=[row["id"] for row in block])
        h, z = encode(model, boards, device)
        catalogs = [board["goals"] for board in boards]
        forced = None
        if balanced:
            forced = [row["goal_index"] for row in block]
            for row, board, index in zip(block, boards, forced, strict=True):
                if board["goals"][index] != row["goal"] or board["goal_progress"][index] != row["start_progress"]:
                    raise ValueError("balanced audit goal or initial progress differs from the manifest")
        if exact:
            chosen, goals, targets = select_goals(
                model, h, z, catalogs if forced is None else [[row["goal"]] for row in block], UNPROFILED)
            if forced is not None:
                chosen = forced
            request("goals", choices=chosen)
            moves = [board["moves"] for board in boards]
            first = actor_orders(model, h, z, goals, targets, moves, PATHS, bucket=args.tensor_bucket)
            _, diag = search(request, model, h, z, goals, targets, list(range(len(boards))),
                             moves, first, DEPTH, bucket=args.tensor_bucket, record_paths=True)
            paths = [row["paths"] for row in diag]
        else:
            chosen = request("native_plan", choices=forced) if balanced else request("native_plan")
            if balanced and chosen != forced:
                raise ValueError("native planner did not return the requested goals")
            paths = request("native_search")
        truth = request("audit_many", sequences=[[path["moves"] for path in choices] for choices in paths],
                        reply=args.audit_reply)
        if not exact:
            owners = [j for j, choices in enumerate(paths) for _ in choices]
            flat = [path for choices in paths for path in choices]
            goals = torch.tensor([goal_codes([board["goals"][index]])[0]
                                  for board, index in zip(boards, chosen, strict=True)])[owners]
            h, z = h[owners], z[owners]
            for depth in range(args.search_depth):
                moves = [path["moves"][depth:depth + 1] for path in flat]
                h, z = transitions(model, h, z, moves, [0 if move else None for move in moves])
            raw, economy, _ = model.decode(h, z)
            progress = goal_progress(raw, economy, goals).tolist()
            values = model.value(z).tanh().flatten().tolist()
            stats["endpoint_parity_paths"] += len(flat)
            stats["endpoint_progress_matches"] += sum(
                score == path["progress"] for score, path in zip(progress, flat, strict=True))
            value_error = max(value_error, *(abs(value - path["value"])
                                             for value, path in zip(values, flat, strict=True)))
        played = play_saved_turns(request, [row["id"] for row in block]) if args.audit_turn else [None] * len(block)
        for root, board, index, candidates, outcomes, turn in zip(
                block, boards, chosen, paths, truth, played, strict=True):
            goal = board["goals"][index]
            kind = GOAL_NAMES[goal["kind"]]
            legal_codes = {tuple(code) for code in board["moves"]}
            first_actions = {tuple(path["moves"][0]) for path in candidates}
            if len(candidates) != min(args.search_width, len(legal_codes)) or len(first_actions) != len(candidates):
                raise ValueError("audit did not propose distinct paths across the legal first-action choices")
            measured = []
            for k, (path, outcome) in enumerate(zip(candidates, outcomes, strict=True)):
                if board["moves"][path["root_index"]] != path["moves"][0]:
                    raise ValueError("native first action differs from the legal list")
                completed = (outcome["legal_prefix"] == outcome["length"]
                             and fulfilled(goal["kind"], outcome["end_progress"]))
                measured.append({**path, **outcome, "fulfilled": completed})
                for scope in ("all", "chosen") if k == 0 else ("all",):
                    stats[f"{kind}_{scope}_paths"] += 1
                    stats[f"{kind}_{scope}_fully_legal"] += outcome["legal_prefix"] == outcome["length"]
                    stats[f"{kind}_{scope}_replayed_plies"] += outcome["legal_prefix"]
                    stats[f"{kind}_{scope}_proposed_plies"] += outcome["length"]
                    stats[f"{kind}_{scope}_legal_prefix_{outcome['legal_prefix']}"] += 1
                    stats[f"{kind}_{scope}_fulfilled"] += completed
            stats[f"{kind}_turns"] += 1
            stats[f"{kind}_any_fulfilled"] += any(path["fulfilled"] for path in measured)
            example = {**root, "goal": goal, "paths": measured}
            if turn is not None:
                if turn["achieved"] != fulfilled(goal["kind"], turn["progress"]):
                    raise ValueError("native own-turn goal result disagrees with exact progress")
                example["played_turn"] = turn
            examples.append(example)
    result = {"variant": args.variant, "seconds": time.monotonic() - start, "roots": len(roots),
              "counts": stats, "rows": examples, "sequence_metrics": replay_metrics(examples, args.search_depth),
              "audit_reply": args.audit_reply, "search_width": args.search_width,
              "search_depth": args.search_depth}
    if not exact:
        result.update(max_endpoint_value_error=value_error, metal_timings=request("native_timings"))
    if args.profile_saved_batches:
        result["fixed_batch_profile"] = profile_saved_batches(roots, request)
    if args.audit_reference is not None:
        reference = json.loads(args.audit_reference.read_text())
        if [start_key(row) for row in examples] != [start_key(row) for row in reference["rows"]]:
            raise ValueError("audit did not reproduce every archived root and assigned goal")
    return result


def artifact_identities(args):
    paths = {"engine": args.engine}
    if args.variant != "plain-strategist":
        paths["checkpoint"] = args.checkpoint
    if args.variant in ("strategist", "latent", "audit"):
        paths["metal_manifest"] = args.metal_weights / "metal_manifest.json"
        paths["metal_weights"] = args.metal_weights / "metal_weights.safetensors"
    if args.variant in ("latent", "audit"):
        for role in ("proposal", "sequence_generator", "sequence_refiner"):
            value = os.getenv(f"POLYFISH_LATENT_{role.upper()}")
            if value:
                paths[role] = Path(value)
        for role in ("sequence_scorer", "sequence_calibration", "root_ranker"):
            value = os.getenv(f"POLYFISH_PILOT_{role.upper()}")
            if value:
                paths[role] = Path(value)
    for role, path in (("seed_manifest", args.seed_file), ("actor_chunks_split", args.actor_chunks_split),
                       ("audit_panel", args.audit_panel),
                       ("audit_reference", args.audit_reference)):
        if path is not None:
            paths[role] = path
    return {role: file_identity(path) for role, path in paths.items()}


def file_identity(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": digest}


def arena_inputs(args, artifacts):
    platform_id = {"system": platform.system(), "version": platform.version(), "machine": platform.machine()}
    if platform_id["system"] == "Darwin":
        profile = subprocess.check_output(["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"], text=True)
        hardware = json.loads(profile)["SPHardwareDataType"][0]
        platform_id.update({key: hardware.get(key) for key in ("machine_model", "chip_type", "number_processors")})
    return {
        "schema": ARENA_INPUT_SCHEMA,
        "config": {field: getattr(args, arg) for field, arg in ARENA_CONFIG_FIELDS.items()},
        "artifacts": artifacts,
        "driver": {"arena": file_identity(Path(__file__)),
                   "protocol": file_identity(Path(__file__).with_name("world_pilot_actor_search.py")),
                   "python": sys.version, "torch": str(torch.__version__), **platform_id},
        "environment": {key: hashlib.sha256(os.fsencode(value)).hexdigest()
                        for key, value in os.environ.items() if key.startswith(ARENA_ENV_PREFIXES)},
    }


def load_routine_baseline(path, inputs, args):
    try:
        archived = json.loads(path.read_bytes())
        report = archived.get("arena", archived)
        recorded = report.get("arena_inputs")
        if not recorded or recorded.get("schema") != ARENA_INPUT_SCHEMA:
            return None, "baseline is missing current input provenance"
        if recorded != inputs:
            changed = [key for key, value in inputs.items() if recorded.get(key) != value]
            return None, f"baseline inputs changed ({', '.join(changed)})"
        execution = report["arena_execution"]
        if execution["mode"] != "routine" or execution["timing"] != "cold":
            return None, "baseline does not contain a complete cold routine pass"
        if any(report[field] != value for field, value in inputs["config"].items()):
            return None, "baseline result configuration differs from its inputs"
        seeds = (range(args.base_seed, args.base_seed + args.maps) if args.seed_file is None else
                 [row["seed"] for row in json.loads(args.seed_file.read_text())["seeds"][:args.maps]])
        expected = Counter((seed, seat) for seed in seeds for seat in (1, 2))
        rows = report["rows"]
        if (len(rows) != report["games"] or len(rows) != 2 * args.maps
                or not all(row["terminal"] for row in rows)
                or Counter((row["seed"], row["seat"]) for row in rows) != expected
                or Counter(str(row["outcome"]) for row in rows) != report["outcomes"]):
            return None, "baseline is missing complete paired outcomes"
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return None, "baseline could not be read as a complete arena result"
    return report, None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("strategist", "plain-strategist", "exact", "latent",
                                             "audit", "audit-exact"), required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metal-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maps", type=int, default=256)
    parser.add_argument("--base-seed", type=int, default=92370000)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--opponent", choices=("strategist", "greedy"), default="strategist")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--tensor-bucket", type=int, default=0,
                        help="pad exact-search actor candidates to reduce MPS shape recompilation")
    parser.add_argument("--single-move", action="store_true")
    parser.add_argument("--warmup", type=int, default=0, help="run complete untimed arenas before measurement")
    parser.add_argument("--repetitions", type=int, default=1, help="reuse the same evaluator for timed arenas")
    parser.add_argument("--require-warmed", action="store_true", help="time only arenas with warmed native graphs")
    parser.add_argument("--reuse-routine-arena", type=Path,
                        help="reuse a complete cold latent arena if all recorded inputs match")
    parser.add_argument("--audit-reply", action="store_true", help="replay one fixed opponent reply after each prefix")
    parser.add_argument("--audit-turn", action="store_true", help="play the selected own turn with the native actor")
    parser.add_argument("--profile-saved-batches", action="store_true", help="time warmed native search on saved starts")
    parser.add_argument("--replay-input", type=Path)
    parser.add_argument("--seed-file", type=Path)
    parser.add_argument("--actor-chunks-split", type=Path, help="capture real own turns using only training seeds")
    parser.add_argument("--actor-chunks-output", type=Path, help="write the captured moves as exact chunk shards")
    parser.add_argument("--self-play-temperature", type=float, default=0.,
                        help="sample the legal roots during training capture")
    parser.add_argument("--self-play-sampling-seed", type=int, default=0)
    parser.add_argument("--search-width", type=int,
                        help="maximum distinct legal roots per native search (default: 12)")
    parser.add_argument("--search-depth", type=int, default=DEPTH,
                        help="maximum imagined actions per path, including the root (default: 5)")
    audit_panel = parser.add_mutually_exclusive_group()
    audit_panel.add_argument("--audit-panel", type=Path, help="use the fixed balanced start and goal manifest")
    audit_panel.add_argument("--audit-reference", type=Path, help="verify archived starts and planner-selected goals")
    args = parser.parse_args()
    native_search = args.variant in ("latent", "audit")
    if args.search_width is None:
        args.search_width = NATIVE_SEARCH_WIDTH if native_search else PATHS
    ranked = os.getenv(RANKED_FOLLOWUPS_ENV, "0")
    if not ranked.isascii() or not ranked.isdecimal() or not 0 <= int(ranked) <= 6506:
        parser.error(f"{RANKED_FOLLOWUPS_ENV} must be 0 through 6506")
    rank_width = int(ranked)
    if rank_width and (args.variant not in ("latent", "audit") or args.single_move):
        parser.error("ranked follow-ups require the native burst actor")
    if args.maps < 1 or args.batch < 1 or args.threads < 1 or args.tensor_bucket < 0:
        parser.error("maps, batch, and threads must be positive")
    if args.warmup < 0 or args.repetitions < 1:
        parser.error("warmup must be nonnegative and repetitions must be positive")
    if args.require_warmed and (args.variant not in ("strategist", "latent") or not args.warmup):
        parser.error("compilation-free measurements require a native arena and at least one warm-up")
    routine = args.warmup == 0 and args.repetitions == 1
    native_evaluation = args.variant == "latent" and args.replay_input is None and args.actor_chunks_split is None
    if args.reuse_routine_arena and (not routine or not native_evaluation):
        parser.error("--reuse-routine-arena requires one latent arena without replay or training capture")
    if args.variant.startswith("audit") and (args.replay_input is None or args.seed_file is None):
        parser.error("audit requires a replay archive and seed file")
    if (args.audit_panel or args.audit_reference) and not args.variant.startswith("audit"):
        parser.error("audit panel and reference apply to the held-out audit")
    if args.profile_saved_batches and (args.variant != "audit" or args.batch < 64 or args.audit_panel):
        parser.error("fixed-size profiling uses the original native audit starts and a batch cap of at least 64")
    if args.audit_turn and args.variant != "audit":
        parser.error("own-turn execution applies only to native audits")
    if args.actor_chunks_split is not None or args.actor_chunks_output is not None:
        if (args.variant != "latent" or args.actor_chunks_split is None or args.actor_chunks_output is None
                or args.seed_file is None or args.warmup or args.repetitions != 1):
            parser.error("actor chunk capture requires one native arena, a seed file, a split and a shard directory")
    if not math.isfinite(args.self_play_temperature) or args.self_play_temperature < 0:
        parser.error("self-play temperature must be finite and nonnegative")
    if args.self_play_temperature and args.actor_chunks_split is None:
        parser.error("self-play temperature requires actor chunk capture")
    if not 0 <= args.self_play_sampling_seed < 2**64:
        parser.error("self-play sampling seed must be an unsigned 64-bit integer")
    if args.variant in ("exact", "audit-exact"):
        require_device(args.device)
    if not 1 <= args.search_width <= MAX_SEARCH_WIDTH or not 1 <= args.search_depth <= MAX_SEARCH_DEPTH:
        parser.error(f"search width must be 1 through {MAX_SEARCH_WIDTH} and depth 1 through {MAX_SEARCH_DEPTH}")
    custom_search = (args.search_width, args.search_depth) != (NATIVE_SEARCH_WIDTH, DEPTH)
    if not native_search and (args.search_width, args.search_depth) != (PATHS, DEPTH):
        parser.error("custom search width or depth requires the native latent arena or audit")
    if rank_width and args.actor_chunks_split is not None and args.search_depth > DEPTH:
        parser.error("ranked actor capture uses five-action training chunks")
    torch.set_num_threads(4)
    command = [str(args.engine.resolve()), "graph-actor-search-probe",
               "--games", str(args.maps), "--max-turns", str(args.max_turns),
               "--base-seed", str(args.base_seed), "--native-workers", str(args.threads),
               "--native-batch-size", str(args.batch), "--fixed-policy", args.opponent]
    if args.variant in ("strategist", "latent", "audit"):
        command += ["--native-model", str(args.metal_weights.resolve()), "--model", str(args.checkpoint.resolve())]
    if native_search and custom_search:
        command += ["--search-width", str(args.search_width), "--search-depth", str(args.search_depth)]
    if args.replay_input is not None:
        command += ["--replay-input", str(args.replay_input.resolve())]
    if args.seed_file is not None:
        command += ["--seed-file", str(args.seed_file.resolve())]
    if args.actor_chunks_split is not None:
        command += ["--actor-chunks-split", str(args.actor_chunks_split.resolve()),
                    "--output", str(args.actor_chunks_output.resolve()),
                    "--self-play-temperature", str(args.self_play_temperature),
                    "--self-play-sampling-seed", str(args.self_play_sampling_seed)]
    identities = artifact_identities(args)
    inputs = arena_inputs(args, identities) if native_evaluation else None
    report, miss = None, None
    if args.reuse_routine_arena:
        report, miss = load_routine_baseline(args.reuse_routine_arena, inputs, args)
        print(f"Arena baseline {args.reuse_routine_arena}: {miss or 'reusing matching cold result'}", flush=True)
    execution = {"mode": "routine" if routine else "throughput",
                 "timing": "cold" if routine else "warmed" if args.require_warmed else "mixed",
                 "source": "cached" if report is not None else "fresh"}
    if args.reuse_routine_arena:
        execution["baseline"] = str(args.reuse_routine_arena.resolve())
    if miss:
        execution["cache_miss"] = miss
    if report is None:
        with engine_session(command) as (request, roots):
            report = audit(args, request, roots) if args.variant.startswith("audit") else repeated_arena(args, request)
        if inputs and artifact_identities(args) != identities:
            raise RuntimeError("arena artifacts changed during evaluation")
    if inputs:
        report["arena_inputs"] = inputs
        report["arena_execution"] = execution
    report["artifacts"] = identities
    if args.actor_chunks_split is not None:
        report["self_play_sampling"] = {"temperature": args.self_play_temperature,
                                        "seed": args.self_play_sampling_seed}
    report["end_turn_treatment"] = {
        "defer_execution": os.getenv(DEFER_END_TURN_ENV) == "1",
        "mask_followups": os.getenv(MASK_END_TURN_ENV) == "1",
    }
    if rank_width:
        report["ranked_followup_width"] = rank_width
    if os.getenv("POLYFISH_PILOT_A1_DRAFT") == "1":
        report["a1_draft"] = {"repair_passes": int(os.getenv("POLYFISH_PILOT_STAGED_SEQUENCE_PASSES", "0")),
                              "unguided": os.getenv("POLYFISH_PILOT_UNGUIDED_REPAIR") == "1",
                              "diagnostic": os.getenv("POLYFISH_PILOT_A1_REPAIR_DIAGNOSTIC") == "1"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in (
        "rows", "rust_timings", "metal_timings", "sequence_metrics", "timed_runs", "warmup_runs",
        "arena_inputs",
    )}))


if __name__ == "__main__":
    main()
