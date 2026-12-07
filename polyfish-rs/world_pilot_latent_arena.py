"""Matched full-game benchmark and exact offline audit for latent move sequences."""

import argparse
import base64
import json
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

PATHS = DEPTH = 5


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


def arena(args, request):
    mode = args.variant
    model = load(args.checkpoint, args.device)[0] if mode == "exact" else None
    start = time.monotonic()
    rows = request("arena_begin", compact=True, packed=mode == "exact")
    if len(rows) != 2 * args.maps:
        raise ValueError("arena did not start both seats for every requested map")
    goals = [None] * len(rows)
    targets = [None] * len(rows)
    replans = 0
    burst_lengths = Counter()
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
                burst_lengths.update(applied)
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
              "burst_lengths": burst_lengths, "actor": actor, "rows": rows, "rust_timings": request("timings"),
              "base_seed": args.base_seed, "turn_cap": args.max_turns, "opponent": args.opponent,
              "threads": args.threads, "native_batch": args.batch, "tensor_bucket": args.tensor_bucket,
              "exact_device": args.device if mode == "exact" else None, "single_move": args.single_move}
    if mode in ("strategist", "latent"):
        report["metal_timings"] = request("native_timings")
    return report


def audit(args, request, roots):
    exact = args.variant == "audit-exact"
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
        if exact:
            chosen, goals, targets = select_goals(
                model, h, z, [board["goals"] for board in boards], UNPROFILED)
            request("goals", choices=chosen)
            moves = [board["moves"] for board in boards]
            first = actor_orders(model, h, z, goals, targets, moves, PATHS, bucket=args.tensor_bucket)
            _, diag = search(request, model, h, z, goals, targets, list(range(len(boards))),
                             moves, first, DEPTH, bucket=args.tensor_bucket, record_paths=True)
            paths = [row["paths"] for row in diag]
        else:
            chosen = request("native_plan")
            paths = request("native_search")
        truth = request("audit_many", sequences=[[path["moves"] for path in choices] for choices in paths])
        if not exact:
            owners = [j for j, choices in enumerate(paths) for _ in choices]
            flat = [path for choices in paths for path in choices]
            goals = torch.tensor([goal_codes([board["goals"][index]])[0]
                                  for board, index in zip(boards, chosen, strict=True)])[owners]
            h, z = h[owners], z[owners]
            for depth in range(DEPTH):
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
        for root, board, index, candidates, outcomes in zip(
                block, boards, chosen, paths, truth, strict=True):
            goal = board["goals"][index]
            kind = ("reach", "defend", "bank")[goal["kind"]]
            measured = []
            for k, (path, outcome) in enumerate(zip(candidates, outcomes, strict=True)):
                assert board["moves"][path["root_index"]] == path["moves"][0]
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
            examples.append({**root, "goal": goal, "paths": measured})
    result = {"variant": args.variant, "seconds": time.monotonic() - start, "roots": len(roots),
              "counts": stats, "rows": examples}
    if not exact:
        result.update(max_endpoint_value_error=value_error, metal_timings=request("native_timings"))
    return result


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
    parser.add_argument("--replay-input", type=Path)
    parser.add_argument("--seed-file", type=Path)
    args = parser.parse_args()
    if args.maps < 1 or args.batch < 1 or args.threads < 1 or args.tensor_bucket < 0:
        parser.error("maps, batch, and threads must be positive")
    if args.variant.startswith("audit") and (args.replay_input is None or args.seed_file is None):
        parser.error("audit requires a replay archive and seed file")
    if args.variant in ("exact", "audit-exact"):
        require_device(args.device)
    torch.set_num_threads(4)
    command = [str(args.engine.resolve()), "graph-actor-search-probe",
               "--games", str(args.maps), "--max-turns", str(args.max_turns),
               "--base-seed", str(args.base_seed), "--native-workers", str(args.threads),
               "--native-batch-size", str(args.batch), "--fixed-policy", args.opponent]
    if args.variant in ("strategist", "latent", "audit"):
        command += ["--native-model", str(args.metal_weights.resolve()), "--model", str(args.checkpoint.resolve())]
    if args.replay_input is not None:
        command += ["--replay-input", str(args.replay_input.resolve())]
    if args.seed_file is not None:
        command += ["--seed-file", str(args.seed_file.resolve())]
    with engine_session(command) as (request, roots):
        report = audit(args, request, roots) if args.variant.startswith("audit") else arena(args, request)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "rust_timings", "metal_timings")}))


if __name__ == "__main__":
    main()
