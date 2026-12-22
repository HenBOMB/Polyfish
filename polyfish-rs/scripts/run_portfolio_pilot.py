"""Play or collect the isolated, multi-order world-model pilot."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import subprocess
import time

import torch

from run_action_sequence_experiment import ENGINE_DIR, clean_env
from world_pilot_actor_search import receive
from world_pilot_latent_arena import encode
from world_pilot_portfolio_model import MAX_ORDERS, ORDER_KINDS


@contextmanager
def engine(args):
    command = [str(args.engine), "graph-portfolio", "--games", str(args.games),
               "--base-seed", str(args.seed), "--max-turns", str(args.turns),
               "--native-workers", str(args.workers), "--fixed-policy", args.opponent]
    if args.seed_file:
        command.extend(("--seed-file", str(args.seed_file)))
    if args.data:
        command.extend(("--output", str(args.data)))
    with subprocess.Popen(command, cwd=ENGINE_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env=clean_env()) as process:
        def request(operation, **fields):
            process.stdin.write(json.dumps({"op": operation, **fields}, separators=(",", ":")) + "\n")
            process.stdin.flush()
            return receive(process, op=operation)

        try:
            yield request
        finally:
            process.stdin.close()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def padded_orders(groups, device, width=None):
    if width is None:
        width = max(1, max(map(len, groups), default=0))
    tensors, masks = [], []
    for orders in groups:
        padding = width - len(orders)
        if padding < 0:
            raise ValueError("the order set exceeds the model capacity")
        tensors.append([*orders, *([[0, 0, 0]] * padding)])
        masks.append([True] * len(orders) + [False] * padding)
    return (torch.tensor(tensors, dtype=torch.long, device=device),
            torch.tensor(masks, dtype=torch.bool, device=device))


def select(model, h, z, new, args):
    from world_pilot_portfolio_train import select_orders

    if args.teacher_goals:
        return [row["teacher_selected"][:args.order_cap] for row in new]
    choices = [row["candidates"] for row in new]
    device = h.device
    encoded, valid = padded_orders(choices, device)
    candidates, counts = model.propose(h, z, encoded, valid)
    if not torch.isfinite(candidates).all().item() or not torch.isfinite(counts).all().item():
        raise ValueError("portfolio proposal emitted a non-finite score")
    return [select_orders(scores, count, row, limit=args.order_cap)
            for row, scores, count in zip(choices, candidates.cpu().tolist(), counts.cpu().tolist(), strict=True)]


@torch.inference_mode()
def play(args, request):
    from world_pilot_portfolio_train import load_portfolio

    device = torch.device(args.device)
    torch.set_num_threads(4)
    model = None
    if not (args.strategist_actor and args.teacher_goals):
        model, payload = load_portfolio(args.checkpoint, device)
        args.goal_free_actor = args.goal_free_actor or payload.get("goal_free_actor", False)
    if args.goal_free_actor and (args.strategist_actor or args.teacher_goals or args.actor_ablation
                                 or args.audit_actor == "bound"):
        raise ValueError("the goal-free actor requires the standalone learned policy")
    if args.actor_fork_rate and not args.goal_free_actor:
        raise ValueError("actor continuation forks require the goal-free actor")
    rows = request("start", arena=args.mode == "arena", teacher_goals=args.teacher_goals,
                   game_mode=args.game_mode, legacy_goals=args.game_mode == "domination",
                   turn_details=args.turn_details, actor_teacher=args.label_actor,
                   actor_endpoints=args.probe_actor_endpoints, actor_audit=bool(args.audit_actor),
                   actor_audit_bound=args.audit_actor == "bound", actor_fork_rate=args.actor_fork_rate)
    rng = random.Random(args.seed)
    targets = {}
    for _ in range(256 * (args.turns + 1)):
        live = [idx for idx, row in enumerate(rows) if not row["terminal"]]
        if not live:
            return request("finish") if args.turn_details or args.audit_actor else rows
        active = [rows[idx] for idx in live]
        if args.strategist_actor:
            if not all(row["fresh"] for row in active):
                raise ValueError("the Strategist executor requires a fresh turn")
            h, z = (None, None) if args.teacher_goals else encode(model.core, active, device)
            plans = [None] * len(rows)
            for idx, plan in zip(live, select(model, h, z, active, args), strict=True):
                plans[idx] = plan
            rows = request("execute", plans=plans)
            continue
        h, z = encode(model.core, active, device)
        fresh = [idx for idx, row in enumerate(active) if row["fresh"]]
        selection = {idx: [] for idx in fresh} if args.goal_free_actor else {}
        if fresh and not args.goal_free_actor:
            indexes = torch.tensor(fresh, dtype=torch.long, device=device)
            new = [active[idx] for idx in fresh]
            plans = select(model, h[indexes], z[indexes], new, args)
            root_orders = [[row["candidates"][i] for i in plan] for row, plan in zip(new, plans, strict=True)]
            orders, mask = padded_orders(root_orders, device, MAX_ORDERS)
            if args.actor_ablation == "forecast":
                turn_end_targets = z[indexes]
            else:
                _, turn_end_targets, _, _ = model.forecast(h[indexes], z[indexes], orders, mask)
            for idx, plan, orders_i, target in zip(fresh, plans, root_orders, turn_end_targets, strict=True):
                selection[idx] = plan
                active[idx]["orders"] = orders_i
                active[idx]["active"] = [True] * len(orders_i)
                targets[live[idx]] = target
        sizes = [len(row["legal"]) for row in active]
        moves = torch.tensor([code for row in active for code in row["legal"]], device=device)
        owners = torch.tensor([idx for idx, size in enumerate(sizes) for _ in range(size)], device=device)
        if args.goal_free_actor:
            policy_inputs = model.goal_free_inputs(h, z, moves, owners)
        else:
            order_tensor, valid = padded_orders([row["orders"] for row in active], device, MAX_ORDERS)
            outstanding = torch.tensor([row["active"] + [False] * (MAX_ORDERS - len(row["active"]))
                                        for row in active], dtype=torch.bool, device=device)
            if args.actor_ablation == "goals":
                outstanding.zero_()
            policy_inputs = model.policy_inputs(
                h, z, order_tensor, valid & outstanding, torch.stack([targets[idx] for idx in live]),
                moves, owners, fast_delta=args.actor_ablation != "fast")
        scores = model.core.actor(policy_inputs).flatten()
        if args.audit_actor:
            future = policy_inputs[:, model.core.latent:2 * model.core.latent]
            value_scores = model.core.value(future).tanh().flatten().cpu().split(sizes)
        if not torch.isfinite(scores).all().item():
            raise ValueError("portfolio actor emitted a non-finite score")
        logits = list(scores.cpu().split(sizes))
        commands = [None] * len(rows)
        for offset, idx in enumerate(live):
            values = logits[offset]
            if args.temperature > 0 and args.mode == "self-play":
                probabilities = (values / args.temperature).softmax(0).tolist()
                choice = rng.choices(range(len(values)), weights=probabilities, k=1)[0]
            else:
                choice = int(values.argmax())
            commands[idx] = {"plan": selection.get(offset), "action": choice}
            if args.audit_actor:
                commands[idx]["audit_scores"] = [values.tolist(), value_scores[offset].tolist()]
        rows = request("step", commands=commands)
    raise ValueError("portfolio match exceeded the action guard")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--mode", choices=("teacher", "teacher-arena", "plain-arena", "self-play", "arena"),
                        required=True)
    parser.add_argument("--game-mode", choices=("might", "domination"), default="domination")
    parser.add_argument("--opponent", choices=("strategist", "greedy"), default="strategist")
    parser.add_argument("--data", type=lambda path: Path(path).resolve())
    parser.add_argument("--checkpoint", type=lambda path: Path(path).resolve())
    parser.add_argument("--report", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--seed-file", type=lambda path: Path(path).resolve())
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--order-cap", type=int, choices=range(1, MAX_ORDERS + 1), default=MAX_ORDERS)
    parser.add_argument("--map-size", type=int, choices=(11, 14), default=11)
    parser.add_argument("--turn-details", action="store_true", help="include each played turn's orders and outcomes")
    parser.add_argument("--funding-demos", action="store_true",
                        help="have the teacher carry an underfunded tech through one income payment")
    parser.add_argument("--teacher-goals", action="store_true")
    parser.add_argument("--strategist-actor", action="store_true",
                        help="execute the whole portfolio turn deterministically in Rust")
    parser.add_argument("--goal-free-actor", action="store_true",
                        help="score legal moves from the current board alone")
    parser.add_argument("--label-actor", choices=("guarded", "bound", "plain"),
                        help="record a Strategist legal-move label alongside each learner move")
    parser.add_argument("--probe-actor-endpoints", action="store_true",
                        help="record exact one-move outcomes for nonpass disagreements")
    parser.add_argument("--actor-fork-rate", type=int,
                        help="sample one in N nonforced decisions for exact Strategist continuations")
    parser.add_argument("--audit-actor", choices=("plain", "bound"), nargs="?", const="plain",
                        help="record ranks against plain or goal-bound Strategist and replay one disagreement per game")
    parser.add_argument("--actor-ablation", choices=("fast", "forecast", "goals"),
                        help="mask one input to the learned actor for arena diagnostics")
    parser.add_argument("--temperature", type=float, default=0.5)
    args = parser.parse_args()
    if min(args.games, args.turns, args.workers) < 1:
        parser.error("games, turns and workers must be positive")
    if args.opponent != "strategist" and not args.mode.endswith("arena"):
        parser.error("--opponent is only used in arena modes")
    strategist = args.mode in ("teacher", "teacher-arena", "plain-arena")
    if strategist and args.goal_free_actor:
        parser.error("--goal-free-actor requires learned play")
    if not strategist and args.map_size != 11:
        parser.error("14×14 maps require a Strategist mode")
    if args.map_size == 14 and args.data is not None:
        parser.error("packed training traces require 11×11 boards")
    if args.funding_demos and (args.mode != "teacher" or args.data is None):
        parser.error("--funding-demos requires teacher trace collection")
    if (args.mode == "self-play" or args.mode == "teacher" and args.map_size == 11) and args.data is None:
        parser.error("collection needs --data")
    if args.strategist_actor and strategist:
        parser.error("--strategist-actor requires a portfolio arena or self-play")
    if args.label_actor and (args.mode != "self-play" or args.strategist_actor):
        parser.error("--label-actor requires learned-actor self-play trace collection")
    if args.probe_actor_endpoints and not args.label_actor:
        parser.error("--probe-actor-endpoints requires --label-actor")
    if args.actor_fork_rate is not None and (args.actor_fork_rate < 1 or args.label_actor != "plain"):
        parser.error("--actor-fork-rate requires a positive rate and plain Strategist labels")
    if args.audit_actor and (args.mode != "arena" or args.strategist_actor or args.opponent != "strategist"):
        parser.error("--audit-actor requires a learned actor against Strategist")
    if args.audit_actor == "bound" and args.actor_ablation == "goals":
        parser.error("the bound comparison requires goals on both actors")
    if args.actor_ablation and (args.mode != "arena" or args.strategist_actor):
        parser.error("--actor-ablation requires a learned-actor arena")
    if (args.mode in ("self-play", "arena") and args.checkpoint is None
            and not (args.strategist_actor and args.teacher_goals)):
        parser.error("learned play needs --checkpoint")
    started = time.monotonic()
    with engine(args) as request:
        if strategist:
            rows = request("teach", arena=args.mode != "teacher", plain=args.mode == "plain-arena",
                           game_mode=args.game_mode, legacy_goals=args.game_mode == "domination",
                           map_size=args.map_size, order_cap=args.order_cap, turn_details=args.turn_details,
                           funding_demos=args.funding_demos)
        else:
            rows = play(args, request)
    maps = {row["seed"] for row in rows}
    arena = args.mode.endswith("arena")
    if len(maps) != args.games or len(rows) != args.games * (2 if arena else 1):
        raise ValueError("portfolio run ended with missing games or seats")
    if any(row["board_size"] != args.map_size for row in rows):
        raise ValueError("portfolio engine played on the wrong board size")
    if arena and any(row["opponent"] != args.opponent for row in rows):
        raise ValueError("portfolio engine used the wrong arena opponent")
    order_kinds = ORDER_KINDS + (args.game_mode == "might")
    totals = {"turns": 0, "actions": 0, "actor_labels": 0, "actor_disagreements": 0,
              "actor_endpoint_pairs": 0, "funding_progressed": 0,
              "orders": [0] * order_kinds, "met": [0] * order_kinds, "witnessed_met": [0] * order_kinds,
              "turns_by_count": [0] * (MAX_ORDERS + 1), "all_met_by_count": [0] * (MAX_ORDERS + 1),
              "required_by_count": [0] * (MAX_ORDERS + 1), "all_required_met_by_count": [0] * (MAX_ORDERS + 1)}
    for row in rows:
        for key in ("turns", "actions", "actor_labels", "actor_disagreements", "actor_endpoint_pairs",
                    "funding_progressed"):
            totals[key] += row["metrics"][key]
        for key in ("actor_fork_roots", "actor_fork_branches", "actor_decisive_forks"):
            totals[key] = totals.get(key, 0) + row["metrics"].get(key, 0)
        for key in ("orders", "met", "witnessed_met", "turns_by_count", "all_met_by_count",
                    "required_by_count", "all_required_met_by_count"):
            totals[key] = [left + right for left, right in zip(totals[key], row["metrics"][key], strict=True)]
    report = {"mode": args.mode, "games": len(rows), "maps": len(maps), "seconds": time.monotonic() - started,
              "game_mode": args.game_mode,
              "map_size": args.map_size, "map_type": "drylands", "max_turns": args.turns,
              "funding_demos": args.funding_demos,
              "strategist_actor": args.strategist_actor,
              "actor_teacher": args.label_actor,
              "actor_endpoints": args.probe_actor_endpoints,
              "actor_audit": args.audit_actor,
              "goal_free_actor": args.goal_free_actor,
              "actor_fork_rate": args.actor_fork_rate,
              "actor_ablation": args.actor_ablation,
              "order_cap": args.order_cap, "teacher_goals": args.teacher_goals, **totals}
    if arena:
        report["opponent"] = args.opponent
        report["wins"] = sum(row["results"][row["seat"] - 1] > 0 for row in rows)
        report["draws"] = sum(row["results"][row["seat"] - 1] == 0 for row in rows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({**report, "rows": rows}, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
