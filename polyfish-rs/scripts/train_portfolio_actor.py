"""Fit only the portfolio actor from Strategist corrections and teacher rehearsal."""

import argparse
from collections import Counter
from itertools import chain, islice
import json
from pathlib import Path
import random
import tempfile
import time

import torch

from world_pilot_graph_train import checked_loss_value, grouped_nll
from world_pilot_portfolio_credit import END_TURN, action_code, saving_pairs, served_kind
from world_pilot_portfolio_model import SAVE_FOR_TECH
from world_pilot_portfolio_train import (
    forward_batch, game_turns, load_portfolio, policy_scores, positive_int, sample_turns, trace_paths,
)


ATTACK, CAPTURE, RESEARCH = 1, 3, 8
MOVES_PER_TURN = 3
MAX_FOCUS_EXAMPLES = 256


def choice(move, correction):
    if len(move["legal"]) <= 1:
        return None
    if correction:
        label = move.get("teacher")
        return None if label is None else label["action"]
    return move["chosen"]


def sampled_turn(row, correction, rng, required=()):
    others = [i for i, move in enumerate(row["moves"])
              if i not in required and choice(move, correction) is not None]
    chosen = sorted([*required, *rng.sample(others, min(len(others), MOVES_PER_TURN - len(required)))])
    return {key: row[key] for key in ("seed", "seat", "turn", "start", "selected", "candidates")}, [
        (row["moves"][i], row["moves"][i]["legal"][choice(row["moves"][i], correction)]) for i in chosen
    ]


def stream(paths, correction, rng):
    for row in sample_turns(paths, rng):
        trial = sampled_turn(row, correction, rng)
        if trial[1]:
            yield trial


def action_pool(paths, rng, move_kind, *, goal_research=False):
    pool, eligible = [], 0
    for seed, path in paths:
        for row in game_turns(path, seed):
            for i, move in enumerate(row["moves"]):
                teacher = move.get("teacher")
                if teacher is None or move["legal"][teacher["action"]][0] != move_kind:
                    continue
                if goal_research:
                    slot = teacher["served"]
                    if slot is None or row["candidates"][row["selected"][slot]][0] != SAVE_FOR_TECH:
                        continue
                eligible += 1
                position = rng.randrange(eligible)
                if len(pool) < MAX_FOCUS_EXAMPLES:
                    pool.append(sampled_turn(row, True, rng, [i]))
                elif position < MAX_FOCUS_EXAMPLES:
                    pool[position] = sampled_turn(row, True, rng, [i])
    if not pool:
        raise ValueError(f"the traces contain no matching teacher actions of type {move_kind}")
    return pool, eligible


def saving_pool(paths, rng):
    pool = []
    for seed, path in paths:
        for first, following in saving_pairs(game_turns(path, seed)):
            end = len(first["moves"]) - 1
            pass_move = first["moves"][end]
            research = [i for i, move in enumerate(following["moves"])
                        if choice(move, False) is not None and served_kind(following, move) == SAVE_FOR_TECH]
            if choice(pass_move, False) is not None and action_code(pass_move)[0] == END_TURN and research:
                pool.append((sampled_turn(first, False, rng, [end]),
                             sampled_turn(following, False, rng, research[-1:])))
    return pool


def batches(sources, routes, passes, saves, seed):
    streams = {key: stream(paths, key != "rehearsal", random.Random(seed + i))
               for i, (key, paths) in enumerate(sources.items())}
    rng = random.Random(seed + 11)
    remaining = iter(rng.sample(saves, len(saves)))
    step = 0
    while True:
        step += 1
        pass_rows = 2 if passes else 0
        batch = [(key, next(streams[key]))
                 for key, count in (("guarded", 6 - pass_rows), ("bound", 2)) for _ in range(count)]
        batch.append(("route", rng.choice(routes)))
        batch.extend(("correct_pass", rng.choice(passes)) for _ in range(pass_rows))
        pair = next(remaining, None) if step % 8 == 0 else None
        if pair:
            batch.extend((("save", pair[0]), ("buy_after_saving", pair[1])))
        batch.extend(("rehearsal", next(streams["rehearsal"])) for _ in range(12 - len(batch)))
        yield batch


def policy_batch(model, examples, device):
    rows = [row for row, _ in examples]
    samples = [(i, move, desired, None) for i, (_, pairs) in enumerate(examples) for move, desired in pairs]
    batch = forward_batch(model, rows, samples, device)
    future = batch.pre[1].index_select(0, batch.move_rows)
    return (*policy_scores(model, batch.move_h, batch.move_z, batch.move_orders, batch.move_active,
                           future, samples, device), samples)


def save_checkpoint(model, payload, output):
    payload["state"] = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as pending:
        path = Path(pending.name)
    try:
        torch.save(payload, path)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)


def train(args):
    started = time.monotonic()
    sources = {"guarded": trace_paths(args.guarded), "bound": trace_paths(args.bound),
               "rehearsal": trace_paths(args.rehearsal)}
    saving_paths = trace_paths(args.saving) if args.saving else []
    routes, eligible_routes = action_pool(sources["bound"], random.Random(args.seed + 8),
                                         RESEARCH, goal_research=True)
    passes, eligible_passes = [], 0
    if args.balance_passes:
        passes, eligible_passes = action_pool(chain(sources["guarded"], sources["bound"]),
                                             random.Random(args.seed + 10), END_TURN)
    saves = saving_pool(saving_paths, random.Random(args.seed + 9))
    device = torch.device(args.device)
    model, base = load_portfolio(args.resume, device)
    model.requires_grad_(False)
    model.core.actor.requires_grad_(True)
    parameters = list(model.core.actor.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    train_seeds = sorted(set(base["train_seeds"]) |
                         {seed for seed, _ in chain(*sources.values(), saving_paths)})
    history = []
    exposure = Counter()
    move_counts = Counter()
    args.output.mkdir(parents=True, exist_ok=True)
    stages = sorted(set(args.updates))
    audit = {"games_by_source": {tag: len(paths) for tag, paths in sources.items()},
             "bank_games": len(saving_paths), "eligible_route_labels": eligible_routes,
             "route_pool_size": len(routes), "saving_pairs": len(saves), "seed": args.seed, "lr": args.lr,
             "eligible_pass_labels": eligible_passes, "pass_pool_size": len(passes),
             "resume": str(args.resume), "device": args.device, "batch": 12}
    print(json.dumps(audit), flush=True)
    for step, items in enumerate(islice(batches(sources, routes, passes, saves, args.seed), stages[-1]), 1):
        scores, legal, targets, _ = policy_batch(model, [sample for _, sample in items], device)
        loss = grouped_nll(scores, legal, targets).mean()
        cost = checked_loss_value(loss, step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 3.0, error_if_nonfinite=True)
        optimizer.step()
        for tag, (_, labels) in items:
            exposure[tag] += 1
            for _, code in labels:
                move_counts[f"{tag}/{code[0]}"] += 1
        history.append(cost)
        if step == 1 or step % 40 == 0:
            print(json.dumps({"step": step, "loss": cost, "seconds": time.monotonic() - started}), flush=True)
        if step in stages:
            save_checkpoint(model, {**base, "train_seeds": train_seeds, "updates": base["updates"] + step},
                            args.output / f"actor_{step}.pt")
    audit.update(turn_exposures=exposure, move_exposures=move_counts, losses=history,
                 seconds=time.monotonic() - started)
    (args.output / "training.json").write_text(json.dumps(audit, indent=2) + "\n")


def categories(row, move, code):
    yield "all"
    if code[0] == ATTACK:
        yield "attack"
    if code[0] == CAPTURE:
        yield "capture"
    if code[0] == RESEARCH:
        yield "research"
    if code[0] == END_TURN:
        yield "end_turn"
    if code[0] != END_TURN and action_code(move)[0] == END_TURN:
        yield "teacher_continues_after_student_pass"
    slot = move["teacher"]["served"]
    if slot is not None:
        yield "goal_serving"
        if row["candidates"][row["selected"][slot]][0] == SAVE_FOR_TECH:
            yield "goal_research"


@torch.inference_mode()
def evaluate_checkpoint(path, sources, device):
    model, payload = load_portfolio(path, device)
    result = {}
    for source, paths in sources.items():
        if set(payload["train_seeds"]) & {seed for seed, _ in paths}:
            raise ValueError("actor evaluation overlaps training maps")
        tallies = Counter()
        for seed, shard in paths:
            rows = iter(game_turns(shard, seed))
            while group := list(islice(rows, 8)):
                examples = [(row, [(move, move["legal"][move["teacher"]["action"]])
                                   for move in row["moves"] if move.get("teacher") is not None])
                            for row in group]
                examples = [example for example in examples if example[1]]
                if not examples:
                    continue
                scores, legal, targets, samples = policy_batch(model, examples, device)
                best = scores.masked_fill(~legal, -torch.inf).argmax(1, keepdim=True)
                hits = targets.gather(1, best).flatten().tolist()
                for (i, move, code, _), hit in zip(samples, hits, strict=True):
                    for category in categories(examples[i][0], move, code):
                        tallies[f"{category}_count"] += 1
                        tallies[f"{category}_correct"] += int(hit)
        if not tallies["all_count"]:
            raise ValueError(f"{source} has no held-out teacher labels")
        result[source] = tallies
    return result


def evaluate(args):
    sources = {"guarded": trace_paths(args.guarded), "bound": trace_paths(args.bound)}
    device = torch.device(args.device)
    report = {path.stem: evaluate_checkpoint(path, sources, device) for path in args.checkpoints}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="command", required=True)
    train_cli = cli.add_parser("train")
    train_cli.add_argument("--resume", type=Path, required=True)
    train_cli.add_argument("--rehearsal", type=Path, required=True)
    train_cli.add_argument("--saving", type=Path)
    train_cli.add_argument("--updates", type=positive_int, nargs="+", default=(160, 320))
    train_cli.add_argument("--seed", type=int, default=96560000)
    train_cli.add_argument("--lr", type=float, default=8e-5)
    train_cli.add_argument("--balance-passes", action="store_true",
                           help="reserve two batch rows for valid, nonforced teacher EndTurn choices")
    eval_cli = cli.add_parser("evaluate")
    eval_cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    for command in (train_cli, eval_cli):
        command.add_argument("--guarded", type=Path, required=True)
        command.add_argument("--bound", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
