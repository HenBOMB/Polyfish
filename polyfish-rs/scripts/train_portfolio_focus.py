"""Compare matched head-only imitation passes with and without focused sampling."""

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
from world_pilot_portfolio_credit import action_code, saving_pairs, served_kind
from world_pilot_portfolio_model import SAVE_FOR_TECH
from world_pilot_portfolio_train import (
    END_TURN, forward_batch, game_turns, load_portfolio, policy_scores, positive_int,
    proposal_loss, sample_turns, select_orders, trace_paths,
)


CAPTURE = 0
MOVES_PER_TURN = 3
MAX_FOCUS_PER_KIND = 256


def focus_move_indices(row):
    orders = [row["candidates"][i] for i in row["selected"]]
    required = [not initial for initial in row["initially_met"]]
    proof = [i for i, move in enumerate(row["moves"]) if move["served"] is not None
             and required[move["served"]] and row["completed"][move["served"]]]
    captures = [i for i in proof if served_kind(row, row["moves"][i]) == CAPTURE]
    research = [i for i, move in enumerate(row["moves"]) if served_kind(row, move) == SAVE_FOR_TECH]
    later_spatial = [i for i in proof if row["moves"][i]["served"] > 0
                     and orders[row["moves"][i]["served"]][0] != SAVE_FOR_TECH]
    if captures:
        yield "capture", captures[:1]
    if sum(required) >= 4 and len({row["moves"][i]["served"] for i in proof}) >= 3 and later_spatial:
        yield "wide", later_spatial[:1]
    if research:
        yield "research", research[-1:]


def trim(row, rng, required=()):
    others = [i for i in range(len(row["moves"])) if i not in required]
    chosen = sorted([*required, *rng.sample(others, min(len(others), MOVES_PER_TURN - len(required)))])
    return {**{key: row[key] for key in ("seed", "seat", "turn", "start", "selected", "candidates")},
            "moves": [row["moves"][i] for i in chosen]}


def add_saving_examples(rows, pool, available, rng):
    for first, following in saving_pairs(rows):
        closing = len(first["moves"]) - 1
        purchases = [i for i, move in enumerate(following["moves"])
                     if served_kind(following, move) == SAVE_FOR_TECH]
        if action_code(first["moves"][closing])[0] != END_TURN or not purchases:
            continue
        available["save"] += 1
        position = rng.randrange(available["save"])
        if len(pool) < MAX_FOCUS_PER_KIND:
            pool.append((trim(first, rng, [closing]), trim(following, rng, purchases[-1:])))
        elif position < MAX_FOCUS_PER_KIND:
            pool[position] = (trim(first, rng, [closing]), trim(following, rng, purchases[-1:]))


def collect_focus(paths, rng, saving_paths):
    pools = {tag: [] for tag in ("capture", "wide", "research", "save")}
    available = Counter()
    for seed, path in paths:
        rows = game_turns(path, seed)
        add_saving_examples(rows, pools["save"], available, rng)
        for row in rows:
            for tag, required in focus_move_indices(row):
                available[tag] += 1
                pool = pools[tag]
                position = rng.randrange(available[tag])
                if len(pool) < MAX_FOCUS_PER_KIND:
                    pool.append(trim(row, rng, required))
                elif position < MAX_FOCUS_PER_KIND:
                    pool[position] = trim(row, rng, required)
    for seed, path in saving_paths:
        add_saving_examples(game_turns(path, seed), pools["save"], available, rng)
    if any(not pools[tag] for tag in ("capture", "wide", "research")):
        raise ValueError(f"focused teacher corpus lacks a category: {available}")
    return pools, available


def cycle_examples(examples, rng):
    while True:
        yield from rng.sample(examples, len(examples))


def batches(paths, pools, updates, seed):
    uniform = sample_turns(paths, random.Random(seed))
    rng = random.Random(seed + 1)
    if pools:
        capture, wide, research = (cycle_examples(pools[tag], random.Random(seed + offset))
                                   for offset, tag in enumerate(("capture", "wide", "research"), start=2))
        savings = iter(rng.sample(pools["save"], len(pools["save"])))
    for step in range(1, updates + 1):
        tagged = []
        if pools:
            tagged.extend((("capture", next(capture)), ("wide", next(wide)), ("wide", next(wide)),
                           ("research", next(research)), ("research", next(research))))
            bank = next(savings, None) if step % 4 == 0 else None
            if bank is not None:
                tagged.extend((("save", bank[0]), ("buy_after_saving", bank[1])))
        tagged.extend(("ordinary", trim(next(uniform), rng)) for _ in range(12 - len(tagged)))
        yield tagged


def imitation(model, rows, device):
    samples = [(i, move, action_code(move), None) for i, row in enumerate(rows) for move in row["moves"]]
    batch = forward_batch(model, rows, samples, device)
    logits, counts = model.propose(batch.root_h, batch.root_z, batch.candidates, batch.valid)
    proposal = proposal_loss(logits, counts, batch.valid, batch.selected)
    target = batch.pre[1].index_select(0, batch.move_rows)
    scores, legal, labels = policy_scores(
        model, batch.move_h, batch.move_z, batch.move_orders, batch.move_active, target, samples, device)
    return proposal, grouped_nll(scores, legal, labels).mean()


def fit(args, paths, name, pools, extra_paths):
    started = time.monotonic()
    device = torch.device(args.device)
    model, payload = load_portfolio(args.resume, device)
    model.requires_grad_(False)
    for head in (model.core.proposer, model.count_head, model.core.actor):
        head.requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    examples = Counter()
    exposures = set()
    history = []
    for step, tagged in enumerate(batches(paths, pools, args.updates, args.seed), start=1):
        rows = [row for _, row in tagged]
        examples.update(tag for tag, _ in tagged)
        exposures.update((row["seed"], row["seat"], row["turn"]) for row in rows)
        proposal, actor = imitation(model, rows, device)
        loss = proposal + actor
        cost = checked_loss_value(loss, step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 3.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"step": step, "loss": cost,
                        "proposal": float(proposal.detach()), "actor": float(actor.detach())})
        if step == 1 or step % 40 == 0 or step == args.updates:
            print(json.dumps({"arm": name, **history[-1], "seconds": time.monotonic() - started}), flush=True)
    payload.update(state=model.cpu().state_dict(),
                   train_seeds=sorted(set(payload["train_seeds"]) | {seed for seed, _ in chain(paths, extra_paths)}),
                   updates=payload["updates"] + args.updates)
    with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as pending:
        path = Path(pending.name)
    try:
        torch.save(payload, path)
        path.replace(args.output / f"{name}.pt")
    finally:
        path.unlink(missing_ok=True)
    return {"updates": args.updates, "examples_by_group": examples, "unique_example_turns": len(exposures),
            "seconds": time.monotonic() - started, "history": history}


def train(args):
    args.output.mkdir(parents=True, exist_ok=True)
    paths = trace_paths(args.teacher)
    saving_paths = trace_paths(args.bank_teacher) if args.bank_teacher else []
    pools, available = collect_focus(paths, random.Random(args.seed), saving_paths)
    if saving_paths and not pools["save"]:
        raise ValueError("the supplemental saving corpus contains no verified saving sequences")
    print(json.dumps({"games": len(paths), "focus_available": available,
                      "focus_sampled_pool": {key: len(rows) for key, rows in pools.items()}}), flush=True)
    report = {"teacher_games": len(paths), "teacher": str(args.teacher), "resume": str(args.resume),
              "extra_bank_games": len(saving_paths), "bank_teacher": str(args.bank_teacher) if saving_paths else None,
              "focus_available": available, "focus_sampled_pool": {key: len(rows) for key, rows in pools.items()},
              "device": args.device, "batch": 12, "lr": args.lr, "seed": args.seed}
    for arm, pool in (("focused", pools), ("uniform", None)):
        if arm in args.arms:
            report[arm] = fit(args, paths, arm, pool, saving_paths if pool else [])
            (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


@torch.inference_mode()
def evaluate_checkpoint(checkpoint, paths, device, saving_only):
    model, payload = load_portfolio(checkpoint, device)
    if set(payload["train_seeds"]) & {seed for seed, _ in paths}:
        raise ValueError("held-out goal evaluation overlaps training maps")
    turns = Counter()
    moves = Counter()
    by_seed = {}
    for seed, path in paths:
        tally = Counter()
        move_tally = Counter()
        rows = game_turns(path, seed)
        pairs = list(saving_pairs(rows))
        banking = {(first["seat"], first["turn"]) for first, _ in pairs}
        if saving_only:
            rows = list({(row["seat"], row["turn"]): row for row in chain.from_iterable(pairs)}.values())
            if not rows:
                continue
        stream = iter(rows)
        while group := list(islice(stream, 16)):
            samples = []
            tags = []
            for i, row in enumerate(group):
                for move in row["moves"]:
                    code = action_code(move)
                    kind = served_kind(row, move)
                    if kind is not None:
                        tag = {CAPTURE: "capture", SAVE_FOR_TECH: "research"}.get(kind, "other_spatial")
                    elif (row["seat"], row["turn"]) in banking and code[0] == END_TURN:
                        tag = "observed_bank_pass"
                    else:
                        continue
                    samples.append((i, move, code, None))
                    tags.append(tag)
            # Keep turn-level comparisons even when a group has no served moves.
            if not samples:
                samples = [(0, group[0]["moves"][0], action_code(group[0]["moves"][0]), None)]
            batch = forward_batch(model, group, samples, device)
            scores, counts = model.propose(batch.root_h, batch.root_z, batch.candidates, batch.valid)
            for row, score, count in zip(group, scores.tolist(), counts.tolist(), strict=True):
                expected = row["selected"]
                predicted = set(select_orders(score, count, row["candidates"]))
                capture = {idx for idx, met in zip(expected, row["completed"], strict=True)
                           if met and row["candidates"][idx][0] == CAPTURE}
                if expected:
                    tally.update(nonempty=1, nonempty_exact_set=predicted == set(expected))
                tally.update(turns=1, exact_count=len(expected) == len(predicted),
                             predicted_wide=len(predicted) > 3, capture_total=len(capture),
                             capture_recalled=len(capture & predicted))
                required = {idx for idx, met in zip(expected, row["initially_met"], strict=True) if not met}
                if len(required) > 3:
                    tally.update(wide=1, widened_on_wide=len(predicted) > 3,
                                 matched_four_on_wide=len(required & predicted) >= 4)
                if len(expected) <= 3:
                    tally.update(narrow=1, widened_on_narrow=len(predicted) > 3)
            if tags:
                target = batch.pre[1].index_select(0, batch.move_rows)
                actor, legal, truth = policy_scores(
                    model, batch.move_h, batch.move_z, batch.move_orders, batch.move_active, target, samples, device)
                choice = actor.masked_fill(~legal, -torch.inf).argmax(1, keepdim=True)
                hits = truth.gather(1, choice).flatten().tolist()
                for tag, hit in zip(tags, hits, strict=True):
                    move_tally[f"{tag}_tested"] += 1
                    move_tally[f"{tag}_correct"] += int(hit)
        turns.update(tally)
        moves.update(move_tally)
        by_seed[seed] = {"turns": tally, "moves": move_tally}
    return {"maps": len(by_seed), "turns": turns, "moves": moves, "by_seed": by_seed}


def evaluate(args):
    paths = trace_paths(args.validation)
    device = torch.device(args.device)
    names = Counter(path.stem for path in args.checkpoints)
    report = {}
    for path in args.checkpoints:
        name = path.stem if names[path.stem] == 1 else str(path.parent / path.stem)
        result = evaluate_checkpoint(path, paths, device, args.saving_only)
        if not result["maps"]:
            raise ValueError("the held-out panel has no matching goal examples")
        report[name] = result
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({arm: {k: v for k, v in record.items() if k != "by_seed"}
                      for arm, record in report.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="command", required=True)
    train_cli = cli.add_parser("train")
    train_cli.add_argument("--resume", type=Path, required=True)
    train_cli.add_argument("--teacher", type=Path, required=True)
    train_cli.add_argument("--bank-teacher", type=Path)
    train_cli.add_argument("--output", type=Path, required=True)
    train_cli.add_argument("--arms", nargs="+", choices=("focused", "uniform"), default=("focused", "uniform"))
    train_cli.add_argument("--updates", type=positive_int, default=224)
    train_cli.add_argument("--seed", type=int, default=96540000)
    train_cli.add_argument("--lr", type=float, default=8e-5)
    evaluate_cli = cli.add_parser("evaluate")
    evaluate_cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    evaluate_cli.add_argument("--validation", type=Path, required=True)
    evaluate_cli.add_argument("--output", type=Path, required=True)
    evaluate_cli.add_argument("--saving-only", action="store_true")
    for command in (train_cli, evaluate_cli):
        command.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(4)
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
