"""Fit the portfolio actor without a plan, from imitation or exact move forks."""

import argparse
from itertools import combinations, islice
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from train_portfolio_actor import save_checkpoint
from world_pilot_graph_train import checked_loss_value, grouped_nll
from world_pilot_portfolio_train import (
    game_turns, load_portfolio, positive_int, sample_turns, trace_paths, unpack_frames,
)


def partition(path, seed):
    paths = trace_paths(path)
    if len(paths) < 2 or len({key for key, _ in paths}) != len(paths):
        raise ValueError("need unique map seeds and at least two games")
    valid = set(random.Random(seed).sample(paths, max(1, len(paths) // 5)))
    return [item for item in paths if item not in valid], sorted(valid)


def move_examples(turns, ranking):
    for turn in turns:
        if turn["selected"]:
            raise ValueError("goal-free data must come from play with an empty plan")
        for move in turn["moves"]:
            if move.get("teacher") is None:
                continue
            forks = move.get("forks", ())
            if ranking and len({fork["result"] for fork in forks}) < 2:
                continue
            yield move


def batches(examples, size):
    while batch := list(islice(examples, size)):
        yield batch


def logits(model, batch, device):
    with torch.no_grad():
        h, z, _ = model.core.encode_packed(unpack_frames([row["before"] for row in batch], device))
        sizes = torch.tensor([len(row["legal"]) for row in batch], device=device)
        codes = torch.tensor([code for row in batch for code in row["legal"]], device=device)
        owners = torch.arange(len(batch), device=device).repeat_interleave(sizes)
        offsets = sizes.cumsum(0) - sizes
        indices = torch.arange(len(codes), device=device) - offsets[owners]
        features = model.goal_free_inputs(h, z, codes, owners)
    flat = model.core.actor(features).flatten()
    if not torch.isfinite(flat).all().item():
        raise ValueError("the goal-free actor emitted a non-finite score")
    width = max(len(row["legal"]) for row in batch)
    return flat.new_full((len(batch), width), -torch.inf).index_put((owners, indices), flat)


def imitation(scores, batch):
    labels = [[code == row["legal"][row["teacher"]["action"]] for code in row["legal"]]
              for row in batch]
    target = torch.tensor([row + [False] * (scores.size(1) - len(row)) for row in labels],
                          device=scores.device)
    loss = grouped_nll(scores, scores.isfinite(), target)
    hit = target.gather(1, scores.argmax(1, keepdim=True)).flatten()
    return {"loss": loss, "top1": hit.float()}


def ranking(scores, batch):
    winners, losers, owners, weights = [], [], [], []
    candidates, outcomes, valid = [], [], []
    width = max(len(row["forks"]) for row in batch)
    for i, row in enumerate(batch):
        forks = row["forks"]
        keys = [fork["action"] for fork in forks]
        returns = [fork["result"] for fork in forks]
        if (len(set(keys)) != len(keys) or any(not 0 <= key < len(row["legal"]) for key in keys)
                or len({tuple(row["legal"][key]) for key in keys}) != len(keys)
                or any(result not in (-1, 0, 1) for result in returns)):
            raise ValueError("invalid or indistinguishable actions in a fork")
        pairs = [(max(a, b, key=lambda x: x["result"]), min(a, b, key=lambda x: x["result"]))
                 for a, b in combinations(forks, 2) if a["result"] != b["result"]]
        winners.extend(a["action"] for a, _ in pairs)
        losers.extend(b["action"] for _, b in pairs)
        owners.extend([i] * len(pairs))
        weights.extend([1 / len(pairs)] * len(pairs))
        candidates.append(keys + [0] * (width - len(keys)))
        outcomes.append(returns + [-2] * (width - len(returns)))
        valid.append([True] * len(keys) + [False] * (width - len(keys)))
    device = scores.device
    owners = torch.tensor(owners, device=device)
    gap = scores[owners, torch.tensor(winners, device=device)] - scores[owners, torch.tensor(losers, device=device)]
    weights = torch.tensor(weights, device=device)
    blank = scores.new_zeros(len(batch))
    choices = scores.gather(1, torch.tensor(candidates, device=device))
    choices = choices.masked_fill(~torch.tensor(valid, device=device), -torch.inf).argmax(1, keepdim=True)
    returns = torch.tensor(outcomes, device=device)
    return {
        "loss": blank.index_add(0, owners, F.softplus(-gap) * weights),
        "pair_accuracy": blank.index_add(0, owners, ((gap > 0) + .5 * (gap == 0)) * weights),
        "regret": (returns.max(1).values - returns.gather(1, choices).flatten()).float(),
    }


@torch.no_grad()
def evaluate(model, paths, use_forks, device):
    metrics = {}
    count = 0
    turns = (turn for seed, path in paths for turn in game_turns(path, seed))
    for batch in batches(move_examples(turns, use_forks), 48):
        scores = logits(model, batch, device)
        measured = ranking(scores, batch) if use_forks else imitation(scores, batch)
        for key, values in measured.items():
            metrics[key] = metrics.get(key, 0) + values.sum().item()
        count += len(batch)
    if not count:
        raise ValueError("no eligible held-out moves")
    return {"boards": count, **{key: value / count for key, value in metrics.items()}}


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", action="store_true")
    parser.add_argument("--rehearsal", type=Path)
    parser.add_argument("--updates", type=positive_int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=4821)
    parser.add_argument("--batch", type=positive_int, default=32)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.rehearsal and not args.rank:
        parser.error("rehearsal applies to pairwise training")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model, base = load_portfolio(args.resume, device)
    model.requires_grad_(False)
    model.core.actor.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.core.actor.parameters(), lr=args.lr)
    training, validation = partition(args.data, args.seed)
    rehearsal, rehearsal_valid = partition(args.rehearsal, args.seed) if args.rehearsal else ([], [])
    previous = set(base["train_seeds"])
    trained = previous | {seed for seed, _ in training + rehearsal}
    held_out = {seed for seed, _ in validation + rehearsal_valid}
    if trained & held_out:
        raise ValueError("training and validation maps overlap")
    train_turns = sample_turns(training, random.Random(args.seed))
    examples = (batches(move_examples(train_turns, False), args.batch) if not args.rank
                else fork_batches(training, args))
    practice = (batches(move_examples(sample_turns(rehearsal, random.Random(args.seed + 1)), False), args.batch)
                if rehearsal else None)
    args.output.mkdir(parents=True, exist_ok=True)
    update_points = set(args.updates)
    history = []
    validation_history = []

    def record(step):
        measured = {"update": step, **evaluate(model, validation, args.rank, device)}
        if rehearsal_valid:
            measured["rehearsal_validation"] = evaluate(model, rehearsal_valid, False, device)
        validation_history.append(measured)
        print(json.dumps(measured), flush=True)

    record(0)
    for step, batch in enumerate(islice(examples, max(update_points)), 1):
        scores = logits(model, batch, device)
        measured = ranking(scores, batch) if args.rank else imitation(scores, batch)
        loss = measured["loss"].mean()
        logged = {"update": step, "primary_loss": checked_loss_value(loss, step)}
        if practice:
            examples_for_imitation = next(practice)
            nll = imitation(logits(model, examples_for_imitation, device), examples_for_imitation)["loss"].mean()
            loss = loss + .25 * nll
            logged["rehearsal_nll"] = nll.item()
        logged["loss"] = checked_loss_value(loss, step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.core.actor.parameters(), 3.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(logged)
        if step in update_points:
            record(step)
            save_checkpoint(model, {**base, "train_seeds": sorted(trained), "goal_free_actor": True,
                                    "updates": base["updates"] + step}, args.output / f"actor_{step}.pt")
    if len(history) != max(update_points):
        raise ValueError("training stream ended early")
    best = min(validation_history[1:], key=lambda row: (row.get("regret", 0), row["loss"]))
    data = {"training": history, "validation": validation_history, "selected_update": best["update"],
            "train_maps": len(training), "validation_maps": len(validation), "rank": args.rank,
            "batch": args.batch, "lr": args.lr, "resume": str(args.resume),
            "seconds": time.monotonic() - started}
    (args.output / "training.json").write_text(json.dumps(data, indent=2) + "\n")


def fork_batches(paths, args):
    turns = (turn for seed, path in paths for turn in game_turns(path, seed))
    examples = list(move_examples(turns, True))
    if not examples:
        raise ValueError("no exact forks with distinct outcomes")
    print(json.dumps({"rank_training_boards": len(examples)}), flush=True)
    rng = random.Random(args.seed)
    while True:
        yield from batches(iter(rng.sample(examples, len(examples))), args.batch)


if __name__ == "__main__":
    main()
