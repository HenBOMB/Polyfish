"""Probe the frozen portfolio actor on matched legal decisions and exact next boards."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path

import torch

from train_portfolio_actor import categories
from world_pilot_graph_train import grouped_nll
from world_pilot_portfolio_train import (
    forward_batch, game_turns, load_portfolio, policy_scores, trace_paths, unpack_frames,
)


VARIANTS = ("full", "no_fast_delta", "no_turn_forecast", "no_direct_goals", "no_goal_inputs")


def labelled_batches(path, seed):
    rows = iter(game_turns(path, seed))
    while group := list(islice(rows, 8)):
        samples = [(i, move, move["legal"][move["teacher"]["action"]], None)
                   for i, row in enumerate(group) for move in row["moves"] if move.get("teacher")]
        if samples:
            yield group, samples


def actor_inputs(model, group, samples, device):
    batch = forward_batch(model, group, samples, device)
    target = batch.pre[1].index_select(0, batch.move_rows)
    captured = []
    probe = model.core.actor.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    try:
        scores, legal, targets = policy_scores(
            model, batch.move_h, batch.move_z, batch.move_orders, batch.move_active, target, samples, device)
    finally:
        probe.remove()
    size = model.core.latent
    fields = captured[0].split((size, size, size, model.order_count.embedding_dim,
                               captured[0].size(1) - 3 * size - model.order_count.embedding_dim), dim=1)
    counts = legal.sum(1)
    roots = batch.root_z.index_select(0, batch.move_rows).repeat_interleave(counts, dim=0)
    return scores, legal, targets, fields, roots


def variants(model, fields, root, legal, full):
    state, future, target, context, move = fields
    empty_context = model.order_count.weight[0].expand_as(context)
    alternatives = {
        "no_fast_delta": (state, state, target, context, move),
        "no_turn_forecast": (state, future, root, context, move),
        "no_direct_goals": (state, future, target, empty_context, move),
        "no_goal_inputs": (state, future, root, empty_context, move),
    }
    yield "full", full
    for name, inputs in alternatives.items():
        logits = model.core.actor(torch.cat(inputs, dim=1)).flatten()
        yield name, full.new_zeros(full.shape).masked_scatter(legal, logits)


def score_ablations(model, paths, device):
    totals = {variant: defaultdict(Counter) for variant in VARIANTS}
    for seed, path in paths:
        for group, samples in labelled_batches(path, seed):
            scores, legal, truth, fields, root = actor_inputs(model, group, samples, device)
            original = scores.masked_fill(~legal, -torch.inf).argmax(1)
            labels = [tuple(categories(group[i], move, code)) for i, move, code, _ in samples]
            for name, alternative in variants(model, fields, root, legal, scores):
                choice = alternative.masked_fill(~legal, -torch.inf).argmax(1, keepdim=True)
                hits = truth.gather(1, choice).flatten().tolist()
                changes = (choice.flatten() != original).tolist()
                losses = grouped_nll(alternative, legal, truth).tolist()
                for tags, hit, change, loss in zip(labels, hits, changes, losses, strict=True):
                    for tag in tags:
                        totals[name][tag].update(count=1, correct=hit, changed=change, loss_sum=loss)
    return {name: {tag: {**metrics, "nll": metrics["loss_sum"] / metrics["count"]}
                   for tag, metrics in counts.items()} for name, counts in totals.items()}


def score_exact_pairs(model, paths, device):
    totals = defaultdict(Counter)
    for seed, path in paths:
        for group, samples in labelled_batches(path, seed):
            if not any(move["teacher"].get("endpoints") for _, move, _, _ in samples):
                continue
            for row in group:
                following = [move["before"] for move in row["moves"][1:]] + [row["end"]]
                for move, actual in zip(row["moves"], following, strict=True):
                    endpoints = (move.get("teacher") or {}).get("endpoints")
                    if endpoints and endpoints["learner"] != actual:
                        raise ValueError(f"{path}: replayed learner endpoint differs on turn {row['turn']}")
            # Keep each candidate's other inputs exactly as used by the frozen actor.
            _, _, _, fields, _ = actor_inputs(model, group, samples, device)
            pairs, frames, tags = [], [], []
            offset = 0
            for _, move, desired, _ in samples:
                teacher = move["teacher"]
                if endpoints := teacher.get("endpoints"):
                    pairs.append([offset + move["chosen"], offset + teacher["action"]])
                    frames.extend([endpoints["learner"], endpoints["teacher"]])
                    tags.append(desired[0])
                offset += len(move["legal"])
            indices = torch.tensor(pairs, device=device).flatten()
            state, predicted, target, context, move_features = (field[indices] for field in fields)
            _, exact, _ = model.core.encode_packed(unpack_frames(frames, device))
            contenders = {
                name: model.core.actor(torch.cat((state, fast, target, context, move_features), dim=1)).view(-1, 2)
                for name, fast in (("predicted", predicted), ("exact", exact), ("no_fast_delta", state))
            }
            margins = {name: (x[:, 1] - x[:, 0]).tolist() for name, x in contenders.items()}
            predicted_mse = (predicted - exact).square().mean(1).view(-1, 2).mean(1).tolist()
            persistence_mse = (state - exact).square().mean(1).view(-1, 2).mean(1).tolist()
            for i, kind in enumerate(tags):
                for tag in ("all", f"teacher_action_{kind}"):
                    counts = totals[tag]
                    counts.update(pairs=1, predicted_mse_sum=predicted_mse[i], persistence_mse_sum=persistence_mse[i])
                    for name, values in margins.items():
                        counts[f"{name}_prefers_teacher"] += values[i] > 1e-6
                        counts[f"{name}_ties"] += abs(values[i]) <= 1e-6
    if not totals:
        raise ValueError("the endpoint traces contain no paired probe outcomes")
    return {tag: {**counts, "predicted_mse": counts["predicted_mse_sum"] / counts["pairs"],
                  "persistence_mse": counts["persistence_mse_sum"] / counts["pairs"]}
            for tag, counts in totals.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--guarded", type=Path, required=True)
    parser.add_argument("--bound", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, nargs="*", default=())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    model, payload = load_portfolio(args.checkpoint, device)
    guarded, bound = trace_paths(args.guarded), trace_paths(args.bound)
    probes = [trace_paths(path) for path in args.endpoints]
    all_seeds = [seed for panel in [guarded, bound, *probes] for seed, _ in panel]
    if len(all_seeds) != len(set(all_seeds)) or set(payload["train_seeds"]) & set(all_seeds):
        raise ValueError("actor diagnostic maps must be disjoint")
    ablations = {"guarded": score_ablations(model, guarded, device),
                 "bound": score_ablations(model, bound, device)}
    ablations["combined"] = {}
    for name in VARIANTS:
        guarded_counts, bound_counts = (ablations[panel][name] for panel in ("guarded", "bound"))
        for tag in guarded_counts.keys() | bound_counts.keys():
            left, right = guarded_counts.get(tag, {}), bound_counts.get(tag, {})
            total = {field: left.get(field, 0) + right.get(field, 0)
                     for field in ("count", "correct", "changed", "loss_sum")}
            total["nll"] = total["loss_sum"] / total["count"]
            ablations["combined"].setdefault(name, {})[tag] = total
    output = {"ablations": ablations,
              "exact_pairs": {path.name: score_exact_pairs(model, seeds, device)
                              for path, seeds in zip(args.endpoints, probes, strict=True)}}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"ablations": {name: variant["all"] for name, variant in ablations["combined"].items()},
                      "exact_pairs": {name: counts["all"] for name, counts in output["exact_pairs"].items()}}),
          flush=True)


if __name__ == "__main__":
    main()
