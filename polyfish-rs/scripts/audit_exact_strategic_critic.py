"""Test exact-future ranking changes on the archived five-turn forks."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean
import time

import torch

from continue_strategic_forecast import ForecastBatch, combine
from distill_portfolio_value_gaps import regret
from evaluate_portfolio_commitments import paired_interval
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from run_strategic_fresh_cycles import fresh_split
from strategic_portfolio_targets import load_prepared_split
from sweep_strategic_decision_weights import read_checkpoint, training_data
from train_live_portfolio_critic import report_scores
from train_portfolio_hierarchy import pairwise
from train_strategic_component_forecast import board_goal_only, start_model
from train_strategic_portfolio_forecast import WIDTH, bounded, panel, train_critic
from world_pilot_common import mlp


SEEDS = (251, 811)
STEPS = 240


def historical_loss(logits, data):
    outcome = torch.nn.functional.binary_cross_entropy_with_logits(logits, data.outcomes)
    rank = pairwise(logits.flatten(0, 1), data.outcomes.flatten(0, 1), data.live.flatten(0, 1))
    return outcome + rank


def historical_key(stats):
    return stats["regret"], stats["live_regret"], stats["brier"]


def with_start(data):
    start = data.start[:, None, None].expand_as(data.replies)
    return replace(data, replies=torch.cat((start, data.replies), dim=-1))


@torch.no_grad()
def evaluate(model, data, ref):
    scores = model(data.replies / ref.scale).squeeze(-1)
    return report_scores(scores, panel(data), from_logits=True), regret(scores.mean(1), data.outcomes.mean(1))


def frozen_forecasts(data, original, locked):
    batch = ForecastBatch(data, original.ref)
    for run in locked["arms"]["cycle2_cumulative"]["runs"]:
        state = read_checkpoint(run["checkpoint"])
        model = start_model(original.data, False, tuple(state["hidden"]), state["seed"])
        model.load_state_dict(state["forecast"])
        model.requires_grad_(False)
        yield bounded(model(*batch.features)[0])[:, None]


@torch.no_grad()
def paired_loss_results(models, data, inputs, ref):
    if data.outcomes.size(1) != 1:
        raise ValueError("the matched audit expects only Strategist replies")
    outcomes = data.outcomes[:, 0]
    costs, choices, results = {}, {}, {}
    for name, critics in models.items():
        scores = torch.stack([critic(values / ref.scale).squeeze(-1)[:, 0]
                              for critic in critics for values in inputs])
        choices[name] = scores.argmax(-1)
        costs[name] = torch.stack([regret(row, outcomes) for row in scores])
        results[name] = {
            "regret": float(costs[name].mean()),
            "per_run": costs[name].mean(1).tolist(),
            "sigmoid_choice_mismatches": int((choices[name] != scores.sigmoid().argmax(-1)).sum()),
        }
    for pool in ("original", "cumulative"):
        new, old = f"{pool}_regret", f"{pool}_control"
        diff = costs[new] - costs[old]
        results[pool + "_paired"] = {
            "delta": float(diff.mean()),
            "map_paired_95_interval": paired_interval(list(zip(data.seeds, diff.mean(0).tolist(), strict=True))),
            "changed": int((choices[new] != choices[old]).sum()), "decisions": diff.numel(),
            "improved": int((diff < 0).sum()), "worsened": int((diff > 0).sum()),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--cycles", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compare-loss", action="store_true", help="compare regret-only and historical critic losses")
    args = parser.parse_args()
    args.output = args.output.resolve()
    started = time.monotonic()
    torch.set_num_threads(4)
    manifest, original = training_data(args.original)
    locked = read_json(args.cycles / "locked_cycles.json")
    if checkpoint_identity(args.original / "prepared.json") != locked["original_corpus"]:
        raise ValueError("expected the same original corpus and normalization")
    valid = board_goal_only(load_prepared_split(args.original, "validation", manifest))
    expanded = combine(original.data, combine(*(fresh_split(args.cycles, n, "train", manifest) for n in (1, 2))))
    if set(expanded.seeds) & set(valid.seeds):
        raise ValueError("training maps overlap validation")
    old_critic = mlp(WIDTH, 32, 1).eval().requires_grad_(False)
    old_critic.load_state_dict(read_checkpoint(locked["critic"]))
    old_validation, _ = evaluate(old_critic, valid, original.ref)
    start_ref = replace(original.ref, scale=torch.cat((original.data.start.std(dim=0).clamp_min(0.20),
                                                     original.ref.scale)))
    arms = (
        ("wider", original.data, valid, original.ref, 128, False),
        ("start_and_future", with_start(original.data), with_start(valid), start_ref, 128, True),
        ("more_data", expanded, valid, original.ref, 32, False),
    )
    if args.compare_loss:
        arms = [(f"{name}_{loss}", data, valid, original.ref, 32, False)
                for name, data in (("original", original.data), ("cumulative", expanded))
                for loss in ("control", "regret")]
    args.output.mkdir(parents=True, exist_ok=False)
    fits, models = {}, {}
    for name, train, validate, ref, width, uses_start in arms:
        pure = name.endswith("_regret")
        fits[name] = {"input_width": train.replies.size(-1), "hidden": width,
                      "objective": "expected_regret" if pure else "bce_and_live_pairs",
                      "train_starts": len(train.seeds), "train_maps": len(set(train.seeds)), "runs": []}
        models[name] = []
        for seed in SEEDS:
            model, step, history = train_critic(train, validate, ref, STEPS, hidden=width, seed=seed,
                                               control_loss=None if pure else historical_loss,
                                               selection_key=None if args.compare_loss else historical_key)
            path = args.output / f"{name}_{seed}.pt"
            torch.save({"critic": model.state_dict(), "scale": ref.scale, "uses_start": uses_start}, path)
            fits[name]["runs"].append({"seed": seed, "step": step, "checkpoint": checkpoint_identity(path),
                                       "validation": next(row["validation"] for row in history if row["update"] == step),
                                       "history": history})
            models[name].append((model, ref, uses_start))
    report = {"reference": locked["critic"], "reference_validation": old_validation,
              "selection": ["regret", "expected_regret"] if args.compare_loss else ["regret", "live_regret", "brier"],
              "ranking": "raw_logits", "cycles": checkpoint_identity(args.cycles / "locked_cycles.json"),
              "updates": STEPS, "fits": fits, "test_previously_scored": True}
    log_json(args.output / "locked_validation.json", report)

    test = combine(*(fresh_split(args.cycles, n, "test", manifest) for n in (1, 2)))
    if set(test.seeds) & (set(expanded.seeds) | set(valid.seeds)):
        raise ValueError("the archived test overlaps development maps")
    if not set(test.outcomes.unique().tolist()) <= {0, 0.5, 1}:
        raise ValueError("expected win/draw/loss continuation labels")
    baseline, cost = evaluate(old_critic, test, original.ref)
    historical = read_json(args.cycles / "confirmation.json")
    if baseline != historical["exact_state_critic"]:
        raise ValueError("the frozen critic did not reproduce its archived results")
    if args.compare_loss:
        critics = {name: [model for model, _, _ in variants] for name, variants in models.items()}
        critics["reference"] = [old_critic]
        report["exact"] = paired_loss_results(critics, test, [test.replies], original.ref)
        if report["exact"]["reference"]["regret"] != baseline["regret"]:
            raise ValueError("audit ranking differs from the standard evaluator")
        forecasts = list(frozen_forecasts(test, original, locked))
        report["predicted"] = paired_loss_results(critics, test, forecasts, original.ref)
        if report["predicted"]["reference"]["regret"] != historical["results"]["cycle2_cumulative"]["regret"]:
            raise ValueError("the frozen forecasters did not reproduce their archived results")
        report.update(maps=len(set(test.seeds)), starts=len(test.seeds), seconds=time.monotonic() - started)
        log_json(args.output / "report.json", report)
        print({name: report[name] for name in ("exact", "predicted", "seconds")}, flush=True)
        return
    exact_results = {"reference": baseline}
    for name, variants in models.items():
        results = [evaluate(model, with_start(test) if uses_start else test, ref)
                   for model, ref, uses_start in variants]
        delta = torch.stack([costs for _, costs in results]).mean(0) - cost
        stats = [entry for entry, _ in results]
        exact_results[name] = {
            "regret": mean(row["regret"] for row in stats),
            "live_regret": mean(row["live_regret"] for row in stats),
            "live_pair_accuracy": mean(row["live_pair_accuracy"] for row in stats),
            "per_seed": stats,
            "delta": float(delta.mean()),
            "map_paired_95_interval": paired_interval(list(zip(test.seeds, delta.tolist(), strict=True))),
        }
    report.update(test=exact_results, input_shape=list(test.replies.mean(1).shape),
                  outcome_shape=list(test.outcomes.mean(1).shape), seconds=time.monotonic() - started)
    log_json(args.output / "report.json", report)
    print({"validation": {"reference": old_validation["regret"],
                          **{name: [row["validation"]["regret"] for row in arm["runs"]] for name, arm in fits.items()}},
           "test": {name: (stats["regret"], stats.get("map_paired_95_interval")) for name, stats in exact_results.items()},
           "input_shape": report["input_shape"], "seconds": report["seconds"]}, flush=True)


if __name__ == "__main__":
    main()
