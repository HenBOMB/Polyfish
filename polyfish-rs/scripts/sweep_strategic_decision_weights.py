"""Select a decision-loss weight on validation and score it on fresh forks."""

import argparse
from pathlib import Path
from statistics import mean
import time

import torch

from continue_strategic_forecast import ForecastBatch, score
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from strategic_portfolio_targets import load_prepared_split
from train_live_portfolio_critic import report_scores
from train_strategic_component_forecast import (
    CAPACITY, CAPACITY_SEEDS, board_goal_only, conditional_effects, decision_loss_results, fit, measure, start_model,
)
from train_strategic_portfolio_forecast import WIDTH, pairs, panel, reference
from world_pilot_common import mlp


WEIGHTS = (0.3, 1.0, 3.0, 10.0)
MAX_MSE_INCREASE = 0.02
MAX_EFFECT_R2_DROP = 0.01


def read_checkpoint(identity):
    path = Path(identity["path"])
    if checkpoint_identity(path) != identity:
        raise ValueError(f"{path}: locked checkpoint changed")
    return torch.load(path, map_location="cpu", weights_only=True)


def forecast_stats(metrics):
    return {"regret": metrics["rank"]["regret"], "bounded_endpoint_mse": metrics["bounded_endpoint_mse"],
            "goal_effect_r2": metrics["conditional_effect"]["all"]["r2_vs_zero"]}


def fidelity_passes(metrics, baseline):
    return (metrics["bounded_endpoint_mse"] <= baseline["bounded_endpoint_mse"] * (1 + MAX_MSE_INCREASE)
            and metrics["goal_effect_r2"] >= baseline["goal_effect_r2"] - MAX_EFFECT_R2_DROP)


def selected_stats(run):
    row = next(row for row in run["history"] if row["update"] == run["update"])
    return {"update": run["update"], **forecast_stats(row["validation"])}


def averages(rows):
    return {key: mean(row[key] for row in rows) for key in ("regret", "bounded_endpoint_mse", "goal_effect_r2")}


def training_data(corpus):
    manifest = read_json(corpus / "prepared.json")
    train = board_goal_only(load_prepared_split(corpus, "train", manifest))
    return manifest, ForecastBatch(train, reference(train, pairs(train)))


def evaluate_slate(model, panel_data, critic, train):
    metrics, scores, _ = measure(model, panel_data, critic, decision_metrics=True)
    metrics["conditional_effect"] = conditional_effects(model, train, panel_data)
    return metrics, scores


def sweep(args):
    started = time.monotonic()
    manifest, train = training_data(args.corpus)
    old = read_json(args.reference_fit / "locked_validation.json")
    if old["prepared_corpus"] != manifest:
        raise ValueError("the reference fit needs the same prepared corpus")
    valid_data = board_goal_only(load_prepared_split(args.corpus, "validation", manifest))
    if set(train.data.seeds) & set(valid_data.seeds):
        raise ValueError("training and validation maps overlap")
    valid = ForecastBatch(valid_data, train.ref)
    critic = mlp(WIDTH, 32, 1).eval().requires_grad_(False)
    critic.load_state_dict(read_checkpoint(old["critic"]["checkpoint"]))

    args.output.mkdir(parents=True, exist_ok=False)
    args.steps, args.lr = old["forecast_steps"], old["learning_rate"]
    args.compare_activations, args.compare_capacity, args.compare_decision_loss = False, False, True
    controls = [old["training"][f"relu_{seed}"] for seed in CAPACITY_SEEDS]
    control_stats = [selected_stats(run) for run in controls]
    control_mean = averages(control_stats)
    previous = averages([selected_stats(old["training"][f"decision_{seed}"]) for seed in CAPACITY_SEEDS])

    arms = []
    for weight in ((0.0,) if args.regret_only else WEIGHTS):
        runs = []
        for seed, baseline in zip(CAPACITY_SEEDS, control_stats, strict=True):
            def checkpoint_key(metrics):
                row = forecast_stats(metrics)
                if args.regret_only:
                    return row["regret"], metrics["expected_regret"]
                return not fidelity_passes(row, baseline), row["regret"], -row["goal_effect_r2"]

            _, run = fit(f"mse_{weight:g}_{seed}", False, train, valid, critic, False, args, CAPACITY["width128"],
                         seed, decision_mse_weight=weight, validation_key=checkpoint_key)
            runs.append(run)
        stats = [selected_stats(run) for run in runs]
        passes = all(fidelity_passes(row, baseline)
                     for row, baseline in zip(stats, control_stats, strict=True))
        arms.append({"weight": weight, "validation": averages(stats), "fidelity_passes": passes,
                     "runs": runs, "per_seed": stats})
        print({key: arms[-1][key] for key in ("weight", "validation", "fidelity_passes")}, flush=True)
    eligible = [arm for arm in arms if arm["fidelity_passes"]]
    if eligible:
        chosen = min(eligible, key=lambda arm: (arm["validation"]["regret"], arm["validation"]["bounded_endpoint_mse"],
                                                -arm["validation"]["goal_effect_r2"]))
    else:
        chosen = min(arms, key=lambda arm: (arm["validation"]["bounded_endpoint_mse"],
                                           -arm["validation"]["goal_effect_r2"], arm["validation"]["regret"]))
    lock = {
        "training_corpus": checkpoint_identity(args.corpus / "prepared.json"),
        "fresh_seed_plan": checkpoint_identity(args.fresh_seed_plan) if args.fresh_seed_plan else None,
        "critic": old["critic"]["checkpoint"],
        "seed_order": CAPACITY_SEEDS, "steps": args.steps, "learning_rate": args.lr,
        "fidelity_limits": {"relative_mse_increase": MAX_MSE_INCREASE, "absolute_effect_r2_drop": MAX_EFFECT_R2_DROP},
        "baseline": {"validation": control_mean, "per_seed": control_stats,
                     "checkpoints": [run["checkpoint"] for run in controls]},
        "previous_weight_0.1_validation": previous,
        "selected": {"weight": chosen["weight"], "validation": chosen["validation"],
                     "per_seed": chosen["per_seed"], "fidelity_passes": chosen["fidelity_passes"],
                     "checkpoints": [run["checkpoint"] for run in chosen["runs"]]},
        "arms": arms, "seconds": time.monotonic() - started,
    }
    log_json(args.output / "locked_validation.json", lock)
    print({"locked_weight": chosen["weight"], "baseline": control_mean, "validation": chosen["validation"]}, flush=True)


def confirm(args):
    lock = read_json(args.output / "locked_validation.json")
    if lock["fresh_seed_plan"] is None:
        raise ValueError("this validation-only run has no reserved confirmation seeds")
    if checkpoint_identity(args.corpus / "prepared.json") != lock["training_corpus"]:
        raise ValueError("training corpus changed after selection")
    if checkpoint_identity(args.fresh.parent / "split_plan.json") != lock["fresh_seed_plan"]:
        raise ValueError("fresh test seed plan changed after selection")
    if (args.output / "confirmation.json").exists():
        raise ValueError("this locked selection was already evaluated")
    manifest, train = training_data(args.corpus)
    fresh = read_json(args.fresh / "prepared.json")
    for field in ("hierarchy", "actor", "ranker", "opponent"):
        if fresh[field] != manifest[field]:
            raise ValueError(f"fresh fork {field} differs from the training setup")
    if set(fresh["splits"]) != {"test"}:
        raise ValueError("expected a reserved confirmation-only corpus")
    data = board_goal_only(load_prepared_split(args.fresh, "test", fresh))
    reserved = {row["seed"] for row in read_json(args.fresh.parent / "split_plan.json")["test"]}
    old_plan = read_json(args.corpus.parent / "split_plan.json")
    used = {row["seed"] for rows in old_plan.values() for row in rows}
    if reserved & used or set(data.seeds) - reserved:
        raise ValueError("confirmation contains unreserved or previously used maps")
    test = ForecastBatch(data, train.ref)
    critic = mlp(WIDTH, 32, 1).eval().requires_grad_(False)
    critic.load_state_dict(read_checkpoint(lock["critic"]))

    metrics, scores = {}, {}
    for group, label in (("baseline", "relu"), ("selected", "decision")):
        for seed, identity in zip(lock["seed_order"], lock[group]["checkpoints"], strict=True):
            state = read_checkpoint(identity)
            if state["seed"] != seed or tuple(state["hidden"]) != CAPACITY["width128"]:
                raise ValueError("mismatched forecast checkpoint in confirmation")
            model = start_model(train.data, False, CAPACITY["width128"], seed).requires_grad_(False)
            model.load_state_dict(state["forecast"])
            name = f"{label}_{seed}"
            metrics[name], scores[name] = evaluate_slate(model, test, critic, train)
    baseline = averages([forecast_stats(metrics[f"relu_{seed}"]) for seed in CAPACITY_SEEDS])
    selected = averages([forecast_stats(metrics[f"decision_{seed}"]) for seed in CAPACITY_SEEDS])
    exact_scores = score(critic, test.actual, data, train.ref)
    report = {
        "weight": lock["selected"]["weight"], "fresh_corpus": checkpoint_identity(args.fresh / "prepared.json"),
        "roots": len(data.seeds), "maps": len(set(data.seeds)), "baselines": baseline, "selected": selected,
        "exact_state_critic": report_scores(exact_scores, panel(data), from_logits=True),
        "paired": decision_loss_results(metrics, scores, test), "per_run": metrics,
        "fidelity_passes": fidelity_passes(selected, baseline),
    }
    log_json(args.output / "confirmation.json", report)
    print({key: report[key] for key in ("weight", "maps", "roots", "baselines", "selected", "paired")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="stage", required=True)
    fit_command = commands.add_parser("sweep")
    fit_command.add_argument("--reference-fit", type=Path, required=True)
    fit_command.add_argument("--fresh-seed-plan", type=Path)
    fit_command.add_argument("--regret-only", action="store_true", help="fit pure regret with no forecast selection guard")
    confirm_command = commands.add_parser("confirm")
    confirm_command.add_argument("--fresh", type=Path, required=True)
    args = parser.parse_args()
    args.corpus, args.output = args.corpus.resolve(), args.output.resolve()
    torch.set_num_threads(4)
    if args.stage == "sweep":
        if not args.regret_only and args.fresh_seed_plan is None:
            parser.error("the weight sweep requires a reserved confirmation seed plan")
        sweep(args)
    else:
        confirm(args)


if __name__ == "__main__":
    main()
