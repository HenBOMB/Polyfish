"""Fit matched regret-only arms after each fresh self-play batch."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
import random
from statistics import mean
import time

import torch

from continue_strategic_forecast import ForecastBatch, combine, score
from distill_portfolio_value_gaps import regret
from evaluate_portfolio_commitments import paired_interval
from prepare_portfolio_self_play import BATCH_SIZE, collect_fork_shard, prepare, trace_result
from run_portfolio_planner import PROJECT, checkpoint_identity, log_json, read_json
from strategic_portfolio_targets import load_prepared_split
from sweep_strategic_decision_weights import evaluate_slate, read_checkpoint, training_data
from train_live_portfolio_critic import report_scores
from train_strategic_component_forecast import CAPACITY, CAPACITY_SEEDS, board_goal_only, fit, start_model
from train_strategic_portfolio_forecast import WIDTH, panel
from world_pilot_common import mlp


SHARD_GAMES = 128
TEST_PER_SHARD = 32
FOLDS = ("train", "test")
HIDDEN = CAPACITY["width128"]
PRIMARY = ("cycle2_cumulative", "original_regret")
COMPARISONS = (PRIMARY, ("cycle2_cumulative", "cycle2_fresh"), ("cycle2_cumulative", "cycle1_cumulative"),
               ("cycle2_cumulative", "mse"), ("cycle1_cumulative", "original_regret"))


def build_plan(output, corpus, previous):
    source_plans = [corpus.parent / "split_plan.json", previous / "split_plan.json"]
    used = {row["seed"] for path in source_plans for rows in read_json(path).values() for row in rows}
    cycles = []
    rng = random.Random(20261211)
    for cycle in (1, 2):
        games = read_json(output / f"batch{cycle}_seeds.json")["seeds"]
        seeds = {row["seed"] for row in games}
        if len(games) != BATCH_SIZE or len(seeds) != BATCH_SIZE or used & seeds:
            raise ValueError("the fresh cycle overlaps existing maps or contains duplicates")
        used.update(seeds)
        shards = []
        for offset in range(0, BATCH_SIZE, SHARD_GAMES):
            part = games[offset:offset + SHARD_GAMES]
            tests = {row["seed"] for row in rng.sample(part, TEST_PER_SHARD)}
            shards.append({"offset": offset, "train": [row for row in part if row["seed"] not in tests],
                           "test": [row for row in part if row["seed"] in tests]})
        cycles.append({"cycle": cycle, "shards": shards})
    plan = {"primary": PRIMARY, "comparisons": COMPARISONS, "cycles": cycles}
    log_json(output / "experiment_plan.json", plan)
    return read_json(output / "experiment_plan.json")


def await_shard(path):
    while not path.is_file():
        time.sleep(8)
    return read_json(path)


def stage_shard(output, cycle, part):
    offset = part["offset"]
    report = await_shard(output / f"batch{cycle}_shard{offset:03}.json")
    seeds = {row["seed"] for fold in FOLDS for row in part[fold]}
    if {row["seed"] for row in report["rows"] if row["terminal"]} != seeds:
        raise ValueError("a self-play shard does not match the reserved split")
    shards = {}
    for fold in FOLDS:
        rows = part[fold]
        root = output / f"cycle_{cycle}" / fold / "subsets" / f"{fold}_{offset:03}"
        archive = root / f"{fold}_archive"
        archive.mkdir(parents=True, exist_ok=True)
        turns = 0
        for row in rows:
            seed = row["seed"]
            filename = f"{seed}.jsonl.gz"
            source = output / f"batch{cycle}_archive" / filename
            turns_in_game, cutoff = trace_result(source, seed)
            if cutoff != 30:
                raise ValueError("the corpus changed its turn cap")
            turns += turns_in_game
            link = archive / filename
            if not link.exists():
                link.hardlink_to(source)
            elif not link.samefile(source):
                raise ValueError(f"{link}: archive link differs from its source")
        log_json(root / f"{fold}_seeds.json", {"seeds": rows})
        log_json(root / f"{fold}_archive.json", {"rows": rows, "game_mode": "might", "max_turns": 30})
        shards[fold] = {"split": fold, "archive_root": str(root), "games": len(rows), "turns": turns}
    return shards


def verify_source(original, candidate):
    for field in ("hierarchy", "actor", "ranker", "opponent"):
        if original[field] != candidate[field]:
            raise ValueError(f"fresh corpus changed {field}")


def fresh_split(output, cycle, fold, source):
    directory = output / f"cycle_{cycle}" / fold / "prepared"
    manifest = read_json(directory / "prepared.json")
    verify_source(source, manifest)
    data = board_goal_only(load_prepared_split(directory, fold, manifest))
    reserved = {row["seed"] for row in read_json(directory.parent / "split_plan.json")[fold]}
    if set(data.seeds) - reserved or len(set(data.ids)) != len(data.seeds):
        raise ValueError(f"cycle {cycle}: invalid fresh {fold} roots")
    return data


def validation_key(metrics):
    return metrics["rank"]["regret"], metrics["expected_regret"]


def summarize(runs):
    chosen = [next(row for row in run["history"] if row["update"] == run["update"]) for run in runs]
    return {
        "updates": [row["update"] for row in chosen],
        "train_expected_start": mean(run["history"][0]["train_expected_regret"] for run in runs),
        "train_expected_end": mean(run["history"][-1]["train_expected_regret"] for run in runs),
        "validation_expected_start": mean(run["history"][0]["validation"]["expected_regret"] for run in runs),
        "validation_expected_end": mean(run["history"][-1]["validation"]["expected_regret"] for run in runs),
        "validation_expected_selected": mean(row["validation"]["expected_regret"] for row in chosen),
        "validation_regret": mean(row["validation"]["rank"]["regret"] for row in chosen),
        "validation_mse": mean(row["validation"]["bounded_endpoint_mse"] for row in chosen),
    }


def fit_cycle(args, cycle, fresh, cumulative, original, valid, critic):
    directory = args.output / f"cycle_{cycle}" / "fit"
    lock = directory / "locked_validation.json"
    if lock.is_file():
        return read_json(lock)
    directory.mkdir(exist_ok=True)
    run_fit = partial(fit, components=False, valid=valid, critic=critic, include_goal_gap=False,
                      args=argparse.Namespace(output=directory, steps=args.steps, lr=args.lr,
                                              compare_activations=False, compare_capacity=False,
                                              compare_decision_loss=True),
                      hidden=HIDDEN, decision_mse_weight=0.0, validation_key=validation_key)
    result = {}
    for kind, data in (("fresh", fresh), ("cumulative", cumulative)):
        batch = ForecastBatch(data, original.ref)
        runs = [run_fit(f"cycle{cycle}_{kind}_{seed}", train=batch, seed=seed)[1] for seed in CAPACITY_SEEDS]
        result[f"cycle{cycle}_{kind}"] = {"maps": len(set(data.seeds)), "roots": len(data.seeds),
                                          "decisive": int(data.outcomes.var(dim=-1).gt(0).any(dim=-1).sum()),
                                          "summary": summarize(runs), "runs": runs}
        print({f"cycle{cycle}_{kind}": summarize(runs)}, flush=True)
    log_json(lock, result)
    return result


def run_cycles(args, old):
    started = time.monotonic()
    lock_path = args.output / "locked_cycles.json"
    if lock_path.exists():
        raise ValueError("both cycles are already locked")
    plan_path = args.output / "experiment_plan.json"
    plan = read_json(plan_path) if plan_path.exists() else build_plan(args.output, args.corpus, args.previous)
    manifest, original = training_data(args.corpus)
    valid_data = board_goal_only(load_prepared_split(args.corpus, "validation", manifest))
    valid = ForecastBatch(valid_data, original.ref)
    critic = mlp(WIDTH, 32, 1).eval().requires_grad_(False)
    critic.load_state_dict(read_checkpoint(old["critic"]))
    args.steps, args.lr = old["steps"], old["learning_rate"]
    hierarchy = Path(manifest["hierarchy"]["path"])
    engine = PROJECT / "target/profiling/world_pilot"
    cumulative = original.data
    arms = {}
    for item in plan["cycles"]:
        cycle = item["cycle"]
        labeled = {fold: [] for fold in FOLDS}
        for part in item["shards"]:
            shards = stage_shard(args.output, cycle, part)
            for fold in FOLDS:
                labeled[fold].append(collect_fork_shard(shards[fold], engine, hierarchy, starts_per_game=2))
        for fold in FOLDS:
            directory = args.output / f"cycle_{cycle}" / fold
            log_json(directory / "forks.json", {"checkpoint": manifest["hierarchy"], "shards": labeled[fold]})
            log_json(directory / "split_plan.json", {fold: [row for part in item["shards"] for row in part[fold]]})
        prepare(args.output / f"cycle_{cycle}/train", splits=("train",))
        fresh = fresh_split(args.output, cycle, "train", manifest)
        cumulative = combine(cumulative, fresh)
        if set(cumulative.seeds) & set(valid_data.seeds):
            raise ValueError("the training pool overlaps the fixed validation")
        arms.update(fit_cycle(args, cycle, fresh, cumulative, original, valid, critic))
    lock = {"plan": checkpoint_identity(plan_path), "critic": old["critic"],
            "original_corpus": checkpoint_identity(args.corpus / "prepared.json"),
            "controls": {"original_regret": old["selected"]["checkpoints"], "mse": old["baseline"]["checkpoints"]},
            "arms": arms, "steps": args.steps, "learning_rate": args.lr, "seconds": time.monotonic() - started}
    log_json(lock_path, lock)


def confirm(args):
    lock = read_json(args.output / "locked_cycles.json")
    if checkpoint_identity(args.output / "experiment_plan.json") != lock["plan"]:
        raise ValueError("the experiment plan changed after fitting")
    if checkpoint_identity(args.corpus / "prepared.json") != lock["original_corpus"]:
        raise ValueError("the frozen training corpus changed")
    report_path = args.output / "confirmation.json"
    if report_path.exists():
        raise ValueError("the sealed maps have already been scored")
    manifest, original = training_data(args.corpus)
    critic = mlp(WIDTH, 32, 1).eval().requires_grad_(False)
    critic.load_state_dict(read_checkpoint(lock["critic"]))
    blocks = []
    for cycle in (1, 2):
        prepare(args.output / f"cycle_{cycle}/test", splits=("test",))
        blocks.append(fresh_split(args.output, cycle, "test", manifest))
    data = combine(*blocks)
    old_seeds = {row["seed"] for rows in read_json(args.corpus.parent / "split_plan.json").values() for row in rows}
    used = old_seeds | {seed for cycle in (1, 2) for seed in fresh_split(args.output, cycle, "train", manifest).seeds}
    if set(data.seeds) & used:
        raise ValueError("sealed map appeared in a fitting or validation set")
    test = ForecastBatch(data, original.ref)
    root_results = data.outcomes.mean(dim=1)
    checkpoints = {**lock["controls"], **{name: [run["checkpoint"] for run in arm["runs"]]
                                       for name, arm in lock["arms"].items()}}
    decision_costs, choices, per_seed = {}, {}, {}
    for name, identities in checkpoints.items():
        costs, indices, metrics = [], [], []
        for seed, identity in zip(CAPACITY_SEEDS, identities, strict=True):
            state = read_checkpoint(identity)
            if state["seed"] != seed or tuple(state["hidden"]) != HIDDEN:
                raise ValueError("a locked checkpoint has the wrong initialization")
            model = start_model(original.data, False, HIDDEN, seed).requires_grad_(False)
            model.load_state_dict(state["forecast"])
            stats, scores = evaluate_slate(model, test, critic, original)
            values = scores.mean(dim=1)
            costs.append(regret(values, root_results))
            indices.append(values.argmax(dim=1))
            metrics.append(stats)
        decision_costs[name] = torch.stack(costs).mean(dim=0)
        choices[name] = torch.stack(indices)
        per_seed[name] = metrics
    results = {}
    for name, costs in decision_costs.items():
        first = len(blocks[0].seeds)
        names = [data.goals[i, choice] for indices in choices[name].tolist() for i, choice in enumerate(indices)]
        results[name] = {"regret": float(costs.mean()), "first_round_maps_regret": float(costs[:first].mean()),
                         "second_round_maps_regret": float(costs[first:].mean()),
                         "expected_regret": mean(run["expected_regret"] for run in per_seed[name]),
                         "goal_choices": dict(Counter(names))}
    comparisons = {}
    for new, old in COMPARISONS:
        delta = decision_costs[new] - decision_costs[old]
        comparisons[f"{new}_vs_{old}"] = {
            "delta": float(delta.mean()), "map_paired_95_interval": paired_interval(list(zip(data.seeds, delta.tolist(), strict=True))),
            "changed_choices": int((choices[new] != choices[old]).sum()), "decisions": choices[new].numel(),
        }
    fixed_report = report_scores(score(critic, test.actual, data, original.ref), panel(data), from_logits=True)
    report = {"maps": len(set(data.seeds)), "roots": len(data.seeds),
              "round_roots": [len(block.seeds) for block in blocks], "comparison": comparisons, "results": results,
              "decisive": int(root_results.var(dim=-1).gt(0).sum()), "per_seed": per_seed,
              "exact_state_critic": fixed_report}
    log_json(report_path, report)
    print({key: report[key] for key in ("maps", "roots", "decisive", "results", "comparison")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "confirm"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True, help="directory with the last fresh test seed manifest")
    parser.add_argument("--reference", type=Path, required=True, help="prior pure regret fit lock")
    args = parser.parse_args()
    args.output = args.output.resolve()
    torch.set_num_threads(4)
    if args.stage == "confirm":
        confirm(args)
    else:
        old = read_json(args.reference)
        if checkpoint_identity(args.corpus / "prepared.json") != old["training_corpus"]:
            raise ValueError("the prior fit used a different corpus")
        run_cycles(args, old)


if __name__ == "__main__":
    main()
