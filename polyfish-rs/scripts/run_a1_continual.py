"""Run successive saved A1 self-play rounds from a completed checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from benchmark_a1_training_cycle import ENGINE_DIR, collect_and_train, evaluate, json_file, last_json, stage
from world_pilot_root_online import round_dir, sha256


GAMES = 512
IMPROVEMENT = {"wins": 2, "goal_completion": 0.01, "slow_regret": -0.02}


def read(path):
    return json.loads(path.read_text())


def metrics(arena, heldout):
    return {"wins": arena["outcomes"].get("1.0", 0), "arena_games": arena["games"],
            "goal_completion": arena["end_turn"]["goal_completion_rate"],
            "immediate_pass_rate": arena["actor"]["immediate_passes"] / arena["actor"]["turns"],
            "slow_regret": heldout["slow"]["predicted_regret"],
            "fast_progress_mae": heldout["fast"]["depths"]["5"]["progress_mae"]}


def advances(current, best):
    return [key for key, threshold in IMPROVEMENT.items()
            if (current[key] - best[key]) / threshold >= 1 - 1e-9]


def seed_check(seeds, arena):
    diagnostics = ENGINE_DIR / "diagnostics"
    slow = read(diagnostics / "slow_joint_sigreg_20261121/run400/split.json")
    fast = read(diagnostics / "a1_prefix_encoder_lr/test/metadata.json")
    fixed = read(ENGINE_DIR / "tests/fixtures/eval_seeds.json")["seeds"]
    protected = set(slow["test"]) | set(fast["seeds"]) | {row["seed"] for row in arena["rows"]}
    protected.update(row["seed"] if isinstance(row, dict) else row for row in fixed)
    if seeds & protected:
        raise ValueError("self-play seeds overlap the evaluation panels")


def run(args):
    parent = args.starting_round
    parent_world = parent / "world.pt"
    parent_arena_path = parent / "arena/trained_root.json"
    parent_arena = read(parent_arena_path)["arena"]
    parent_heldout = read(parent / "heldout.json")
    current = metrics(parent_arena, parent_heldout["arms"]["trained"])
    best = current.copy()
    seed_check(set(range(args.seed, args.seed + args.cycles * GAMES)), parent_arena)
    if parent_arena["artifacts"]["checkpoint"]["sha256"] != sha256(parent_world):
        raise ValueError("the starting arena used a different checkpoint")
    if parent_arena["artifacts"]["engine"]["sha256"] != sha256(args.engine):
        raise ValueError("the starting arena used a different engine")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"starting_round": str(parent), "starting_metrics": current, "rounds": [],
               "thresholds_for_progress": IMPROVEMENT, "seconds_budget": args.seconds,
               "maximum_rounds": args.cycles, "stop_after_flat_rounds": 2}
    started = time.monotonic()
    stagnant = 0
    status_path = args.output / "summary.json"
    for cycle in range(1, args.cycles + 1):
        if time.monotonic() - started >= args.seconds:
            break
        out = args.output / f"round_{cycle:02d}"
        round_started = time.monotonic()
        sidecar = round_dir(parent_world, sha256(parent_world))
        ranker = sidecar / "root_ranker.safetensors"
        if parent_arena["artifacts"]["root_ranker"]["sha256"] != sha256(ranker):
            raise ValueError("the preceding arena used a different root ranker")
        seed = args.seed + (cycle - 1) * GAMES
        config = SimpleNamespace(engine=args.engine, model=parent_world, resume=parent_world,
                                 metal=sidecar / "metal", proposal=args.proposal, output=out,
                                 games=GAMES, seed=seed, workers=128, batch=48, coalesce=2500,
                                 interleaved=1, tight=0, inflight=2, evaluators=1)
        settings = {name: str(value) if isinstance(value, Path) else value for name, value in vars(config).items()}
        settings["root_ranker"] = str(ranker)
        summary["active_round"] = {"index": cycle, "first_seed": seed, "output": str(out)}
        json_file(status_path, summary)
        print(json.dumps({"collecting_round": cycle, "first_seed": seed, "games": GAMES}), flush=True)
        durations = collect_and_train(config, round_started, settings, root_ranker=ranker)
        world = out / "world.pt"
        trained_sidecar = round_dir(world, sha256(world))
        arena_path = out / "arena/trained_root.json"
        evaluation_started = time.monotonic()
        with ThreadPoolExecutor(max_workers=1) as pool:
            heldout = pool.submit(evaluate, config, parent_heldout)
            durations["arena"] = stage(out, "arena", [
                sys.executable, ENGINE_DIR / "scripts/audit_a1_prefix_training.py", "--engine", args.engine,
                "--checkpoint", world, "--metal-weights", trained_sidecar / "metal", "--proposal", args.proposal,
                "--root-ranker", trained_sidecar / "root_ranker.safetensors", "--output", arena_path,
                "--part", "arena", "--arena-mode", "routine", "--arena-compare", parent_arena_path])
            heldout.result()
        durations["evaluation_wall"] = time.monotonic() - evaluation_started
        durations["total_wall"] = time.monotonic() - round_started
        json_file(out / "cycle_seconds.json", durations)
        arena = read(arena_path)
        parent_heldout = read(out / "heldout.json")
        current = metrics(arena["arena"], parent_heldout["arms"]["trained"])
        improved = advances(current, best)
        stagnant = 0 if improved else stagnant + 1
        for key in improved:
            best[key] = current[key]
        training = last_json(out / "train.log", "updates")
        fit = last_json(out / "train.log", "root_training")
        row = {"index": cycle, "seed_range": [seed, seed + GAMES - 1], "metrics": current, "seconds": durations,
               "advances": improved, "consecutive_flat_rounds": stagnant, "checkpoint": str(world),
               "training": {key: training[key] for key in ("games", "moves", "turns", "ranking_roots", "updates")},
               "root_training": {key: fit[key] for key in ("selected_epoch", "train_pairs")},
               "paired_win_rate": arena["arena_comparison"]["paired_map_intervals"]["win_rate"],
               "paired_slow_regret": parent_heldout["paired_goal_regret"]}
        summary["rounds"].append(row)
        summary.pop("active_round")
        json_file(status_path, summary)
        print(json.dumps(row), flush=True)
        if stagnant >= 2:
            break
        parent_world, parent_arena_path, parent_arena = world, arena_path, arena["arena"]
    summary["stop"] = ("two_rounds_without_progress" if stagnant >= 2 else
                       "round_budget" if len(summary["rounds"]) == args.cycles else "time_budget")
    summary["elapsed_seconds"] = time.monotonic() - started
    json_file(status_path, summary)
    print(json.dumps({"stop": summary["stop"], "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "proposal", "starting-round", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=3600)
    args = parser.parse_args()
    if args.seed < 0 or args.cycles < 1 or args.seconds <= 0:
        parser.error("seed must be nonnegative and cycle and time budgets must be positive")
    run(args)


if __name__ == "__main__":
    main()
