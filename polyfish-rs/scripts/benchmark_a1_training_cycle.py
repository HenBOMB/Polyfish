"""Time a complete saved A1 self-play, training, and evaluation round."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve()
ENGINE_DIR = SCRIPT.parents[1]
sys.path.insert(0, str(ENGINE_DIR))

import numpy as np
import torch

from world_pilot_graph_data import Corpus
from world_pilot_graph_eval import evaluate as evaluate_observations, load
from world_pilot_legal_prefix_train import Prefixes, evaluate as evaluate_prefixes
from world_pilot_slow_eval import evaluate as evaluate_slow, paired_interval


def json_file(path, data):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    scratch.replace(path)


def last_json(path, field):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.startswith("{")]
    return next(row for row in reversed(rows) if field in row)


def stage(output, name, args, extra_env=None):
    log = output / f"{name}.log"
    commands = [str(arg) for arg in args]
    start = time.monotonic()
    with log.open("w") as stream:
        result = subprocess.run(commands, stdout=stream, stderr=subprocess.STDOUT,
                                env={**os.environ, **(extra_env or {})}, cwd=ENGINE_DIR)
    if result.returncode:
        raise RuntimeError(f"{name} exited with status {result.returncode}. See {log}")
    return time.monotonic() - start


def evaluate(args, previous=None):
    torch.set_num_threads(4)
    original = ENGINE_DIR / "diagnostics/slow_joint_sigreg_20261121/run400/split.json"
    panel = ENGINE_DIR / "diagnostics/goal_execution_20261207/panel"
    corpus = Corpus(sorted(panel.glob("*.jsonl.gz")), original)
    sets = corpus.parts("test")
    prefix_dir = ENGINE_DIR / "diagnostics/a1_prefix_encoder_lr"
    metadata = json.loads((prefix_dir / "test/metadata.json").read_text())
    prefixes = Prefixes(prefix_dir, "test", metadata["backbone_sha256"], encode_roots=True)
    seeds = set(range(args.seed, args.seed + args.games))
    if seeds & (set(corpus.split["test"]) | set(prefixes.metadata["seeds"])):
        raise ValueError("the new collection overlaps held-out map seeds")
    report = {"test_maps": len(corpus.split["test"]), "prefix_paths": len(prefixes), "fork_groups": len(sets[2]),
              "arms": {}}
    paths = {"starting": args.model, "trained": args.output / "world.pt"}
    if previous is not None:
        if any(previous[key] != report[key] for key in ("test_maps", "prefix_paths", "fork_groups")):
            raise ValueError("the held-out panel changed since the preceding round")
        report["arms"]["starting"] = previous["arms"]["trained"]
        del paths["starting"]
    for arm, path in paths.items():
        model, _ = load(path, "cpu")
        observed = evaluate_observations(model, sets, torch.device("cpu"), 0)
        fast = evaluate_prefixes(model, None, prefixes, np.arange(len(prefixes)),
                                 SimpleNamespace(device="cpu", batch=48))
        slow = evaluate_slow(model, sets[2], torch.device("cpu"))
        report["arms"][arm] = {"observed": observed, "fast": fast, "slow": slow}
    control, treatment = (report["arms"][arm]["slow"] for arm in ("starting", "trained"))
    report["paired_goal_regret"] = paired_interval(treatment, control)
    report["paired_distinct_goal_regret"] = paired_interval(treatment, control, distinct=True)
    json_file(args.output / "heldout.json", report)


def collect_and_train(args, started, settings, *, root_ranker=None):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    python = Path(sys.executable)
    durations = {}
    json_file(out / "settings.json", settings)
    game_env = {"POLYFISH_LATENT_PROPOSAL": str(args.proposal),
                "POLYFISH_LATENT_SEQUENCE_RANKED_FOLLOWUPS": "128",
                "POLYFISH_PILOT_COALESCE_INTERLEAVED": str(args.interleaved),
                "POLYFISH_PILOT_TIGHT_SEQUENCE": str(args.tight),
                "POLYFISH_PILOT_INFLIGHT": str(args.inflight)}
    if root_ranker is not None:
        game_env["POLYFISH_PILOT_ROOT_RANKER"] = str(root_ranker)
    durations["collect"] = stage(out, "collect", [args.engine, "graph-mirror", "--goal-executor", "a1",
        "--model", args.model, "--native-model", args.metal, "--games", args.games, "--base-seed", args.seed,
        "--max-turns", 30, "--native-workers", args.workers, "--native-batch-size", args.batch,
        "--native-evaluators", args.evaluators, "--native-coalesce-us", args.coalesce,
        "--self-play-temperature", .5, "--self-play-sampling-seed", 20261208, "--output", out / "games"], game_env)
    paths = sorted((out / "games").glob("*.jsonl.gz"))
    if [int(path.name.removesuffix(".jsonl.gz")) for path in paths] != list(range(args.seed, args.seed + args.games)):
        raise ValueError("incomplete self-play collection")
    json_file(out / "progress.json", durations)
    world = out / "world.pt"
    durations["train_with_root"] = stage(out, "train", [python, ENGINE_DIR / "world_pilot_graph_online.py",
        "--resume", args.resume, "--data", out / "games", "--output", world, "--device", "mps",
        "--batch", 32, "--independent-sampling", "--root-engine", args.engine, "--root-proposal", args.proposal],
        {"PYTORCH_ENABLE_MPS_FALLBACK": "0"})
    root = last_json(out / "train.log", "root_training")
    root_dir = Path(root["root_output"])
    if root["root_training"] != "trained":
        raise ValueError("the automatic ranker did not fit a checkpoint")
    durations["world_train"] = last_json(out / "train.log", "updates")["seconds"]
    durations["root_ranker"] = (root_dir / "round.json").stat().st_mtime - world.stat().st_mtime
    durations["pre_evaluation_wall"] = time.monotonic() - started
    json_file(out / "progress.json", durations)
    return durations


def run(args):
    out = args.output
    started = time.monotonic()
    python = Path(sys.executable)
    ignored = {"resume_evaluation", "heldout_only"}
    settings = {name: str(value) if isinstance(value, Path) else value
                for name, value in vars(args).items() if name not in ignored}
    if args.resume_evaluation:
        previous = json.loads((out / "settings.json").read_text())
        if {key: value for key, value in previous.items() if key not in ignored} != settings:
            raise ValueError("the evaluation retry must use the recorded cycle inputs and settings")
        durations = json.loads((out / "progress.json").read_text())
        if "train_with_root" not in durations:
            raise ValueError("evaluation retry needs a complete world and ranker fit")
    else:
        durations = collect_and_train(args, started, settings)
    world = out / "world.pt"
    root = last_json(out / "train.log", "root_training")
    root_dir = Path(root["root_output"])
    arena_dir = out / "arena"
    arena_dir.mkdir(exist_ok=args.resume_evaluation)
    evaluation_started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        heldout = pool.submit(stage, out, "heldout", [python, SCRIPT, *sys.argv[1:], "--heldout-only"])
        for arm, model, metal, ranker in (
                ("starting", args.model, args.metal, None),
                ("trained", world, root_dir / "metal", None),
                ("trained_root", world, root_dir / "metal", root_dir / "root_ranker.safetensors")):
            command = [python, ENGINE_DIR / "scripts/audit_a1_prefix_training.py", "--engine", args.engine,
                       "--checkpoint", model, "--metal-weights", metal, "--proposal", args.proposal,
                       "--output", arena_dir / (arm + ".json"), "--part", "all", "--arena-mode", "routine"]
            if arm == "starting" and args.arena_baseline:
                command.extend(("--arena-baseline", args.arena_baseline))
            if arm != "starting":
                command.extend(("--arena-compare", arena_dir / "starting.json"))
            if ranker:
                command.extend(("--root-ranker", ranker))
            durations[f"arena_{arm}"] = stage(out, f"{arm}_arena", command)
        durations["heldout"] = heldout.result()
    durations["evaluation_wall"] = time.monotonic() - evaluation_started
    if args.resume_evaluation:
        pre_evaluation = durations.get("pre_evaluation_wall", durations["collect"] + durations["train_with_root"])
        durations["total_measured_seconds"] = pre_evaluation + durations["evaluation_wall"]
        durations["evaluation_resumed"] = True
    else:
        durations["total_wall"] = time.monotonic() - started
    json_file(out / "cycle_seconds.json", durations)
    print(json.dumps(durations, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "resume", "metal", "proposal", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--arena-baseline", type=lambda path: Path(path).resolve())
    parser.add_argument("--seed", type=int, default=95120000)
    parser.add_argument("--games", type=int, default=512)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--coalesce", type=int, default=2500)
    parser.add_argument("--interleaved", type=int, choices=(0, 1), default=1)
    parser.add_argument("--tight", type=int, choices=(0, 1), default=0)
    parser.add_argument("--inflight", type=int, default=2)
    parser.add_argument("--evaluators", type=int, default=1)
    parser.add_argument("--resume-evaluation", action="store_true", help="Retry evaluation after a complete saved fit")
    parser.add_argument("--heldout-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.games, args.workers, args.batch, args.inflight, args.evaluators) < 1 or args.coalesce < 0:
        parser.error("games, workers, batch, inflight and evaluators must be positive and coalesce nonnegative")
    (evaluate if args.heldout_only else run)(args)


if __name__ == "__main__":
    main()
