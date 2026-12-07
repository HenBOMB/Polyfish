"""Alternate matched CPU self-play batches in a new isolated directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time


def run(args, opponent, seed):
    cmd = [
        str(args.binary.resolve()), "--num-games", str(args.games),
        "--iteration", str(args.iteration), "--search-backend", "gumbel",
        "--gumbel-k", "2", "--mcts-iters", str(args.mcts), "--actors", "2",
        "--eval-servers", "1", "--fixed-opponent", opponent, "--fixed-share",
        str(args.share), "--study-seed", str(seed), "--tribe1", "Imperius",
        "--tribe2", "Bardur", "--symmetric=true",
    ]
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic()
    result = subprocess.run(cmd, cwd=args.output, text=True, capture_output=True,
                            env={**os.environ, "POLYFISH_DEVICE": "cpu", "RAYON_NUM_THREADS": "3"})
    wall = time.monotonic() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    log = args.output / f"{opponent}-{seed}.log"
    log.write_text(result.stdout + "\n" + result.stderr)
    if result.returncode:
        raise RuntimeError(f"self_play failed, see {log}")
    directory = next(line.split(": ", 1)[1] for line in result.stdout.splitlines()
                     if line.startswith("Study output: "))
    metrics = json.loads((args.output / directory / "metrics.json").read_text())
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    study = metrics["study"]
    rows = study["learner_rows"]
    with (args.output / metrics["games_file"]).open("rb") as shard:
        size = int.from_bytes(shard.read(8), "little")
        header = json.loads(shard.read(size))
    if any(header[k]["shape"][0] != rows for k in ("spatial_maps", "action_type", "values")):
        raise ValueError("saved tensor rows disagree with study metrics")
    if study["completed_games"] != args.games or metrics["aborted_games"]:
        raise ValueError("study dropped games")
    return dict(study, cpu=cpu, wall=wall, rows_sec=rows / wall,
                cpu_per_k=cpu * 1000 / rows, avg_moves=metrics["avg_moves"],
                score_drift=metrics["score_drift_games"], aborted=metrics["aborted_games"],
                file=metrics["games_file"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, default=Path("target/release/self_play"))
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--iteration", type=int, default=1)
    p.add_argument("--mcts", type=int, default=4)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--share", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=820001)
    args = p.parse_args()
    if args.games < 2 or args.games % 2 or args.blocks < 1 or not 0 <= args.share <= 1:
        p.error("expected even game count, positive blocks and share in [0, 1]")
    args.output.mkdir(parents=True, exist_ok=False)
    model = args.output / "model.safetensors"
    shutil.copyfile(args.model, model)
    config = dict(vars(args), sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2))
    with (args.output / "timings.jsonl").open("x") as out:
        for block in range(args.blocks):
            seed = args.seed + max(100, args.games // 2) * block
            arms = ["greedy", "strategist"]
            for arm in arms[::1 if block % 2 == 0 else -1]:
                row = run(args, arm, seed)
                print(json.dumps(row), file=out, flush=True)
                print(block, arm, row["learner_rows"], round(row["rows_sec"], 1), flush=True)


if __name__ == "__main__":
    main()
