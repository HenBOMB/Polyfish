"""Run interleaved, matched CPU self-play batches in isolated directories."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import shutil
import statistics
import subprocess
import time


# Two-sided 95% Student-t critical values, indexed by degrees of freedom.
T95 = [0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
       2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110,
       2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
       2.052, 2.048, 2.045, 2.042]


def interval(values, log=False):
    """Mean and paired-block t interval; log=True gives a geometric ratio."""
    values = [math.log(x) for x in values] if log else values
    mean = statistics.mean(values)
    if len(values) < 2:
        return {"estimate": math.exp(mean) if log else mean, "ci95": None}
    df = len(values) - 1
    critical = T95[df] if df < len(T95) else 1.96 + 2.4 / df
    margin = critical * statistics.stdev(values) / math.sqrt(len(values))
    bounds = [mean - margin, mean + margin]
    return {"estimate": math.exp(mean) if log else mean,
            "ci95": [math.exp(x) for x in bounds] if log else bounds}


RESOURCE_WRAPPER = """import json, resource, subprocess, sys
result = subprocess.run(sys.argv[2:])
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
with open(sys.argv[1], "w") as output:
    json.dump({"cpu": usage.ru_utime + usage.ru_stime, "max_rss": usage.ru_maxrss}, output)
sys.exit(result.returncode)
"""


def scheduled_fixed_games(games, share):
    return 2 * math.floor((games // 2) * share)


def run(args, binary, opponent, seed, block, arm, model):
    directory = args.output / f"block-{block:03d}" / arm
    directory.mkdir(parents=True)
    shutil.copyfile(model, directory / "model.safetensors")
    cmd = [
        str(binary), "--num-games", str(args.games),
        "--iteration", str(args.iteration), "--search-backend", "gumbel",
        "--gumbel-k", "2", "--mcts-iters", str(args.mcts), "--actors", "2",
        "--eval-servers", "1", "--fixed-opponent", opponent, "--fixed-share",
        str(args.share), "--study-seed", str(seed), "--tribe1", "Imperius",
        "--tribe2", "Bardur", "--symmetric=true",
    ]
    resource_file = directory / "resource.json"
    cmd = [sys.executable, "-c", RESOURCE_WRAPPER, str(resource_file)] + cmd
    start = time.monotonic()
    result = subprocess.run(cmd, cwd=directory, text=True, capture_output=True,
                            env={**os.environ, "POLYFISH_DEVICE": "cpu", "RAYON_NUM_THREADS": "3"})
    wall = time.monotonic() - start
    log = directory / "self_play.log"
    log.write_text(result.stdout + "\n" + result.stderr)
    if result.returncode:
        raise RuntimeError(f"self_play failed, see {log}")
    usage = json.loads(resource_file.read_text())
    cpu = usage["cpu"]
    max_rss = usage["max_rss"] * (1 if platform.system() == "Darwin" else 1024)
    study_dir = next(line.split(": ", 1)[1] for line in result.stdout.splitlines()
                     if line.startswith("Study output: "))
    metrics = json.loads((directory / study_dir / "metrics.json").read_text())
    study = metrics["study"]
    rows = study["learner_rows"]
    with (directory / metrics["games_file"]).open("rb") as shard:
        size = int.from_bytes(shard.read(8), "little")
        header = json.loads(shard.read(size))
    if any(header[k]["shape"][0] != rows for k in ("spatial_maps", "action_type", "values")):
        raise ValueError("saved tensor rows disagree with study metrics")
    if study["completed_games"] != args.games or metrics["aborted_games"] or not rows:
        raise ValueError("study dropped games or produced no learner rows")
    expected = scheduled_fixed_games(args.games, args.share)
    if study["fixed_games"] != expected:
        raise ValueError(f"{arm} completed {study['fixed_games']} fixed games, expected {expected}")
    return dict(study, block=block, arm=arm, seed=seed, cpu=cpu, wall=wall,
                rows_sec=rows / wall, cpu_per_k=cpu * 1000 / rows,
                games_hour=study["completed_games"] * 3600 / wall,
                max_rss_bytes=max_rss, avg_moves=metrics["avg_moves"],
                score_drift=metrics["score_drift_games"], aborted=metrics["aborted_games"],
                file=str(directory / metrics["games_file"]))


def summarize(blocks, baseline, challenger):
    fields = ("rows_sec", "cpu_per_k", "games_hour", "score_drift", "max_rss_bytes")
    result = {"blocks": len(blocks), "baseline": baseline, "challenger": challenger,
              "throughput_ratio": interval([b[challenger]["rows_sec"] / b[baseline]["rows_sec"]
                                            for b in blocks], log=True)}
    for field in fields:
        result[field] = {
            baseline: interval([b[baseline][field] for b in blocks]),
            challenger: interval([b[challenger][field] for b in blocks]),
            "paired_difference": interval([b[challenger][field] - b[baseline][field]
                                           for b in blocks]),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Use --iteration 1 for the 10-turn curriculum, or --iteration 31 for 45 turns. "
        "Run a separate output directory for each iteration and share."))
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "target/release/self_play",
                   help="self-play binary for the comparison")
    p.add_argument("--baseline-binary", type=Path,
                   help="compare two self-play binaries, both with Strategist as the fixed opponent")
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--iteration", type=int, default=1)
    p.add_argument("--mcts", type=int, default=4)
    p.add_argument("--blocks", type=int, default=None)
    p.add_argument("--share", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=820001)
    args = p.parse_args()
    args.blocks = args.blocks if args.blocks is not None else (10 if args.baseline_binary else 5)
    if args.games < 2 or args.games % 2 or args.blocks < 1 or not 0 <= args.share <= 1:
        p.error("expected even game count, positive blocks and share in [0, 1]")
    if args.share > 0 and scheduled_fixed_games(args.games, args.share) == 0:
        p.error("positive share must schedule at least one fixed-opponent game pair")
    args.output = args.output.resolve()
    args.binary = args.binary.resolve(strict=True)
    args.baseline_binary = args.baseline_binary.resolve(strict=True) if args.baseline_binary else None
    args.model = args.model.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    model = args.output / "model.safetensors"
    shutil.copyfile(args.model, model)
    config = dict(vars(args), sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2))
    if args.baseline_binary:
        arms = {"baseline": (args.baseline_binary, "strategist"), "candidate": (args.binary, "strategist")}
    else:
        arms = {"greedy": (args.binary, "greedy"), "strategist": (args.binary, "strategist")}
    baseline, challenger = arms
    blocks = []
    with (args.output / "timings.jsonl").open("x") as out:
        for block in range(args.blocks):
            seed = args.seed + max(100, args.games // 2) * block
            rows = {}
            for arm in list(arms)[::1 if block % 2 == 0 else -1]:
                binary, opponent = arms[arm]
                row = run(args, binary, opponent, seed, block, arm, model)
                rows[arm] = row
                print(json.dumps(row), file=out, flush=True)
                print(block, arm, row["learner_rows"], round(row["rows_sec"], 1), flush=True)
            blocks.append(rows)
    summary = summarize(blocks, baseline, challenger)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
