"""Run or summarize the paired learned-agent versus strategist league."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import re
import statistics

if __package__:
    from .strategist_study import PAIRS
else:
    from strategist_study import PAIRS


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outcome_counts(rows):
    counts = Counter()
    for row in rows:
        outcome = {"1": "learner_win", "2": "strategist_win", "draw": "draw"}.get(row["result"])
        if outcome is None:
            raise ValueError(f"invalid or dropped result: {row['result']}")
        counts[outcome] += 1
        counts[f"{outcome}_{'elimination' if row['decisive'] else 'score'}"] += 1
    lengths = [row["turn"] for row in rows if "turn" in row]
    return {"games": len(rows), **dict(sorted(counts.items())),
            "lengths": len(lengths), "mean_turns": statistics.mean(lengths) if lengths else None}


def summarize(directory, seeds, seed_base, seed_stride):
    all_rows = []
    matchups = {}
    for i, (tribe1, tribe2) in enumerate(PAIRS):
        name = f"{tribe1}-{tribe2}"
        path = directory / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        expected = {(seed_base + i * seed_stride + j, swap)
                    for j in range(seeds) for swap in (False, True)}
        observed = [(row["seed"], row["swap"]) for row in rows]
        if len(observed) != len(expected) or set(observed) != expected:
            raise ValueError(f"{name}: missing, duplicate, or unexpected seed/seat games "
                             f"({len(observed)} rows, {len(expected)} expected)")
        log = directory / f"{name}.log"
        if log.exists():
            turns = {(int(seed), swap == "true"): int(turn) for seed, swap, turn in re.findall(
                r"Game seed (\d+) \(swap (true|false)\) was decisive at turn (\d+)", log.read_text())}
            for row in rows:
                if row["decisive"]:
                    row["turn"] = turns[row["seed"], row["swap"]]
                else:
                    row["turn"] = row["max_turns"]
        matchups[name] = {"overall": outcome_counts(rows),
                          "learner_seat_1": outcome_counts([r for r in rows if not r["swap"]]),
                          "learner_seat_2": outcome_counts([r for r in rows if r["swap"]])}
        all_rows.extend(rows)
    return {"overall": outcome_counts(all_rows),
            "learner_seat_1": outcome_counts([r for r in all_rows if not r["swap"]]),
            "learner_seat_2": outcome_counts([r for r in all_rows if r["swap"]]),
            "matchups": matchups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory, or existing directory with --summarize")
    parser.add_argument("--binary", type=Path, help="arena binary")
    parser.add_argument("--model", type=Path, help="compatible learner checkpoint")
    parser.add_argument("--summarize", action="store_true", help="summarize existing JSONL files without running games")
    parser.add_argument("--seeds", type=int, default=32, help="paired seeds per matchup; two games per seed")
    parser.add_argument("--seed", type=int, default=2110001)
    parser.add_argument("--seed-stride", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mcts", type=int, default=4)
    parser.add_argument("--gumbel-k", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=45)
    args = parser.parse_args()
    if args.seeds < 1 or args.seed_stride < args.seeds or min(args.workers, args.threads, args.mcts, args.gumbel_k, args.max_turns) < 1:
        parser.error("counts must be positive and seed stride must be at least the number of seeds")
    directory = args.output.resolve()
    if not args.summarize:
        if not args.binary or not args.model:
            parser.error("--binary and --model are required for a run")
        binary, model = args.binary.resolve(strict=True), args.model.resolve(strict=True)
        directory.mkdir(parents=True, exist_ok=False)
        commands = []
        for i, (tribe1, tribe2) in enumerate(PAIRS):
            name = f"{tribe1}-{tribe2}"
            commands.append([str(binary), "--model1", str(model), "--backend1", "gumbel",
                             "--mcts", str(args.mcts), "--gumbel-k", str(args.gumbel_k),
                             "--games", str(args.seeds), "--max-turns", str(args.max_turns),
                             "--workers", str(args.workers), "--seed", str(args.seed + i * args.seed_stride),
                             "--fixed-opponent", "strategist", "--json-out", str(directory / f"{name}.jsonl"),
                             "--tribe1", tribe1, "--tribe2", tribe2])
        metadata = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "binary": str(binary), "binary_sha256": sha256(binary),
                    "model": str(model), "model_sha256": sha256(model),
                    "settings": vars(args), "environment": {"POLYFISH_DEVICE": "cpu", "RAYON_NUM_THREADS": str(args.threads)},
                    "commands": commands}
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
        for (tribe1, tribe2), command in zip(PAIRS, commands):
            log = directory / f"{tribe1}-{tribe2}.log"
            with log.open("w") as stream:
                result = subprocess.run(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT,
                                        env={**os.environ, **metadata["environment"]})
            print(f"{tribe1}-{tribe2}: exit {result.returncode} ({log})", flush=True)
            if result.returncode:
                raise RuntimeError(f"arena failed; inspect {log}")
    summary = summarize(directory, args.seeds, args.seed, args.seed_stride)
    if not args.summarize:
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
