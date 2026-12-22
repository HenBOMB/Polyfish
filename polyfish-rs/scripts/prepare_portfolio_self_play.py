"""Create and verify map-disjoint archives from two 512-game self-play batches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
import gzip
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import torch

from continue_strategic_forecast import combine
from portfolio_hierarchy import Hierarchy
from run_portfolio_planner import PROJECT, checkpoint_identity, log_json, read_json
from strategic_portfolio_targets import Dataset, load_split
from world_pilot_portfolio_train import load_portfolio


BATCH_SIZE = 512
TRIBES = ("Imperius", "Bardur", "Oumaji", "Kickoo", "XinXi", "Zebasi", "AiMo", "Vengir",
          "Luxidoor", "Quetzali", "Hoodrick", "Yadakk")
FOLDS = ("train", "validation", "test")


def manifest(directory, first_seed):
    reserved = {row["seed"] for row in read_json(PROJECT / "tests/fixtures/eval_seeds.json")["seeds"]}
    games = [{"seed": first_seed + i, "tribe1": TRIBES[i % len(TRIBES)], "tribe2": TRIBES[(i + 3) % len(TRIBES)]}
             for i in range(2 * BATCH_SIZE)]
    if reserved.intersection(row["seed"] for row in games):
        raise ValueError("a planned game overlaps the fixed arena")
    splits = {fold: [] for fold in FOLDS}
    rng = random.Random(20261210)
    for batch, train_count in enumerate((410, 409), 1):
        rows = games[(batch - 1) * BATCH_SIZE:batch * BATCH_SIZE]
        log_json(directory / f"batch{batch}_seeds.json", {"seeds": rows})
        shuffled = rows.copy()
        rng.shuffle(shuffled)
        for fold, part in zip(FOLDS, (shuffled[:train_count], shuffled[train_count:train_count + 51],
                                      shuffled[train_count + 51:]), strict=True):
            splits[fold].extend(sorted(part, key=lambda row: row["seed"]))
    log_json(directory / "split_plan.json", splits)


def generate(directory, engine, checkpoint, games_per_shard, device):
    runner = PROJECT / "scripts/run_portfolio_pilot.py"
    for batch in (1, 2):
        rows = read_json(directory / f"batch{batch}_seeds.json")["seeds"]
        archive = directory / f"batch{batch}_archive"
        archive.mkdir(exist_ok=True)
        finished = []
        for offset in range(0, BATCH_SIZE, games_per_shard):
            chunk = rows[offset:offset + games_per_shard]
            chunk_report = directory / f"batch{batch}_shard{offset:03}.json"
            filenames = {f"{row['seed']}.jsonl.gz" for row in chunk}
            if chunk_report.exists():
                stats = read_json(chunk_report)
                if not all((archive / name).is_file() for name in filenames):
                    raise ValueError(f"missing files for the completed shard {chunk_report}")
            else:
                with TemporaryDirectory(dir=directory) as temp:
                    scratch = Path(temp)
                    seeds = scratch / "seeds.json"
                    log_json(seeds, {"seeds": chunk})
                    subprocess.run([sys.executable, str(runner), "--mode", "self-play", "--game-mode", "might",
                                    "--engine", str(engine), "--checkpoint", str(checkpoint), "--device", device,
                                    "--seed-file", str(seeds), "--seed", str(chunk[0]["seed"]), "--games", str(len(chunk)),
                                    "--turns", "30", "--workers", "12", "--temperature", "0.5",
                                    "--data", str(scratch / "games"), "--report", str(scratch / "report.json")],
                                   check=True)
                    stats = read_json(scratch / "report.json")
                    written = {path.name for path in (scratch / "games").glob("*.jsonl.gz")}
                    if written != filenames or stats["maps"] != len(chunk):
                        raise ValueError("a self-play shard is incomplete")
                    for name in filenames:
                        (scratch / "games" / name).replace(archive / name)
                    log_json(chunk_report, stats)
            if {row["seed"] for row in stats["rows"] if row["terminal"]} != {row["seed"] for row in chunk}:
                raise ValueError(f"incorrect completed games in {chunk_report}")
            finished.append(stats)
            print(f"Self-play batch {batch}/2: {offset + len(chunk)}/{BATCH_SIZE} games", flush=True)
        result = {key: sum(report[key] for report in finished) for key in ("games", "maps", "seconds", "turns", "actions")}
        result.update(mode="self-play", game_mode="might", goal_free_actor=finished[0]["goal_free_actor"],
                      rows=[row for report in finished for row in report["rows"]])
        log_json(directory / f"batch{batch}_archive.json", result)


def trace_result(path, seed):
    with gzip.open(path, "rb") as stream:
        first = stream.readline()
        last, turns = first, 0
        for line in stream:
            last, turns = line, turns + 1
    begin, result = json.loads(first), json.loads(last)
    if (begin["type"], begin["seed"], result["type"], result["seed"]) != ("turn", seed, "result", seed):
        raise ValueError(f"{path}: expected a complete game trace for {seed}")
    return turns, result["max_turns"]


def repack(directory):
    seen = set()
    before = after = 0
    with TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / "game.jsonl.gz"
        while len(seen) < 2 * BATCH_SIZE:
            for path in sorted(directory.glob("batch*_archive/*.jsonl.gz")):
                if path in seen:
                    continue
                size = path.stat().st_size
                with gzip.open(path, "rb") as src, gzip.open(staged, "wb", compresslevel=6) as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                compressed = staged.stat().st_size
                if compressed < size:
                    staged.replace(path)
                before += size
                after += min(size, compressed)
                seen.add(path)
            print(f"Lossless archive compression: {len(seen)} games, {before - after:,} bytes saved", flush=True)
            if len(seen) < 2 * BATCH_SIZE:
                time.sleep(20)
    log_json(directory / "compression.json", {"games": len(seen), "bytes_before": before, "bytes_after": after})


def materialize(directory, shard_games, batches):
    splits = read_json(directory / "split_plan.json")
    sources = {}
    trace_count = {}
    turns = 0
    for batch in range(1, batches + 1):
        rows = read_json(directory / f"batch{batch}_seeds.json")["seeds"]
        report = read_json(directory / f"batch{batch}_archive.json")
        archive = directory / f"batch{batch}_archive"
        names = {path.name for path in archive.glob("*.jsonl.gz")}
        seeds = {row["seed"] for row in rows}
        if (len(seeds) != BATCH_SIZE or names != {f"{seed}.jsonl.gz" for seed in seeds}
                or report["mode"] != "self-play" or report["maps"] != BATCH_SIZE or report["game_mode"] != "might"
                or {row["seed"] for row in report["rows"] if row["terminal"]} != seeds):
            raise ValueError(f"batch {batch} did not finish its planned self-play games")
        for seed in seeds:
            path = archive / f"{seed}.jsonl.gz"
            count, cutoff = trace_result(path, seed)
            if cutoff != 30 or seed in sources:
                raise ValueError(f"unexpected cutoff or duplicate game for {seed}")
            sources[seed] = path
            trace_count[seed] = count
            turns += count
    ordered = [row["seed"] for fold in FOLDS for row in splits[fold]]
    if len(ordered) != 2 * BATCH_SIZE or len(set(ordered)) != len(ordered) or sources.keys() - set(ordered):
        raise ValueError("the split does not partition the verified games")

    shards = []
    for fold in FOLDS:
        for offset in range(0, len(splits[fold]), shard_games):
            rows = splits[fold][offset:offset + shard_games]
            if any(row["seed"] not in sources for row in rows):
                continue
            root = directory / "subsets" / f"{fold}_{offset // shard_games:02}"
            archive = root / f"{fold}_archive"
            archive.mkdir(parents=True, exist_ok=True)
            for row in rows:
                source = sources[row["seed"]]
                link = archive / source.name
                if link.exists():
                    if not link.samefile(source):
                        raise ValueError(f"incorrect archived seed behind {link}")
                else:
                    link.hardlink_to(source)
            log_json(root / f"{fold}_seeds.json", {"seeds": rows})
            log_json(root / f"{fold}_archive.json", {"game_mode": "might", "max_turns": 30, "rows": rows})
            shards.append({"split": fold, "archive_root": str(root), "games": len(rows),
                           "turns": sum(trace_count[row["seed"]] for row in rows)})
    used = {fold: sum(shard["games"] for shard in shards if shard["split"] == fold) for fold in FOLDS}
    if batches == 2 and used != {fold: len(splits[fold]) for fold in FOLDS}:
        raise ValueError("the final index omitted planned games")
    summary = {"games": len(sources), "turns": turns, "splits": used,
               "turns_by_split": {fold: sum(shard["turns"] for shard in shards if shard["split"] == fold)
                                  for fold in FOLDS},
               "shards": shards}
    log_json(directory / "corpus.json", summary)
    print(summary, flush=True)


def collect_fork_shard(shard, engine, hierarchy_path, starts_per_game):
    split, games = shard["split"], shard["games"]
    archive_root = Path(shard["archive_root"])
    output = archive_root / "forks_strategist"
    script = PROJECT / "scripts/run_portfolio_hierarchy.py"
    if not output.exists():
        with TemporaryDirectory(dir=archive_root) as temp:
            staged = Path(temp) / "forks"
            subprocess.run([sys.executable, str(script), "--engine", str(engine), "--hierarchy", str(hierarchy_path),
                            "--archive-root", str(archive_root), "--splits", split, "--scan-games", str(games),
                            f"--{split}-roots", str(starts_per_game * games), "--roots-per-map", "8",
                            "--workers", "4", "--opponent", "strategist", "--no-probes", "--proposed-only",
                            "--up-to-roots", "--batch-roots", "12", "--output", str(staged)], check=True)
            staged.replace(output)
    metadata = read_json(output / "collection.json")
    stats = metadata["splits"][split]
    print(f"Verified {archive_root.name}: {stats['roots']} starts, {stats['branches']} branches", flush=True)
    return {**shard, "labeled": str(output), "stats": stats}


def collect_forks(directory, engine, hierarchy_path, parallel, starts_per_game):
    corpus = read_json(directory / "corpus.json")
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        labeled = list(pool.map(lambda shard: collect_fork_shard(shard, engine, hierarchy_path, starts_per_game),
                                corpus["shards"]))
    log_json(directory / "forks.json", {"checkpoint": checkpoint_identity(hierarchy_path), "shards": labeled})


def prepare(directory, *, splits=FOLDS):
    torch.set_num_threads(4)
    labeled = read_json(directory / "forks.json")
    hierarchy_path = Path(labeled["checkpoint"]["path"])
    if checkpoint_identity(hierarchy_path) != labeled["checkpoint"]:
        raise ValueError("the fixed hierarchy changed after label collection")
    source = torch.load(hierarchy_path, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    if checkpoint_identity(actor_path) != source["actor"]["base"]:
        raise ValueError("the frozen board encoder changed")
    actor, _ = load_portfolio(actor_path, "cpu")
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(source["state"])
    plan = read_json(directory / "split_plan.json")
    output = directory / "prepared"
    output.mkdir(exist_ok=True)
    files = {}
    ranker = read_json(Path(labeled["shards"][0]["labeled"]) / "collection.json")["ranker"]
    for split in splits:
        prepared = None
        for shard in labeled["shards"]:
            if shard["split"] != split:
                continue
            data = load_split(split, (Path(shard["labeled"]),), source, ranker, hierarchy, actor, None)
            if len(data.seeds) != shard["stats"]["roots"] or data.replies.shape[:3] != (len(data.seeds), 1, 3):
                raise ValueError("the labeled roots do not match the saved goal slates")
            prepared = data if prepared is None else combine(prepared, data)
        if prepared is None or set(prepared.seeds) - {row["seed"] for row in plan[split]}:
            raise ValueError("prepared fork labels are missing or overlapping another split")
        path = output / f"{split}.pt"
        state = {field.name: getattr(prepared, field.name) for field in fields(Dataset)}
        state["goals"] = prepared.goals.tolist()
        with TemporaryDirectory(dir=output) as temp:
            staged = Path(temp) / path.name
            torch.save(state, staged)
            staged.replace(path)
        distinct_results = prepared.outcomes.amax(-1) > prepared.outcomes.amin(-1)
        files[split] = {"checkpoint": checkpoint_identity(path), "roots": len(prepared.seeds),
                        "maps": len(set(prepared.seeds)), "goal_targets": prepared.outcomes.numel(),
                        "distinct_results": int(distinct_results.sum()), "nonterminal_targets": int(prepared.live.sum())}
        print({"split": split, **files[split]}, flush=True)
    log_json(output / "prepared.json", {"hierarchy": labeled["checkpoint"], "actor": source["actor"], "ranker": ranker,
                                         "opponent": "strategist", "splits": files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "generate", "repack", "index", "fork", "prepare"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=96588000)
    parser.add_argument("--shard-games", type=int, default=64)
    parser.add_argument("--index-batches", type=int, choices=(1, 2), default=2)
    parser.add_argument("--games-per-process", type=int, default=128)
    parser.add_argument("--engine", type=Path, default=PROJECT / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "checkpoints/portfolio_20261209/actor_960.pt")
    parser.add_argument("--hierarchy", type=Path, default=PROJECT / "diagnostics/portfolio_hierarchy_20261209/fit1.pt")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--fork-workers", type=int, default=3)
    parser.add_argument("--starts-per-game", type=int, default=2)
    args = parser.parse_args()
    if min(args.shard_games, args.games_per_process, args.fork_workers, args.starts_per_game) < 1:
        parser.error("shards must contain at least one game")
    directory = args.output.resolve()
    if args.stage == "plan":
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "split_plan.json").exists():
            raise ValueError("the seed manifests were already planned")
        manifest(directory, args.first_seed)
    elif args.stage == "generate":
        generate(directory, args.engine.resolve(), args.checkpoint.resolve(), args.games_per_process, args.device)
    elif args.stage == "repack":
        repack(directory)
    elif args.stage == "index":
        materialize(directory, args.shard_games, args.index_batches)
    elif args.stage == "fork":
        collect_forks(directory, args.engine.resolve(), args.hierarchy.resolve(), args.fork_workers, args.starts_per_game)
    else:
        prepare(directory)


if __name__ == "__main__":
    main()
