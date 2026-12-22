"""Expand tuned-A1 training drafts on fresh Strategist maps; never collect held-out maps."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

ENGINE_DIR = Path(__file__).resolve().parents[1]
DIAG = ENGINE_DIR / "diagnostics"
OUT = DIAG / "action_dependencies"
BACKBONE = DIAG / "slow_joint_sigreg_20261121/run400/ema.pt"
SPLIT = BACKBONE.with_name("split.json")
TUNED = DIAG / "a1_energy_repair/train/snapshots/step_01500/proposals.pt"
sys.path.insert(0, str(ENGINE_DIR))

TRIBES = ("Imperius", "Bardur", "Oumaji", "Kickoo", "XinXi", "Zebasi", "AiMo", "Vengir",
          "Luxidoor", "Quetzali", "Hoodrick", "Yadakk")


def link(source, destination):
    source = source.resolve(strict=True)
    if destination.is_symlink():
        if destination.resolve(strict=True) != source:
            raise ValueError(f"existing link points elsewhere: {destination}")
    elif destination.exists():
        raise ValueError(f"refusing to replace existing path: {destination}")
    else:
        destination.symlink_to(source, target_is_directory=source.is_dir())


def immutable_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"existing configuration differs: {path}")
    else:
        write_json(path, value)


def inventory(directory, seeds):
    counts, slots = Counter(), Counter()
    for seed in seeds:
        for row in read_shard(directory / f"{seed}.jsonl.gz"):
            if row["type"] != "decision":
                continue
            for draft in row["drafts"]:
                moves = draft["moves"]
                invalid = draft["first_invalid"]
                counts["drafts"] += 1
                if invalid is None:
                    counts["fully_legal"] += 1
                    continue
                if not 0 < invalid < len(moves):
                    raise ValueError(f"invalid repair index on map {seed}")
                path = row["paths"][draft["repair"]]
                prefix = len(draft["states"]) - 1
                if (prefix != invalid or path["moves"][:prefix] != moves[:prefix]
                        or path["states"][:prefix + 1] != draft["states"]
                        or moves[invalid] in row["states"][draft["states"][-1]]["legal"]):
                    raise ValueError(f"bad exact repair certificate on map {seed}")
                counts["repaired"] += 1
                slots[str(invalid)] += 1
                bad, prior = moves[invalid], moves[:invalid]
                duplicate = bad in prior
                counts["duplicate_failed_action"] += duplicate
                counts["nonduplicate_failed_action"] += not duplicate
                # These are action-coordinate indicators, not proofs of cause.
                counts["prior_step_vacated_failed_source"] += any(
                    move[0] == 2 and move[1] == bad[1] for move in prior)
                counts["prior_step_used_failed_destination"] += any(
                    move[0] == 2 and bad[0] == 2 and move[2] == bad[2] for move in prior)
                counts["tactical_five_repairs"] += len(path["moves"]) == 5 and all(
                    move[0] != 10 for move in path["moves"])
    return {"maps": len(seeds), **counts, "first_invalid_slot": dict(slots),
            "category_note": "Coordinate indicators may overlap and do not establish failure cause."}


def combine(old, fresh, old_verified, fresh_verified, destination, old_seeds, new_seeds, backbone):
    old_manifest = read_json(old / "manifest.json")
    new_manifest = read_json(fresh / "manifest.json")
    for manifest, seeds in ((old_manifest, old_seeds), (new_manifest, new_seeds)):
        if (manifest["schema"] != FEATURE_SCHEMA or manifest["backbone_sha256"] != backbone
                or manifest["seeds"] != seeds):
            raise ValueError("feature manifest does not match the model and split")
    destination.mkdir(parents=True, exist_ok=True)
    shards = {}
    from safetensors import safe_open
    for directory, verified, manifest, seeds in ((old, old_verified, old_manifest, old_seeds),
                                                   (fresh, fresh_verified, new_manifest, new_seeds)):
        for seed in seeds:
            source = directory / f"{seed}.safetensors"
            if not source.is_file() or str(seed) not in manifest["shards"]:
                raise ValueError(f"missing feature shard {source}")
            metadata = manifest["shards"][str(seed)]
            with safe_open(source, framework="pt") as shard:
                stored = json.loads(shard.metadata()["manifest"])
            if stored != metadata or metadata["source_sha256"] != sha256(verified / f"{seed}.jsonl.gz"):
                raise ValueError(f"feature shard or exact source mismatch: {source}")
            link(source, destination / source.name)
            shards[str(seed)] = metadata
    immutable_json(destination / "manifest.json", {
        "schema": FEATURE_SCHEMA, "backbone_sha256": backbone, "seeds": old_seeds + new_seeds,
        "shards": shards, "source_manifests": {"original": sha256(old / "manifest.json"),
                                                "fresh": sha256(fresh / "manifest.json")}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT / "expanded_corpus")
    parser.add_argument("--original-corpus", type=Path, default=OUT / "corpus")
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--proposal", type=Path, default=TUNED)
    parser.add_argument("--base-seed", type=int, default=90680000)
    parser.add_argument("--maps", type=int, default=384)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--roots-per-board", type=int, default=2)
    args = parser.parse_args()
    global prepare, clean_env, identity, read_json, write_json, FEATURE_SCHEMA, read_shard, sha256
    from prepare_action_dependency_corpus import prepare
    from run_action_sequence_experiment import clean_env, identity, read_json, write_json
    from world_pilot_sequence_data import FEATURE_SCHEMA, read_shard, sha256
    if args.maps < 1 or args.roots_per_board < 1:
        parser.error("maps and roots-per-board must be positive")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    original = read_json(args.split)
    all_old = [seed for part in ("train", "validation", "test") for seed in original[part]]
    seeds = list(range(args.base_seed, args.base_seed + args.maps))
    reserved = read_json(ENGINE_DIR / "tests/fixtures/eval_seeds.json")["seeds"]
    reserved = {row["seed"] if isinstance(row, dict) else row for row in reserved}
    if len(set(all_old)) != len(all_old) or set(seeds) & (set(all_old) | reserved):
        raise ValueError("fresh seeds overlap the locked split or reserved evaluation seeds")
    entries = [{"seed": seed, "tribe1": TRIBES[i % 12], "tribe2": TRIBES[(i + 3) % 12]}
               for i, seed in enumerate(seeds)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fresh = args.output_dir / "fresh"
    fresh.mkdir(exist_ok=True)
    seed_dir = fresh / "seeds"
    seed_dir.mkdir(exist_ok=True)
    immutable_json(seed_dir / "train_seeds.json", {"seeds": entries})
    fresh_split = {**original, "train": seeds}
    split_path = fresh / "split.json"
    immutable_json(split_path, fresh_split)
    combined_split = {**original, "train": original["train"] + seeds}
    immutable_json(args.output_dir / "split.json", combined_split)
    panel = fresh / "panel"
    panel.mkdir(exist_ok=True)
    pending = [entry for entry in entries if not (panel / f"{entry['seed']}.jsonl.gz").is_file()]
    if pending:
        pending_path = fresh / "pending_panel.json"
        write_json(pending_path, {"seeds": pending})
        subprocess.run([args.engine, "graph-fork-panel", "--output", panel, "--seed-file", pending_path,
                        "--games", str(len(pending)), "--max-turns", "30", "--fixed-policy", "strategist",
                        "--goal-executor", "strategist"], cwd=ENGINE_DIR, env=clean_env(), check=True)
        pending_path.unlink()
    # The helper generates exact root records, natural drafts, exact repairs and cached features.
    work = SimpleNamespace(output_dir=fresh / "corpus", reference=fresh / "reference", split=split_path,
                           seed_dir=seed_dir, panel=panel, engine=args.engine, checkpoint=args.checkpoint,
                           proposal=args.proposal, device=args.device, roots_per_board=args.roots_per_board)
    prepare(work, "train")
    report = inventory(work.output_dir / "verified/train", seeds)
    write_json(args.output_dir / "fresh_inventory.json", report)
    combined = args.output_dir / "features"
    combine(args.original_corpus / "features/train", work.output_dir / "features/train",
            args.original_corpus / "verified/train", work.output_dir / "verified/train", combined / "train",
            original["train"], seeds, identity(args.checkpoint)["sha256"])
    # Link directories without reading or rewriting held-out shards or manifests.
    for part in ("validation", "test"):
        link(args.original_corpus / "features" / part, combined / part)
    print(f"Expanded feature registry: {combined}", flush=True)


if __name__ == "__main__":
    main()
