"""Fit the root ranker on exact forks of a completed online collection round."""

import gzip
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from world_pilot_actor_search import engine_session
from world_pilot_graph import goal_codes
from world_pilot_graph_eval import export_metal, load
from world_pilot_latent_arena import encode
from world_pilot_root_distill import DATA_SCHEMA, legal_root_rows, root_candidates, sha256, train


ROOT = Path(__file__).resolve().parent
ROOT_WIDTH = 12
ROOT_DEPTH = 5
ROOTS_PER_GAME = 4
GOAL_NAMES = ("reach", "defend", "reserve")


def data_identity(paths):
    return {path.name: sha256(path) for path in paths}


def round_dir(checkpoint, digest):
    return checkpoint.with_name(checkpoint.name + ".root") / digest


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def teacher_env(proposal):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("POLYFISH_LATENT_SEQUENCE_")
           and not key.startswith("POLYFISH_PILOT_A1_")
           and key not in {"POLYFISH_PILOT_ROOT_RANKER", "POLYFISH_PILOT_DEFER_FOLLOWUP_ENDTURN"}}
    return {**env, "POLYFISH_LATENT_PROPOSAL": str(proposal)}


def replay_batch(model, request, samples, validation):
    boards = request("begin", roots=[row["id"] for row in samples])
    choices = [0] * len(samples)
    if request("native_plan", choices=choices) != choices:
        raise ValueError("the engine did not keep the factual goals")
    drafts = request("native_search")
    audits = request("audit_many", sequences=[[path["moves"] for path in paths] for paths in drafts],
                     capture_endpoint=True)
    endpoints = [entry for group in audits for entry in group]
    if not endpoints or any(entry.get("legal_prefix", 0) < 1 for entry in endpoints):
        raise ValueError("the root slate contains a draft without a legal first action")
    values = []
    for offset in range(0, len(endpoints), 128):
        frames = [{"packed": row["endpoint_packed"]} for row in endpoints[offset:offset + 128]]
        _, z = encode(model, frames, "cpu")
        values.extend(model.value(z).flatten().tanh().tolist())
    values = iter(values)
    goals = [goal_codes(board["goals"])[0] for board in boards]
    logits, features = root_candidates(model, boards, goals, "cpu")
    for sample, board, goal, paths, exacts, scores, inputs in zip(
            samples, boards, goals, drafts, audits, logits, features, strict=True):
        seed, turn, seat = (sample[key] for key in ("seed", "turn", "seat"))
        exact = {}
        for path, endpoint in zip(paths, exacts, strict=True):
            root = path["root_index"]
            if root in exact or path["moves"][0] != board["moves"][root]:
                raise ValueError("draft root disagrees with the verified legal list")
            exact[root] = (endpoint["end_progress"], next(values))
        yield {"group_id": f"{seed}:{seat}:{turn}", "seed": seed, "turn": turn, "seat": seat,
               "panel": GOAL_NAMES[goal[0]], "goal": board["goals"][0],
               "candidates": legal_root_rows(board["moves"], exact, scores, inputs,
                                            include_unjudged=validation)}


@torch.inference_mode()
def collect(args, paths, digest, output, provenance):
    seeds = [int(path.name.removesuffix(".jsonl.gz")) for path in paths]
    fixed = json.loads((ROOT / "tests/fixtures/eval_seeds.json").read_text())["seeds"]
    if len(set(seeds)) != len(seeds) or set(seeds) & {row["seed"] if isinstance(row, dict) else row for row in fixed}:
        raise ValueError("root round map seeds are duplicated or overlap the fixed arena")
    random.Random(args.seed).shuffle(seeds)
    validation = set(seeds[:max(1, len(seeds) // 5)])
    manifest = output / "seeds.json"
    json_file(manifest, {"seeds": [{"seed": seed} for seed in seeds]})
    model, _ = load(args.output, "cpu")
    metal = output / "metal"
    export_metal(args.output, metal)
    command = [str(args.root_engine), "graph-actor-search-probe",
               "--replay-input", str(args.data), "--factual-roots-per-game", str(ROOTS_PER_GAME),
               "--seed-file", str(manifest), "--games", str(len(seeds)),
               "--model", str(args.output), "--native-model", str(metal),
               "--search-width", str(ROOT_WIDTH), "--search-depth", str(ROOT_DEPTH)]
    with engine_session(command, env=teacher_env(args.root_proposal)) as (request, samples):
        if {row["seed"] for row in samples} != set(seeds):
            raise ValueError("exact root replay missed at least one source game")
        for split in ("train", "validation"):
            is_validation = split == "validation"
            items = [row for row in samples if (row["seed"] in validation) == is_validation]
            with gzip.open(output / f"{split}.jsonl.gz", "wt", compresslevel=1) as stream:
                stream.write(json.dumps({"schema": DATA_SCHEMA, "split": split, "backbone_sha256": digest,
                                         "teacher": provenance}, separators=(",", ":")) + "\n")
                for start in range(0, len(items), 16):
                    for row in replay_batch(model, request, items[start:start + 16], is_validation):
                        stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def fit_round(args, paths, inputs, previous_digest):
    digest = sha256(args.output)
    destination = round_dir(args.output, digest)
    previous = round_dir(args.resume, previous_digest) / "root_ranker.safetensors" if previous_digest else None
    expected = {"backbone_sha256": digest, "games": inputs,
                "engine_sha256": sha256(args.root_engine), "proposal_sha256": sha256(args.root_proposal),
                "width": ROOT_WIDTH, "depth": ROOT_DEPTH, "turn_starts_per_game": ROOTS_PER_GAME,
                "target": "exact legal prefix progress then frozen critic", "seed": args.seed,
                "epochs": args.root_epochs,
                "initial_ranker_sha256": sha256(previous) if previous and previous.is_file() else None}
    if (destination / "round.json").is_file():
        report = json.loads((destination / "round.json").read_text())
        if report["inputs"] != expected:
            raise ValueError("existing root fit used different inputs")
        if report["status"] == "trained" and sha256(destination / "root_ranker.safetensors") != report["ranker_sha256"]:
            raise ValueError("existing root ranker differs from its completed round")
        return {**report, "output": str(destination)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "round"
        stage.mkdir()
        if len(paths) < 2:
            result = {"status": "insufficient_maps", "reason": "need separate ranker train and validation maps"}
        else:
            collect(args, paths, digest, stage, expected)
            settings = SimpleNamespace(
                backbone=args.output, train_data=stage / "train.jsonl.gz",
                validation_data=stage / "validation.jsonl.gz", output_dir=stage,
                device="cpu", batch_size=64, epochs=args.root_epochs, lr=3e-4, weight_decay=1e-4,
                same_progress_margin=.02, seed=args.seed, skip_uninformative=True,
                initial_ranker=previous if previous and previous.is_file() else None,
                initial_backbone_sha=previous_digest,
            )
            result = train(settings)
            if result["status"] == "trained":
                result["ranker_sha256"] = sha256(stage / "root_ranker.safetensors")
        report = {"inputs": expected, **result}
        json_file(stage / "round.json", report)
        stage.rename(destination)
    return {**report, "output": str(destination)}
