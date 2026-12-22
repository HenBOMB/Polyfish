"""Collect exact legal prefix targets for A1 transition, proposal and root training."""

import argparse
import base64
from collections import Counter
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from collect_root_distillation import choose_boards
from prepare_action_dependency_corpus import BACKBONE, PANEL, SEED_DIR, SPLIT
from run_action_sequence_experiment import BASELINE, DIAG, ENGINE_DIR, identity, read_json, write_json
from world_pilot_actor_search import END_TURN, engine_session, require_device
from world_pilot_graph import BOARD, VISIBILITY, goal_codes
from world_pilot_graph_eval import load
from world_pilot_latent_arena import encode
from world_pilot_root_distill import legal_root_rows, root_candidates
from world_pilot_sequence_data import ACTION_IDS
from world_pilot_sequence_model import PAD


SCHEMA = "polyfish-legal-prefix-v1"
DEPTH = 5
PAD_CODE = (12, 121, 121, 192)
PANELS = ("reach", "defend", "reserve")


class Corpus:
    def __init__(self, observation_stream=None):
        self.observation_stream = observation_stream
        self.boards = []
        self.latent = []
        self.visible = []
        self.legal = []
        self.progress = []
        self.states = []
        self.moves = []
        self.length = []
        self.goal = []
        self.seed = []
        self.group = []
        self.counts = Counter()

    def state(self, row, embeddings, seen):
        frame = row["packed"]
        allowed = tuple(sorted({ACTION_IDS[tuple(code)] for code in row["legal"] if tuple(code) in ACTION_IDS}))
        key = frame, allowed, row["progress"]
        if key not in seen:
            h, z, visible = embeddings[frame]
            seen[key] = len(self.boards)
            if self.observation_stream is not None:
                self.observation_stream.write(json.dumps({"state": len(self.boards), **row},
                                                         separators=(",", ":")) + "\n")
            self.boards.append(h)
            self.latent.append(z)
            self.visible.append(visible)
            self.legal.append(allowed)
            self.progress.append(row["progress"])
        return seen[key]

    def path(self, sequence, audit, embeddings, seen, goal, seed):
        prefix = audit["prefix_states"]
        if not prefix or len(prefix) > DEPTH + 1:
            raise ValueError(f"invalid legal prefix on map {seed}")
        length = len(prefix) - 1
        if length > len(sequence) or any(code[0] == END_TURN for code in sequence[:length]):
            raise ValueError(f"the legal prefix advanced past the recorded actions on map {seed}")
        expected_legal = length + int(length < len(sequence) and sequence[length][0] == END_TURN
                                      and audit["stop_reason"] == "end_turn")
        if expected_legal != audit["legal_prefix"]:
            raise ValueError(f"the number of saved states disagrees with Rust on map {seed}")
        if any(code not in board["legal"] for code, board in zip(sequence[:length], prefix, strict=False)):
            raise ValueError(f"the trace contains an invalid executed action on map {seed}")
        state_ids = [self.state(row, embeddings, seen) for row in prefix]
        self.states.append(state_ids + [-1] * (DEPTH + 1 - len(state_ids)))
        self.moves.append([*sequence, *([PAD_CODE] * (DEPTH - len(sequence)))])
        self.length.append(length)
        self.goal.append(goal)
        self.seed.append(seed)
        self.group.append(self.counts["boards"])
        self.counts["paths"] += 1
        self.counts["non_end_transitions"] += length
        self.counts[f"legal_depth_{length}"] += 1
        self.counts["illegal_suffixes"] += audit["stop_reason"] in ("illegal_move", "commit_failed")
        return prefix[-1]

    def save(self, output):
        legal = np.full((len(self.legal), max(1, max(map(len, self.legal)))), PAD, dtype=np.int16)
        for i, ids in enumerate(self.legal):
            legal[i, :len(ids)] = ids
        temp = output / "staging.npz"
        np.savez_compressed(temp, h=np.stack(self.boards), z=np.stack(self.latent),
                            visible=np.stack(self.visible), legal=legal,
                            progress=np.asarray(self.progress, dtype=np.int16),
                            states=np.asarray(self.states, dtype=np.int32),
                            moves=np.asarray(self.moves, dtype=np.int16),
                            length=np.asarray(self.length, dtype=np.uint8),
                            goal=np.asarray(self.goal, dtype=np.int16),
                            seed=np.asarray(self.seed, dtype=np.int64),
                            group=np.asarray(self.group, dtype=np.int32))
        temp.replace(output / "data.npz")


def frozen_embeddings(model, groups, device):
    states = {row["packed"]: row for group in groups for path in group for row in path["prefix_states"]}
    features = {}
    values = {}
    items = list(states.values())
    for start in range(0, len(items), 128):
        chunk = items[start:start + 128]
        h, z = encode(model, chunk, device)
        scores = model.value(z).flatten().tanh().cpu().tolist()
        h = h.cpu().half().numpy()
        z = z.cpu().half().numpy()
        if not (np.isfinite(h).all() and np.isfinite(z).all()):
            raise ValueError("nonfinite frozen latent in exact prefix targets")
        for row, spatial, latent, value in zip(chunk, h, z, scores, strict=True):
            frame = row["packed"]
            visible = np.frombuffer(base64.b64decode(frame), dtype="<f4",
                                    count=BOARD, offset=4 * VISIBILITY * BOARD) > .5
            features[frame] = spatial, latent, visible.reshape(11, 11)
            values[frame] = value
    return features, values


def append_batch(args, model, corpus, rank_stream, boards, archived, goals, searches, audits):
    embeddings, values = frozen_embeddings(model, audits, args.device)
    with_features = rank_stream is not None
    goal_tuples = [goal_codes([board["goals"][goal]])[0] for board, goal in zip(boards, goals, strict=True)]
    logits, features = root_candidates(model, boards, goal_tuples, args.device, with_features) if with_features else (None, None)
    for i, (board, meta, goal, paths, replay) in enumerate(zip(boards, archived, goal_tuples, searches, audits, strict=True)):
        if not paths or len(paths) != len(replay):
            raise ValueError(f"native and exact candidate counts differ on map {meta['seed']}")
        exact = {}
        seen = {}
        for path, audit in zip(paths, replay, strict=True):
            sequence = path["moves"]
            if not sequence or len(sequence) > DEPTH or board["moves"][path["root_index"]] != sequence[0]:
                raise ValueError(f"invalid candidate root on map {meta['seed']}")
            endpoint = corpus.path(sequence, audit, embeddings, seen, goal, meta["seed"])
            exact[path["root_index"]] = (endpoint["progress"], values[endpoint["packed"]])
        if rank_stream is not None:
            candidates = legal_root_rows(board["moves"], exact, logits[i], features[i],
                                         include_unjudged=args.part != "train")
            group_id = f"{meta['panel']}:{meta['seed']}:{meta['seat']}:{meta['turn']}"
            rank_stream.write(json.dumps({"group_id": group_id, "seed": meta["seed"], "turn": meta["turn"],
                                          "seat": meta["seat"], "panel": PANELS[goal[0]],
                                          "candidates": candidates}, separators=(",", ":"), allow_nan=False) + "\n")
        corpus.counts["boards"] += 1
        corpus.counts[meta["panel"] + "_boards"] += 1


def collect_openings(args, model, request, corpus, rank_stream):
    boards = request("arena_begin", compact=False)
    goals = request("native_plan")
    searches = request("native_search")
    meta = [{**{key: row[key] for key in ("seed", "turn", "seat")}, "panel": "opening"} for row in boards]
    for start in range(0, len(boards), args.batch):
        end = min(start + args.batch, len(boards))
        sequences = [[] for _ in boards]
        sequences[start:end] = [[path["moves"] for path in group] for group in searches[start:end]]
        audits = request("audit_many", sequences=sequences, capture_prefixes=True)[start:end]
        append_batch(args, model, corpus, rank_stream, boards[start:end], meta[start:end],
                     goals[start:end], searches[start:end], audits)


def collect_archived(args, model, request, archive, corpus, rank_stream):
    sampled = choose_boards(archive, request("dense_roots"), args.per_map, random.Random(args.seed))
    for start in range(0, len(sampled), args.batch):
        positions = [{**row, "panel": "archived"} for row in sampled[start:start + args.batch]]
        boards = request("begin", roots=[row["id"] for row in positions])
        goals = request("native_plan")
        searches = request("native_search")
        paths = [[path["moves"] for path in candidates] for candidates in searches]
        audits = request("audit_many", sequences=paths, capture_prefixes=True)
        append_batch(args, model, corpus, rank_stream, boards, positions, goals, searches, audits)
        if (start // args.batch) % 8 == 0:
            print(f"{args.part} {start + len(positions)}/{len(sampled)} archived boards", flush=True)


@torch.inference_mode()
def run(args):
    require_device(args.device)
    torch.set_num_threads(4)
    split = read_json(args.split)
    all_seeds = [seed for part in ("train", "validation", "test") for seed in split[part]]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("the map split overlaps")
    seeds = split[args.part]
    path = args.seed_dir / f"{args.part}_seeds.json"
    if sorted(row["seed"] for row in read_json(path)["seeds"]) != sorted(seeds):
        raise ValueError("the seed manifest disagrees with the locked split")
    assets = {"backbone": identity(args.checkpoint), "engine": identity(args.engine),
              "metal_manifest": identity(args.metal_weights / "metal_manifest.json"),
              "seed_manifest": identity(path), "proposal": identity(Path(os.environ["POLYFISH_LATENT_PROPOSAL"]))}
    started = time.monotonic()
    model, _ = load(args.checkpoint, args.device)
    out = args.output / args.part
    out.mkdir(parents=True, exist_ok=True)
    command = [str(args.engine), "graph-actor-search-probe", "--games", str(len(seeds)),
               "--seed-file", str(path.resolve()), "--native-workers", "12", "--native-batch-size", str(args.batch),
               "--search-width", "12", "--search-depth", "5", "--model", str(args.checkpoint),
               "--native-model", str(args.metal_weights)]
    stage = out / "root_ranks.partial.gz"
    observation_stage = out / "observations.partial.gz"
    with ExitStack() as stack:
        stream = stack.enter_context(gzip.open(stage, "wt", compresslevel=1))
        observations = (stack.enter_context(gzip.open(observation_stage, "wt", compresslevel=1))
                        if args.save_observations else None)
        corpus = Corpus(observations)
        stream.write(json.dumps({"schema": "polyfish-root-distill-v1",
                                 "backbone_sha256": assets["backbone"]["sha256"],
                                 "split": "heldout" if args.part == "test" else args.part,
                                 "teacher": {"endpoint": "exact legal prefix before EndTurn",
                                             "ranking": "goal progress then frozen critic", **assets}}) + "\n")
        with engine_session(command) as (request, _):
            collect_openings(args, model, request, corpus, stream)
            print(f"{args.part} {corpus.counts['opening_boards']} opening boards collected", flush=True)
        with engine_session(command + ["--replay-input", str(args.replay_input)]) as (request, roots):
            collect_archived(args, model, request, roots, corpus, stream)
    if set(corpus.seed) != set(seeds):
        raise ValueError("prefix collection has missing or unassigned maps")
    corpus.save(out)
    stage.replace(out / "root_ranks.jsonl.gz")
    if args.save_observations:
        observation_stage.replace(out / "observations.jsonl.gz")
    report = {"schema": SCHEMA, "part": args.part, "backbone_sha256": assets["backbone"]["sha256"],
              "seeds": seeds, "artifacts": assets, "counts": {**corpus.counts, "states": len(corpus.boards)},
              "seconds": time.monotonic() - started}
    write_json(out / "metadata.json", report)
    print(json.dumps({"part": args.part, "seconds": report["seconds"], **report["counts"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--metal-weights", type=Path, default=BASELINE / "metal_base")
    parser.add_argument("--seed-dir", type=Path, default=SEED_DIR)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--replay-input", type=Path, default=PANEL)
    parser.add_argument("--output", type=Path, default=DIAG / "a1_legal_prefix")
    parser.add_argument("--part", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    parser.add_argument("--per-map", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=41901)
    parser.add_argument("--save-observations", action="store_true",
                        help="also save each exact packed observation and full legal list by state index")
    args = parser.parse_args()
    if min(args.per_map, args.batch) < 1:
        parser.error("sample sizes must be positive")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    run(args)


if __name__ == "__main__":
    main()
