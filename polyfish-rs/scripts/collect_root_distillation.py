"""Compare wider A1 root lists on archived boards by replaying them in Rust."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch

from prepare_action_dependency_corpus import BACKBONE, PANEL, SEED_DIR, SPLIT, TUNED
from run_action_sequence_experiment import DIAG, ENGINE_DIR, identity, launch_probe, read_json, write_json
from world_pilot_actor_search import END_TURN, UNPROFILED, goal_progress, require_device, select_goals
from world_pilot_graph_eval import load
from world_pilot_latent_arena import encode
from world_pilot_root_distill import load_distilled_actor
from world_pilot_sequence_ar_control import ARControl
from world_pilot_sequence_drafts import a1_rollout
from world_pilot_sequence_model import PAD


def ranked_roots(moves, logits):
    unique = {}
    for i in sorted(range(len(moves)), key=lambda index: -logits[index]):
        unique.setdefault(tuple(moves[i]), i)
    return list(unique.values())


def pick_candidates(moves, logits, rng, width):
    ranked = ranked_roots(moves, logits)
    head = ranked[: min(width, 9)]
    if len(head) < width:
        rest = ranked[len(head):]
        rng.shuffle(rest)
        represented = {moves[i][0] for i in head}
        for i in rest:
            action = moves[i][0]
            if action not in represented:
                head.append(i)
                represented.add(action)
                if len(head) == width:
                    return head
        head.extend(i for i in rest if i not in head)
    return head[:width]


def choose_boards(archived, dense, per_map, rng):
    maps = defaultdict(list)
    for row in [*archived, *dense]:
        if row["turn"] <= 26:
            maps[row["seed"]].append(row)
    selected = []
    for seed, rows in sorted(maps.items()):
        by_stage = defaultdict(list)
        for row in rows:
            by_stage[min(row["turn"] // 7, 3)].append(row)
        for group in by_stage.values():
            rng.shuffle(group)
        sampled = []
        while by_stage and len(sampled) < per_map:
            for stage in sorted(by_stage):
                group = by_stage[stage]
                sampled.append(group.pop())
                if not group:
                    del by_stage[stage]
                if len(sampled) == per_map:
                    break
        selected.extend(sampled)
    return selected


def drafts(model, proposal, h, z, goals, root):
    tokens = a1_rollout(model, proposal, h, z, goals, root)
    table = proposal.codes.cpu().tolist()
    paths = [[move, *[table[token] for token in tail if token != PAD]]
             for move, tail in zip(root.cpu().tolist(), tokens.cpu().tolist(), strict=True)]
    active = torch.ones(len(root), dtype=torch.bool, device=z.device)
    for action in (root, *proposal.codes[tokens.clamp_max(PAD - 1)].unbind(1)):
        active = active & (action[:, 0] != END_TURN)
        new_h, new_z = model.fast_state(h, z, action)
        h = torch.where(active[:, None, None, None], new_h, h)
        z = torch.where(active[:, None], new_z, z)
    raw, economy, _ = model.decode(h, z)
    progress = goal_progress(raw, economy, goals).cpu().tolist()
    values = model.value(z).flatten().tanh().cpu().tolist()
    return paths, list(zip(progress, values, strict=True))


def add_labels(model, rows, audit, device, counts):
    replies = [entry for group in audit for entry in group if "packed" in entry]
    reply_values = []
    for start in range(0, len(replies), 128):
        _, z = encode(model, replies[start:start + 128], device)
        reply_values.extend(model.value(z).flatten().tanh().cpu().tolist())
    scores = iter(reply_values)
    for row, paths in zip(rows, audit, strict=True):
        evaluated = [c for c in row["candidates"] if "predicted_score" in c]
        for c, exact in zip(evaluated, paths, strict=True):
            outcome = exact.get("reply_outcome")
            value = next(scores) if "packed" in exact else outcome
            counts["attempts"] += 1
            counts["legal_prefix_actions"] += exact["legal_prefix"]
            counts["fully_legal_paths"] += int(exact["legal_prefix"] == exact["length"])
            if exact["legal_prefix"] == 0:
                counts["unreplayable_roots"] += 1
                continue
            c.update(teacher_progress=(
                exact["reply_progress"] if outcome is None else int(outcome) * 100
            ), teacher_score=value, legal_prefix=exact["legal_prefix"], reply_outcome=outcome)
        tested = [c for c in evaluated if c["teacher_score"] is not None]
        if len(tested) < 2:
            continue
        quality = lambda c: (c["teacher_progress"], c["teacher_score"])
        key = lambda c: (c["predicted_progress"], c["predicted_score"])
        best = max(map(quality, tested))
        chosen = max(tested, key=key)
        counts["groups"] += 1
        counts["progress_distinct_groups"] += int(len({c["teacher_progress"] for c in tested}) > 1)
        counts["terminal_branches"] += sum(c["reply_outcome"] is not None for c in tested)
        counts["latent_top_had_best_exact_progress"] += int(chosen["teacher_progress"] == best[0])
        counts["latent_top_had_near_best_exact_rank"] += int(
            chosen["teacher_progress"] == best[0] and chosen["teacher_score"] >= best[1] - .02
        )


def sample_batch(model, proposal, ranker, request, meta, args, rng, counts):
    boards = request("begin", roots=[row["id"] for row in meta])
    h, z = encode(model, boards, args.device)
    choice, goals, targets = select_goals(model, h, z, [row["goals"] for row in boards], UNPROFILED)
    request("goals", choices=choice)
    sizes = [len(row["moves"]) for row in boards]
    codes = torch.tensor([move for row in boards for move in row["moves"]], device=z.device)
    owners = torch.tensor([i for i, size in enumerate(sizes) for _ in range(size)], device=z.device)
    features = model.actor_inputs(h, z, goals, targets, codes, owners)
    logits = model.actor(features).flatten().cpu().split(sizes)
    selected = [pick_candidates(row["moves"], score.tolist(), rng, args.roots)
                for row, score in zip(boards, logits, strict=True)]
    if ranker is not None:
        scores = ranker(features).flatten().cpu().split(sizes)
        for board, score, roots in zip(boards, scores, selected, strict=True):
            extra = ranked_roots(board["moves"], score.tolist())[:5]
            counts["extra_distilled_roots"] += sum(root not in roots for root in extra)
            roots.extend(root for root in extra if root not in roots)
    indices = sorted((i, j) for i, moves in enumerate(selected) for j in moves)
    batch_owners = torch.tensor([i for i, _ in indices], device=z.device)
    root = torch.tensor([boards[i]["moves"][j] for i, j in indices], device=z.device)
    paths, predictions = drafts(model, proposal, h[batch_owners], z[batch_owners],
                                goals[batch_owners], root)
    legal_paths = [[] for _ in boards]
    per_board = [dict() for _ in boards]
    for (i, j), path, prediction in zip(indices, paths, predictions, strict=True):
        legal_paths[i].append(path)
        per_board[i][j] = prediction
    audits = request("audit_many", sequences=legal_paths, reply=True, complete_turn=True)
    rows = []
    for i, (origin, board, feature, score, predicted) in enumerate(
        zip(meta, boards, features.cpu().split(sizes), logits, per_board, strict=True)
    ):
        unique = set()
        candidates = []
        for j, (move, inputs, logit) in enumerate(zip(board["moves"], feature, score.tolist(), strict=True)):
            # Keep the canonical representative selected by stable native score order.
            if tuple(move) in unique:
                continue
            unique.add(tuple(move))
            c = {"legality_index": len(candidates), "native_index": j, "actor_logit": logit,
                 "move": move, "teacher_score": None}
            if args.part != "train" or j in predicted:
                c["actor_input"] = inputs.tolist()
            if j in predicted:
                c["predicted_progress"], c["predicted_score"] = predicted[j]
            candidates.append(c)
        goal = board["goals"][choice[i]]
        rows.append({"group_id": f"{origin['seed']}:{origin['seat']}:{origin['turn']}",
                     "seed": origin["seed"], "seat": origin["seat"], "turn": origin["turn"],
                     "goal": goal, "panel": ("reach", "defend", "reserve")[goal["kind"]],
                     "candidates": candidates})
    add_labels(model, rows, audits, z.device, counts)
    return rows


@torch.inference_mode()
def collect(args):
    require_device(args.device)
    torch.set_num_threads(4)
    seeds = read_json(args.split)
    names = ("train", "validation", "test")
    all_seeds = [seed for part in names for seed in seeds[part]]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("the map split overlaps")
    checkpoint = identity(args.checkpoint)
    proposal_id = identity(args.proposal)
    model = load(args.checkpoint, args.device)[0]
    proposal = ARControl(model, args.proposal, checkpoint["sha256"]).proposal.to(args.device).eval()
    ranker = None
    if args.include_ranker:
        ranker, _ = load_distilled_actor(model.actor, args.include_ranker, checkpoint["sha256"], args.device)
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.seed_dir / f"{args.part}_seeds.json"
    entries = read_json(manifest)["seeds"]
    if sorted(entry["seed"] for entry in entries) != sorted(seeds[args.part]):
        raise ValueError("seed manifest does not describe the locked split")
    if args.limit_maps:
        entries = entries[:args.limit_maps]
        manifest = args.output / f"{args.part}_smoke_seeds.json"
        write_json(manifest, {"seeds": entries})
    probe = SimpleNamespace(engine=args.engine, test_maps=len(entries), seed_file=manifest,
                            replay_input=args.panel)
    outcome = args.output / f"{args.part}.jsonl.gz"
    temp = outcome.with_suffix(".partial.gz")
    counts = Counter()
    started = time.monotonic()
    with launch_probe(probe) as (request, archived), gzip.open(temp, "wt", compresslevel=1) as stream:
        selected = choose_boards(archived, request("dense_roots"), args.per_map, rng)
        if {row["seed"] for row in selected} != {entry["seed"] for entry in entries}:
            raise ValueError("missing archived starts for some maps")
        header = {"schema": "polyfish-root-distill-v1", "backbone_sha256": checkpoint["sha256"],
                  "split": "heldout" if args.part == "test" else args.part,
                  "teacher": {"proposal": proposal_id, "engine": identity(args.engine),
                              "seed_manifest": identity(manifest), "sampling_seed": args.seed,
                              "width": args.roots, "roots_per_map": args.per_map,
                              "completion": "A1 legal prefix, Strategist own finish and reply",
                              "targets": "exact reply goal progress then frozen critic, terminal outcome if ended"}}
        if args.include_ranker:
            header["teacher"]["include_top_five_of"] = identity(args.include_ranker)
        stream.write(json.dumps(header, separators=(",", ":")) + "\n")
        for start in range(0, len(selected), args.batch):
            rows = sample_batch(model, proposal, ranker, request, selected[start:start + args.batch], args, rng, counts)
            for row in rows:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            if start % (args.batch * 10) == 0:
                print(f"{args.part}: {start + len(rows)}/{len(selected)} boards", flush=True)
    temp.replace(outcome)
    report = {"maps": len(entries), "boards": len(selected), "seconds": time.monotonic() - started,
              "counts": counts, "file": identity(outcome), "teacher": header["teacher"]}
    write_json(args.output / f"{args.part}_collect.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--proposal", type=Path, default=TUNED)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--seed-dir", type=Path, default=SEED_DIR)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=DIAG / "root_distillation")
    parser.add_argument("--part", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--per-map", type=int, default=6)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--roots", type=int, default=12)
    parser.add_argument("--seed", type=int, default=41901)
    parser.add_argument("--limit-maps", type=int)
    parser.add_argument("--include-ranker", type=Path,
                        help="also adjudicate every root picked by this locked ranker on the held-out split")
    args = parser.parse_args()
    if min(args.per_map, args.batch, args.roots) < 1 or args.limit_maps is not None and args.limit_maps < 1:
        parser.error("sample counts must be positive")
    if args.include_ranker is not None and (args.part != "test" or args.roots < 5):
        parser.error("including a locked ranker requires the held-out split and at least five roots")
    collect(args)


if __name__ == "__main__":
    main()
