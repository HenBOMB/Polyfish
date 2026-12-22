"""Draft continuations on training positions for exact Rust verification and repair."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file

from world_pilot_actor_search import END_TURN, require_device
from world_pilot_sequence_data import FEATURE_SCHEMA, sha256
from world_pilot_sequence_model import END, FOLLOWUPS, PAD, canonicalize, load_sequence_checkpoint

A1_TACTICAL_WIDTH = 7


def select_roots(tensors, rng, limit):
    choices = {}
    for i, (board, code) in enumerate(zip(tensors["decision"].tolist(), tensors["root"].tolist(), strict=True)):
        if code[0] != END_TURN:
            choices.setdefault(board, {}).setdefault(tuple(code), i)
    selected = []
    for options in choices.values():
        roots = list(options.values())
        order = torch.randperm(len(roots), generator=rng)[:limit]
        selected.extend(roots[i] for i in order)
    return torch.tensor(selected, dtype=torch.long)


def a1_rollout(backbone, proposal, h, z, goal, root):
    """Use the frozen actor to choose from A1 proposals on imagined states."""
    _, pre, _, reply, _ = backbone.slow(h, z, goal)
    target = pre if backbone.own_horizon else reply
    count = len(root)
    owners = torch.arange(count, device=root.device).repeat_interleave(A1_TACTICAL_WIDTH + 1)
    end = torch.full((count, 1), END, dtype=torch.long, device=root.device)
    move = root
    active = root[:, 0] != END_TURN
    tokens = []
    for _ in range(FOLLOWUPS):
        advanced_h, advanced_z = backbone.fast_state(h, z, move)
        h = torch.where(active[:, None, None, None], advanced_h, h)
        z = torch.where(active[:, None], advanced_z, z)
        availability, preference = proposal(h, z, goal)
        tactical = (availability[:, :END] + preference[:, :END]).topk(A1_TACTICAL_WIDTH, dim=1).indices
        shortlist = torch.cat((tactical, end), dim=1)
        moves = proposal.codes[shortlist.flatten()]
        scores = backbone.score_actors(h, z, goal, target, moves, owners).reshape_as(shortlist)
        finite = scores.isfinite()
        best = scores.masked_fill(~finite, -torch.inf).argmax(1, keepdim=True)
        chosen = torch.where(finite.any(1), shortlist.gather(1, best).squeeze(1), END)
        tokens.append(torch.where(active, chosen, PAD))
        active = active & (chosen != END)
        move = proposal.codes[torch.where(active, chosen, END)]
    return torch.stack(tokens, dim=1)


@torch.inference_mode()
def run(args):
    require_device(args.device)
    torch.set_num_threads(4)
    split = json.loads(args.split.read_text())
    all_seeds = [seed for part in ("train", "validation", "test") for seed in split[part]]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("sequence split leaks maps")
    seeds = split[args.part]
    features = args.features / args.part
    backbone_digest = None
    if args.a1_backbone:
        from world_pilot_graph_eval import load
        from world_pilot_sequence_ar_control import ARControl

        backbone_digest = sha256(args.a1_backbone)
        reference = json.loads((features / "manifest.json").read_text())
        if (reference["schema"] != FEATURE_SCHEMA or reference["backbone_sha256"] != backbone_digest
                or reference["seeds"] != seeds):
            raise ValueError("A1 reference features use a different backbone or split")
        backbone = load(args.a1_backbone, args.device)[0]
        model = ARControl(backbone, args.checkpoint, backbone_digest).proposal.to(args.device).eval()
    elif args.masked:
        from world_pilot_staged_sequence import MASK, load_staged
        model = load_staged(args.checkpoint, args.device)
    else:
        model = load_sequence_checkpoint(args.checkpoint, args.device)
    rng = torch.Generator().manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    catalog = model.codes.cpu().tolist()
    total = 0
    num_actions = 0
    lengths = Counter()
    end_turns = 0
    for seed in seeds:
        data = load_file(features / f"{seed}.safetensors")
        rows = select_roots(data, rng, args.roots_per_board)
        bounds = args.output / f"{seed}.jsonl"
        temp = bounds.with_suffix(".staging")
        with temp.open("w") as stream:
            for batch in rows.split(args.batch):
                if not len(batch):
                    continue
                boards = data["decision"][batch].long()
                roots = data["root"][batch].to(args.device, dtype=torch.long)
                h = data["h"][boards].to(args.device, dtype=torch.float32)
                z = data["z"][boards].to(args.device, dtype=torch.float32)
                goals = data["goal"][boards].to(args.device, dtype=torch.long)
                if args.a1_backbone:
                    ids = a1_rollout(backbone, model, h, z, goals, roots)
                else:
                    inputs = (h, z, goals, roots)
                    if args.masked:
                        masked = torch.full((len(batch), FOLLOWUPS), MASK, dtype=torch.long, device=args.device)
                        inputs += (masked,)
                    logits = model(*inputs)
                    if args.force_full:
                        logits = logits[..., :END]
                    ids = canonicalize(logits.argmax(-1), roots)
                for key, root, next_ids in zip(data["keys"][boards].tolist(), roots.tolist(), ids.tolist(),
                                               strict=True):
                    turn, seat, branch, ply = key
                    moves = [root, *(catalog[i] for i in next_ids if i != PAD)]
                    if len(moves) == 1:
                        continue
                    row = {"turn": turn, "seat": seat, "branch": branch, "ply": ply, "moves": moves}
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    total += 1
                    num_actions += len(moves)
                    lengths[len(moves)] += 1
                    end_turns += moves[-1][0] == END_TURN
        temp.replace(bounds)
    report = {"generator": sha256(args.checkpoint), f"{args.part}_seeds": seeds, "drafts": total,
              "forced_five": args.force_full,
              "moves": num_actions, "seconds": time.monotonic() - started}
    if args.a1_backbone:
        report.update({"mode": "a1_actor_rollout", "backbone_sha256": backbone_digest, "device": args.device,
                       "features_sha256": sha256(features / "manifest.json"), "tactical_shortlist": A1_TACTICAL_WIDTH,
                       "lengths": dict(sorted(lengths.items())), "end_turns": end_turns})
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "split", "features", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--roots-per-board", type=int, default=2)
    parser.add_argument("--seed", type=int, default=72485)
    parser.add_argument("--part", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--force-full", action="store_true", help="draft four tactical follow-ups irrespective of stop scores")
    generators = parser.add_mutually_exclusive_group()
    generators.add_argument("--masked", action="store_true", help="use a staged masked generator checkpoint")
    generators.add_argument("--a1-backbone", type=Path, help="draft with A1 and this frozen actor backbone")
    args = parser.parse_args()
    if min(args.batch, args.roots_per_board) < 1:
        parser.error("batch and roots-per-board must be positive")
    if args.a1_backbone and args.force_full:
        parser.error("A1 drafting preserves its natural EndTurn choices")
    run(args)


if __name__ == "__main__":
    main()
