"""Fit tactical action proposals from recorded legal lists and frozen rollout latents."""

import argparse
import copy
import gzip
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from world_pilot_common import parse_json
from world_pilot_graph import BOARD, SCHEMA, goal_codes, pack
from world_pilot_graph_eval import load


ATTACK, STEP, CAPTURE, END_TURN = 1, 2, 3, 10
NO_OPTION = 192
SIDE = 11
DEPTH = 5
PROPOSAL_SCHEMA = "polyfish-latent-tactical-proposals-v1"
PARTS = ("train", "validation", "test")


def candidate_table():
    routes = [(family, dy, dx) for family, radius in ((ATTACK, 3), (STEP, 2))
              for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
              if dx or dy]
    stride = len(routes) + 3
    codes, source_indices, destination_indices, destination_mask = [], [], [], []
    for source in range(BOARD):
        sy, sx = divmod(source, SIDE)
        for slot, (family, dy, dx) in enumerate(routes):
            ty, tx = sy + dy, sx + dx
            if 0 <= ty < SIDE and 0 <= tx < SIDE:
                dest = ty * SIDE + tx
                codes.append((family, source, dest, NO_OPTION))
                source_indices.append(source * stride + slot)
                dest_slot = len(routes) + (1 if family == ATTACK else 2)
                destination_indices.append(dest * stride + dest_slot)
                destination_mask.append(1.)
        codes.append((CAPTURE, source, BOARD, NO_OPTION))
        source_indices.append(source * stride + len(routes))
        destination_indices.append(0)
        destination_mask.append(0.)
    codes.append((END_TURN, BOARD, BOARD, NO_OPTION))
    return stride, codes, source_indices, destination_indices, destination_mask


class LatentProposalHead(nn.Module):
    """Score a fixed table of tactical move codes without an engine call."""

    def __init__(self, latent=256, hidden=48):
        super().__init__()
        self.latent = latent
        self.hidden = hidden
        stride, codes, source, destination, mask = candidate_table()
        self.tile = nn.Linear(35, hidden)
        self.context = nn.Linear(latent + 4, hidden)
        self.local = nn.Linear(hidden, 2 * stride)
        self.end = nn.Linear(latent + 4, 2)
        self.register_buffer("codes", torch.tensor(codes), persistent=False)
        self.register_buffer("source_indices", torch.tensor(source), persistent=False)
        self.register_buffer("destination_indices", torch.tensor(destination), persistent=False)
        self.register_buffer("destination_mask", torch.tensor(mask), persistent=False)
        pos = torch.arange(BOARD)
        x, y = pos % SIDE, pos // SIDE
        dx, dy = x[None, :] - x[:, None], y[None, :] - y[:, None]
        offsets = torch.stack((dx, dy, torch.maximum(dx.abs(), dy.abs())), dim=2)
        offsets = F.pad(offsets.float() / (SIDE - 1), (0, 0, 0, 0, 0, 1))
        self.register_buffer("goal_offsets", offsets, persistent=False)
        self.register_buffer("goal_kinds", torch.eye(3), persistent=False)

    def forward(self, h, z, goal):
        context = torch.cat((z, self.goal_kinds[goal[:, 0]], goal[:, 2:3] / 30), dim=1)
        features = torch.cat((h.flatten(2).transpose(1, 2), self.goal_offsets[goal[:, 1]]), dim=2)
        hidden = F.relu(self.tile(features) + self.context(context)[:, None, :])
        local = self.local(hidden).unflatten(2, (2, -1)).transpose(1, 2).flatten(2)
        candidates = local.index_select(2, self.source_indices)
        candidates = candidates + (
            local.index_select(2, self.destination_indices) * self.destination_mask
        )
        return torch.cat((candidates, self.end(context).unsqueeze(2)), dim=2).unbind(1)

    def propose(self, h, z, goal, k=5):
        """Return [batch, k, 4] codes and [batch, k] scores in descending order."""
        availability, preference = self(h, z, goal)
        values, indices = (availability + preference).topk(k, dim=1)
        return self.codes[indices], values


def load_proposal_checkpoint(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != PROPOSAL_SCHEMA:
        raise ValueError("incompatible latent proposal checkpoint")
    head = LatentProposalHead(saved["latent"], saved["hidden"])
    head.load_state_dict(saved["state"])
    return head.to(device).eval()


def save_proposal_checkpoint(head, output, backbone_digest):
    state = {name: value.detach().cpu() for name, value in head.state_dict().items()}
    torch.save({"schema": PROPOSAL_SCHEMA, "latent": head.latent, "hidden": head.hidden,
                "backbone_sha256": backbone_digest, "state": state}, output / "proposals.pt.tmp")
    buffers = {name: getattr(head, name).detach().cpu().contiguous() for name in
               ("codes", "source_indices", "destination_indices", "destination_mask",
                "goal_offsets")}
    for name in ("codes", "source_indices", "destination_indices"):
        buffers[name] = buffers[name].int()
    save_file({f"proposal.{name}": tensor for name, tensor in {**state, **buffers}.items()},
              output / "proposals.safetensors.tmp",
              metadata={"schema": PROPOSAL_SCHEMA, "backbone_sha256": backbone_digest})
    for name in ("proposals.pt", "proposals.safetensors"):
        (output / f"{name}.tmp").replace(output / name)


@dataclass
class Examples:
    spatial: torch.Tensor
    global_state: torch.Tensor
    rollout_spatial: torch.Tensor
    rollout_global: torch.Tensor
    goals: torch.Tensor
    legal_ids: torch.Tensor
    teacher_ids: torch.Tensor
    rollout_depth: torch.Tensor

    def __len__(self):
        return len(self.goals)

    def batch(self, indices, imagined, device):
        spatial = self.rollout_spatial if imagined else self.spatial
        global_state = self.rollout_global if imagined else self.global_state
        return (spatial[indices].to(device, dtype=torch.float32),
                global_state[indices].to(device, dtype=torch.float32),
                self.goals[indices].to(device), self.legal_ids[indices].to(device),
                self.teacher_ids[indices].to(device))


def collect_examples(path, lookup, counts, expected_seed):
    frames, goals, actions, legal_ids, teacher_ids, rollout_depth = [], [], [], [], [], []
    with gzip.open(path, "rb") as stream:
        for raw in stream:
            row = parse_json(raw)
            if row["schema"] != SCHEMA:
                raise ValueError(f"incompatible record in {path}")
            if row["type"] != "turn":
                continue
            if row["seed"] != expected_seed:
                raise ValueError(f"unexpected map seed in {path}")
            turn = row["turn"]
            frames_before = turn["states"][:-1]
            goal = goal_codes([row["catalog"][row["chosen"]]])[0]
            for i, (frame, ply) in enumerate(zip(frames_before, turn["plies"], strict=True)):
                legal = ply["legal"]
                chosen = tuple(legal[ply["chosen"]])
                teacher = ply.get("completion_starts") or [ply["chosen"]]
                if ply["chosen"] not in teacher:
                    raise ValueError(f"recorded teacher omits chosen action in {path}")
                distinct = {tuple(code) for code in legal}
                feasible = sorted(lookup[code] for code in distinct if code in lookup)
                supported = {lookup[tuple(legal[j])] for j in teacher if tuple(legal[j]) in lookup}
                if not feasible:
                    counts["no_supported_action"].update([chosen[0]])
                counts["actions"].update(code[0] for code in distinct)
                counts["unrepresented"].update(code[0] for code in distinct if code not in lookup)
                counts["chosen"].update([chosen[0]])
                if chosen not in lookup:
                    counts["chosen_unrepresented"].update([chosen[0]])
                frames.append(pack(frame))
                goals.append(goal)
                actions.append(chosen)
                legal_ids.append(feasible)
                teacher_ids.append(sorted(supported))
                rollout_depth.append(i % DEPTH)
    return frames, goals, actions, legal_ids, teacher_ids, rollout_depth


@torch.no_grad()
def encode_trajectory(model, frames, actions, depths, device):
    spatial, global_state = [], []
    for start in range(0, len(frames), 128):
        packed = torch.from_numpy(np.stack(frames[start:start + 128])).to(device)
        h, z, _ = model.encode_packed(packed)
        spatial.append(h)
        global_state.append(z)
    spatial = torch.cat(spatial)
    global_state = torch.cat(global_state)
    rollout_spatial = spatial.clone()
    rollout_global = global_state.clone()
    depths = torch.tensor(depths, device=device)
    actions = torch.tensor(actions, device=device)
    for depth in range(1, DEPTH):
        rows = torch.where(depths == depth)[0]
        if len(rows):
            previous = rows - 1
            rolled_h, rolled_z = model.fast_state(
                rollout_spatial[previous], rollout_global[previous], actions[previous]
            )
            rollout_spatial[rows] = rolled_h
            rollout_global[rows] = rolled_z
    return [value.to("cpu", dtype=torch.float16) for value in
            (spatial, global_state, rollout_spatial, rollout_global)]


def padded(rows, value):
    width = max(1, max(map(len, rows)))
    result = np.full((len(rows), width), value, dtype=np.int64)
    for i, row in enumerate(rows):
        result[i, :len(row)] = row
    return torch.from_numpy(result)


def encode_part(model, paths, lookup, device):
    counts = {key: Counter() for key in
              ("actions", "unrepresented", "chosen", "chosen_unrepresented", "no_supported_action")}
    features = []
    goals, legal_ids, teacher_ids, depths = [], [], [], []
    for seed, path in paths:
        frames, targets, actions, legal, teacher, depth = collect_examples(path, lookup, counts, seed)
        if frames:
            features.append(encode_trajectory(model, frames, actions, depth, device))
            goals.extend(targets)
            legal_ids.extend(legal)
            teacher_ids.extend(teacher)
            depths.extend(depth)
    if not goals:
        raise ValueError("split contains no recorded plies")
    data = Examples(*(torch.cat(values) for values in zip(*features, strict=True)), torch.tensor(goals),
                    padded(legal_ids, len(lookup)), padded(teacher_ids, len(lookup)), torch.tensor(depths))
    return data, {"maps": len(paths), "plies": len(data),
                  "rollout_depth": dict(Counter(depths)), **counts}


def split_paths(panel, split, cap):
    seeds = json.loads(split.read_text())
    fixed_path = Path(__file__).parent / "tests" / "fixtures" / "eval_seeds.json"
    fixed = {row["seed"] if isinstance(row, dict) else row
             for row in json.loads(fixed_path.read_text())["seeds"]}
    all_seeds = [seed for name in PARTS for seed in seeds[name]]
    archive = {int(path.name.split(".", 1)[0]): path for path in panel.glob("*.jsonl.gz")}
    if len(set(all_seeds)) != len(all_seeds) or set(all_seeds) != set(archive) or fixed & set(all_seeds):
        raise ValueError("split must partition archive maps, excluding fixed arena seeds")
    if any(not seeds[name] for name in PARTS):
        raise ValueError("all three map splits need at least one map")
    return {name: [(seed, archive[seed]) for seed in sorted(seeds[name])[:cap]] for name in PARTS}


def label_mask(indices, size):
    empty = torch.zeros((len(indices), size + 1), dtype=torch.bool, device=indices.device)
    return empty.scatter_(1, indices, True)[:, :size]


def proposal_loss(head, h, z, goal, legal_ids, teacher_ids):
    availability, preference = head(h, z, goal)
    legal = label_mask(legal_ids, len(head.codes))
    positives = (F.softplus(-availability) * legal).sum(1) / legal.sum(1).clamp_min(1)
    negatives = F.softplus(availability).masked_fill(legal, 0).topk(64, dim=1).values.mean(1)
    joint = F.pad(availability + preference, (0, 1), value=-1e4)
    teacher_scores = joint.gather(1, teacher_ids)
    teacher_exists = teacher_ids[:, 0] < len(head.codes)
    policy = joint.logsumexp(1) - teacher_scores.logsumexp(1)
    return (positives + negatives).mean() + (
        (policy * teacher_exists).sum() / teacher_exists.sum().clamp_min(1)
    )


@torch.no_grad()
def evaluate(head, data, imagined, device, batch_size):
    chosen = torch.arange(len(data))
    if imagined:
        chosen = chosen[data.rollout_depth > 0]
    top_sizes = (1, 5, 8, 32)
    totals = torch.zeros((len(top_sizes), 4), dtype=torch.float32, device=device)
    legal_total, teacher_total = 0, 0
    for indices in chosen.split(batch_size):
        h, z, goal, legal_ids, teacher_ids = data.batch(indices, imagined, device)
        avail, pref = head(h, z, goal)
        legal = label_mask(legal_ids, len(head.codes))
        teacher = label_mask(teacher_ids, len(head.codes))
        options = (avail + pref).topk(max(top_sizes), dim=1).indices
        picked_legal = legal.gather(1, options)
        picked_teacher = teacher.gather(1, options)
        availability_only = legal.gather(1, avail.topk(max(top_sizes), dim=1).indices)
        teacher_total += int((data.teacher_ids[indices, 0] < len(head.codes)).sum())
        legal_total += int((data.legal_ids[indices] < len(head.codes)).sum())
        for row, k in enumerate(top_sizes):
            totals[row] += torch.stack((picked_legal[:, :k].sum(),
                                        picked_teacher[:, :k].any(1).sum(),
                                        availability_only[:, :k].sum(),
                                        picked_legal[:, :k].any(1).sum()))
    results = {}
    for k, (valid, teacher_matches, availability_valid, any_legal) in zip(
            top_sizes, totals.cpu().tolist(), strict=True):
        results[str(k)] = {
            "legal_precision": valid / max(1, k * len(chosen)),
            "legal_recall": valid / max(1, legal_total),
            "has_legal": any_legal / max(1, len(chosen)),
            "teacher_hit": teacher_matches / max(1, teacher_total),
            "availability_precision": availability_valid / max(1, k * len(chosen)),
        }
    return {"plies": len(chosen), "teacher_supported": teacher_total, "top_k": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "split", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--updates", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--check-every", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-maps-per-split", type=int)
    parser.add_argument("--seed", type=int, default=74863)
    args = parser.parse_args()
    if (min(args.updates, args.batch, args.check_every, args.threads) < 1
            or args.max_maps_per_split is not None and args.max_maps_per_split < 1):
        parser.error("updates, batch, check interval, threads, and map cap must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    model, _ = load(args.checkpoint, args.device)
    backbone_digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    head = LatentProposalHead(model.latent).to(args.device)
    lookup = {tuple(code): i for i, code in enumerate(head.codes.cpu().tolist())}
    paths = split_paths(args.panel, args.split, args.max_maps_per_split)
    data, summaries = {}, {}
    for name in PARTS:
        start = time.monotonic()
        data[name], summaries[name] = encode_part(model, paths[name], lookup, args.device)
        print(json.dumps({"encoded": name, "seconds": time.monotonic() - start,
                          **summaries[name]}), flush=True)
    del model
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    train = data["train"]
    generator = torch.Generator().manual_seed(args.seed)
    history, best_weights, best_score = [], None, -1
    for step in range(1, args.updates + 1):
        indices = torch.randint(len(train), (args.batch,), generator=generator)
        loss = proposal_loss(head, *train.batch(indices, step % 2 == 0, args.device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % args.check_every == 0 or step == args.updates:
            validation = {name: evaluate(head, data["validation"], imagined, args.device, args.batch)
                          for name, imagined in (("exact", False), ("rollout", True))}
            quality = validation["rollout"]["top_k"]["5"]
            score = (quality["legal_precision"] + quality["teacher_hit"]) / 2
            entry = {"step": step, "loss": float(loss.detach().cpu()), "score": score,
                     "validation": validation}
            history.append(entry)
            print(json.dumps(entry), flush=True)
            if score > best_score:
                best_weights, best_score = copy.deepcopy(head.state_dict()), score
                selected = step
                save_proposal_checkpoint(head, args.output, backbone_digest)
    head.load_state_dict(best_weights)
    test = {name: evaluate(head, data["test"], imagined, args.device, args.batch)
            for name, imagined in (("exact", False), ("rollout", True))}
    report = {"schema": PROPOSAL_SCHEMA, "candidate_count": len(lookup),
              "backbone_sha256": backbone_digest, "maximum_rollin_depth": DEPTH - 1,
              "configuration": vars(args), "dataset": summaries, "selected_step": selected,
              "training": history, "test": test}
    (args.output / "training.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({"selected_step": selected, "test": test}), flush=True)


if __name__ == "__main__":
    main()
