"""Frame codec, graph batches and policy losses."""

import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from . import SUITE
from .graph import (
    BOARD,
    MAP,
    NODES,
    OBS,
    SCHEMA,
    TECH_BEGIN,
    VISIBILITY,
    goal_codes,
    pack,
    parse_json,
)


def compact(frame):
    enemy = np.zeros(BOARD, dtype=np.bool_)
    enemy[frame["enemy"]] = True
    return pack(frame).astype(np.float16), np.asarray(frame["strategic"], dtype=np.float32), enemy


class Corpus:
    def __init__(self, paths, split_path=None, *, train_only=False, compact_graph=False):
        self.turns = []
        self.moves = []
        self.groups = defaultdict(list)
        self.graph_extent = (2, 1) if compact_graph else None
        results = {}
        for path in paths:
            with gzip.open(path, "rb") as stream:
                for raw in stream:
                    record = parse_json(raw)
                    if record["schema"] != SCHEMA:
                        raise ValueError(f"unsupported corpus schema in {path}")
                    if record["type"] == "result":
                        if record["id"] in results:
                            raise ValueError(f"repeated game {record['id']}")
                        results[record["id"]] = record["result"]
                        continue
                    self.add(record)
        seeds = {row["seed"] for row in self.turns}
        fixed = json.loads(SUITE.read_text())["seeds"]
        fixed = {row["seed"] if isinstance(row, dict) else row for row in fixed}
        if seeds & fixed:
            raise ValueError("corpus overlaps the fixed arena seeds")
        if train_only:
            if split_path or not seeds:
                raise ValueError("online shards need training seeds and no split file")
            self.split = {"train": sorted(seeds), "validation": [], "test": []}
        elif split_path:
            self.split = json.loads(Path(split_path).read_text())
        else:
            maps = sorted(seeds)
            random.Random(64521).shuffle(maps)
            n = max(1, len(maps) // 5)
            self.split = {"train": maps[: -2 * n], "validation": maps[-2 * n : -n], "test": maps[-n:]}
        assigned = [set(self.split[key]) for key in ("train", "validation", "test")]
        if (
            (not train_only and any(not group for group in assigned))
            or len(set.union(*assigned)) != sum(map(len, assigned))
            or set.union(*assigned) != seeds
        ):
            raise ValueError("corpus split must partition all map seeds into three nonempty groups")
        for row in self.turns:
            if row["id"] not in results:
                raise ValueError(f"incomplete game {row['id']}")
            if row["factual"]:
                row["result"] = results[row["id"]]
        self.turns.sort(key=lambda row: (row["seed"], row["seat"], row["root"], row["chosen"]))
        self.moves = [(row, i) for row in self.turns for i in range(len(row["plies"]))]
        for key, group in self.groups.items():
            first = group[0]
            if sum(row["factual"] for row in group) != 1 or len({row["chosen"] for row in group}) != len(
                group
            ):
                raise ValueError(f"duplicate or missing intervention at {key}")
            if any(
                row["catalog"] != first["catalog"]
                or not np.array_equal(row["states"][0][0], first["states"][0][0])
                for row in group
            ):
                raise ValueError(f"fork starts from a different observation at {key}")
            policies = ("root_policy", "goal_executor", "continuation_policy")
            if any(row.get(field) != first.get(field) for row in group for field in policies):
                raise ValueError(f"fork mixes execution policies at {key}")

    def compact_frame(self, frame):
        packed = compact(frame)
        if self.graph_extent is not None:
            nodes, units = self.graph_extent
            # Every active unit row has a nonzero owner in the packed board.
            units = max(units, int(np.count_nonzero(packed[0][25 * BOARD : 26 * BOARD])))
            self.graph_extent = (max(nodes, len(frame["nodes"])), units)
        return packed

    def add(self, record):
        turn = record.pop("turn")
        states = [self.compact_frame(frame) for frame in turn["states"]]
        plies = turn["plies"]
        if len(states) != len(plies) + 1 or not 0 <= turn["pre_end"] < len(states):
            raise ValueError("invalid turn boundaries")
        actions = {
            a["ply"]: (a["action"], self.compact_frame(a["successor"])) for a in record.pop("actions", [])
        }
        catalog = goal_codes(record["catalog"])
        row = {
            **record,
            "states": states,
            "reply": self.compact_frame(turn["reply"]),
            "catalog": catalog,
            "goal": catalog[record["chosen"]],
            "pre": states[turn["pre_end"]],
            "outcomes": turn["outcomes"],
            "mobility": turn["mobility"],
            "plies": plies,
            "actions": actions,
        }
        self.turns.append(row)
        self.groups[(row["seed"], row["seat"], row["root"])].append(row)

    def parts(self, part):
        seeds = set(self.split[part])
        turns = [row for row in self.turns if row["seed"] in seeds]
        moves = [pair for pair in self.moves if pair[0]["seed"] in seeds]
        groups = [
            self.groups[key] for key in sorted(self.groups) if key[0] in seeds and len(self.groups[key]) > 1
        ]
        return turns, moves, groups

    def graph_limits(self):
        if self.graph_extent is None:
            return NODES, BOARD
        nodes, units = self.graph_extent
        return min(NODES, (nodes + 15) // 16 * 16), min(BOARD, (units + 7) // 8 * 8)


def stack(frames, dev):
    obs, eco, enemy = zip(*frames)
    return (
        torch.from_numpy(np.stack(obs).astype(np.float32)).to(dev),
        torch.from_numpy(np.stack(eco)).to(dev),
        torch.from_numpy(np.stack(enemy)).to(dev),
    )


def turn_batch(turns, dev):
    return (
        stack([t["states"][0] for t in turns], dev),
        stack([t["pre"] for t in turns], dev),
        stack([t["reply"] for t in turns], dev),
        torch.tensor([t["goal"] for t in turns], device=dev),
        torch.tensor([t["result"] for t in turns], dtype=torch.float32, device=dev),
        torch.tensor([t["outcomes"] for t in turns], dtype=torch.float32, device=dev),
    )


class CompactMovePolicy(NamedTuple):
    actual: torch.Tensor
    codes: torch.Tensor
    owners: torch.Tensor
    slots: torch.Tensor
    valid: torch.Tensor
    targets: torch.Tensor


def move_batch(moves, dev, *, completion_targets=False, compact_policy=False, policy_alignment=0):
    width = max(len(row["plies"][i]["legal"]) for row, i in moves)
    if compact_policy and policy_alignment:
        width = (width + 31) // 32 * 32
    count = len(moves)
    codes = np.zeros((count, width, 4), dtype=np.int64)
    mask = np.zeros((count, width), dtype=np.bool_)
    labels = []
    targets = np.zeros_like(mask) if completion_targets or compact_policy else None
    for j, (row, i) in enumerate(moves):
        ply = row["plies"][i]
        length = len(ply["legal"])
        codes[j, :length] = ply["legal"]
        mask[j, :length] = True
        labels.append(ply["chosen"])
        if targets is not None:
            starts = ply.get("completion_starts") or [ply["chosen"]]
            if ply["chosen"] not in starts or any(not 0 <= index < length for index in starts):
                raise ValueError("invalid action-sequence teacher indices")
            targets[j, :length] = (
                (codes[j, :length, None] == codes[j, starts][None, :]).all(axis=-1).any(axis=-1)
            )
    states = stack([r["states"][i] for r, i in moves], dev)
    after = stack([r["states"][i + 1] for r, i in moves], dev)
    roots = stack([r["states"][0] for r, _ in moves], dev)[0]
    goals = torch.tensor([r["goal"] for r, _ in moves], device=dev)
    if compact_policy:
        owners, columns = mask.nonzero()
        legal_codes = codes[owners, columns]
        slots = owners * width + columns
        if policy_alignment:
            padding = -len(owners) % policy_alignment
            legal_codes = np.pad(legal_codes, ((0, padding), (0, 0)))
            owners = np.pad(owners, (0, padding))
            slots = np.concatenate((slots, count * width + np.arange(padding, dtype=slots.dtype)))
        policy = CompactMovePolicy(
            *(
                torch.from_numpy(array).to(dev)
                for array in (codes[np.arange(count), labels], legal_codes, owners, slots, mask, targets)
            )
        )
        return states, after, roots, goals, policy
    batch = (
        states,
        after,
        roots,
        goals,
        torch.from_numpy(codes).to(dev),
        torch.from_numpy(mask).to(dev),
        torch.tensor(labels, device=dev),
    )
    return batch if targets is None else (*batch, torch.from_numpy(targets).to(dev))


BINARY_FIELDS = (
    *range(12),
    14,
    *range(16, 25),
    28,
    29,
    30,
    34,
    35,
    36,
    38,
    39,
    43,
    44,
    45,
    47,
    48,
    49,
    50,
    51,
    53,
    55,
    56,
    *range(58, 70),
)
NEGATIVE_LOSS_TOLERANCE = 1e-6


def grouped_nll(logits, eligible, selected):
    logp = F.log_softmax(logits.masked_fill(~eligible, -torch.inf), dim=-1)
    nll = -logp.masked_fill(~(eligible & selected), -torch.inf).logsumexp(-1)
    # Surface invalid rows through the pre-update guard even when other losses are positive.
    return nll.masked_fill(nll < -NEGATIVE_LOSS_TOLERANCE, torch.nan)


def checked_loss_value(loss, update):
    value = loss.detach().item()
    if not math.isfinite(value) or value < -NEGATIVE_LOSS_TOLERANCE:
        raise ValueError(
            f"invalid graph loss {value:.8g} at update {update}; expected a finite, nonnegative loss"
        )
    return value


def board(x):
    return x[:, :MAP].reshape(-1, 70, 11, 11)


def binary_mask(dev):
    return torch.tensor([i in BINARY_FIELDS for i in range(70)], device=dev).view(1, 70, 1, 1)


def decoded_board(raw, binary):
    return torch.where(binary, raw.sigmoid(), raw)


def decoder_loss(model, h, z, target, binary, start=None, entity_weight=0.0):
    raw, economy, tech = model.decode(h, z)
    labels = board(target[0])
    use_binary = binary & (labels >= 0) & (labels <= 1)
    bce = F.binary_cross_entropy_with_logits(raw, labels.clamp(0, 1), reduction="none")
    loss = torch.where(use_binary, bce, F.smooth_l1_loss(raw, labels, reduction="none"))
    if start is not None:
        weights = 1 + 4 * ((labels - board(start)).abs().amax(1, keepdim=True) > 0.02).to(raw.dtype)
        loss = loss * weights
    entities = raw.new_zeros(())
    if entity_weight:
        for begin, end in ((58, 64), (64, 70)):
            occupied = labels[:, begin:end].sum(1, keepdim=True) > 0.5
            entities = entities + (bce[:, begin:end] * occupied).sum() / (occupied.sum().clamp_min(1) * 6)
    return (
        loss.mean()
        + entity_weight * entities
        + F.smooth_l1_loss(economy, target[1])
        + 0.3 * F.binary_cross_entropy_with_logits(tech, target[0][:, TECH_BEGIN : OBS - 1])
    )


def occupancy_loss(model, fog, batch):
    if not model.enemy_supervise:
        return fog.new_zeros(())
    labels = batch[2].reshape_as(fog).to(fog.dtype)
    mask = board(batch[0])[:, VISIBILITY] < 0.5
    loss = F.binary_cross_entropy_with_logits(fog, labels, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def latent_loss(h, z, desired_h, desired_z):
    return F.mse_loss(z, desired_z) + 0.1 * F.mse_loss(h, desired_h)


def alternative_loss(model, ema, h, z, moves, before, binary, dev, entity_weight):
    alternatives = [(j, row["actions"][i]) for j, (row, i) in enumerate(moves) if i in row["actions"]]
    if not alternatives:
        return z.new_zeros(())
    indices, labels = zip(*alternatives)
    owners = torch.tensor(indices, device=dev)
    codes, successors = zip(*labels)
    target = stack(successors, dev)
    pred_h, pred_z = model.fast_state(
        h.index_select(0, owners), z.index_select(0, owners), torch.tensor(codes, device=dev)
    )
    with torch.no_grad():
        target_h, target_z, _ = ema.encode_packed(target[0])
    loss = latent_loss(pred_h, pred_z, target_h, target_z)
    if model.successor_decode:
        loss = loss + 0.33 * decoder_loss(
            model, pred_h, pred_z, target, binary, before.index_select(0, owners), entity_weight
        )
    return loss


def round_loss(
    model,
    ema,
    turns,
    moves,
    binary,
    dev,
    pretrain,
    entity_weight,
    train_action_forks=False,
    slow_objective=None,
    metrics=None,
    *,
    compact_policy=False,
    policy_alignment=0,
):
    current, pre, reply, goal, outcome, counters = turn_batch(turns, dev)
    before, after, root, actor_goal, *actions = move_batch(
        moves, dev, completion_targets=True, compact_policy=compact_policy, policy_alignment=policy_alignment
    )
    x = torch.cat((current[0], before[0]))
    if slow_objective is None or pretrain:
        h, z, fog = model.encode_packed(x)
    else:
        h, raw_z, fog = model.encode_pre_tanh(model.input_from_packed(x))
        z = raw_z.tanh()
    n = len(turns)
    reconstruction = 0.5 * (
        decoder_loss(model, h[:n], z[:n], current, binary, entity_weight=entity_weight)
        + decoder_loss(model, h[n:], z[n:], before, binary, entity_weight=entity_weight)
    )
    belief = 0.5 * (occupancy_loss(model, fog[:n], current) + occupancy_loss(model, fog[n:], before))
    loss = reconstruction + belief
    if pretrain:
        return loss

    if compact_policy:
        actual, codes, move_owners, slots, valid, policy_targets = actions[0]
    else:
        codes, valid, chosen, policy_targets = actions
        move_id = torch.arange(len(moves), device=dev)
        actual = codes[move_id, chosen]
        move_owners = move_id.repeat_interleave(codes.size(1))
        codes = codes.flatten(0, 1)
    ph, pz, rh, rz, g = model.slow(h[:n], z[:n], goal)
    ah, az = model.fast_state(h[n:], z[n:], actual)
    with torch.no_grad():
        target_h, target_z, _ = ema.encode_packed(torch.cat((pre[0], reply[0], after[0])))
        first, second, third = target_h.split([n, n, len(moves)])
        true_pre, true_reply, true_after = target_z.split([n, n, len(moves)])
        root_h, root_z, _ = model.encode_packed(root)
        _, plan_pre, _, plan_reply, _ = model.slow(root_h, root_z, actor_goal)
        actor_target = plan_pre if model.own_horizon else plan_reply
    slow_target = true_pre
    regularization = pz.new_zeros(())
    if slow_objective is not None:
        _, raw_pre, _ = model.encode_pre_tanh(model.input_from_packed(pre[0]))
        if slow_objective.joint_target:
            slow_target = raw_pre.tanh()
        regularization = slow_objective.penalty(raw_z[:n], raw_pre)
    slow_strategic = F.mse_loss(pz, slow_target)
    transition = (
        slow_strategic
        + 0.1 * F.mse_loss(ph, first)
        + latent_loss(rh, rz, second, true_reply)
        + latent_loss(ah, az, third, true_after)
    )
    if metrics is not None:
        metrics["slow_strategic_mse"] = slow_strategic.detach()
        metrics["sigreg_weighted"] = regularization.detach()
    if model.successor_decode:
        transition = transition + 0.33 * (
            decoder_loss(model, ph, pz, pre, binary, current[0], entity_weight)
            + decoder_loss(model, rh, rz, reply, binary, current[0], entity_weight)
            + decoder_loss(model, ah, az, after, binary, before[0], entity_weight)
        )
    if train_action_forks:
        transition = transition + 0.25 * alternative_loss(
            model, ema, h[n:], z[n:], moves, before[0], binary, dev, entity_weight
        )
    chosen_horizon = pz if model.own_horizon else rz
    true_horizon = true_pre if model.own_horizon else true_reply
    value_loss = F.mse_loss(model.value(true_horizon).tanh().flatten(), outcome) + 0.5 * F.mse_loss(
        model.value(chosen_horizon).tanh().flatten(), outcome
    )
    target_vector = counters[:, :6] - counters[:, 6:]
    weights = counters.new_tensor([1.6, 0.35, 0.15, 0.45, 0.15, 0.7])
    direct = model.direct(torch.cat((z[:n], g), 1)).tanh().flatten()
    direct_loss = F.mse_loss(direct, ((target_vector * weights).sum(1) / 3).tanh())
    outcome_loss = F.smooth_l1_loss(model.outcome(rz), counters)
    logits = model.score_actors(h[n:], z[n:], actor_goal, actor_target, codes, move_owners)
    if compact_policy:
        # Alignment rows scatter into an ignored tail and never enter the legal loss.
        nslots = valid.numel()
        logits = logits.new_zeros(nslots + policy_alignment).scatter(0, slots, logits)[:nslots]
    policy_loss = grouped_nll(logits.reshape_as(valid), valid, policy_targets).mean()
    return (
        loss + transition + 0.5 * value_loss + outcome_loss + 0.2 * direct_loss + policy_loss + regularization
    )


def proposal_loss(model, groups, dev):
    if not groups:
        return torch.zeros((), device=dev)
    obs = stack([group[0]["states"][0] for group in groups], dev)[0]
    _, z, _ = model.encode_packed(obs)
    goals = torch.tensor([row["goal"] for group in groups for row in group], device=dev)
    latent = z.repeat_interleave(
        torch.tensor([len(group) for group in groups], device=dev), dim=0, output_size=len(goals)
    )
    scores = model.proposer(torch.cat((latent, model.goal_embedding(goals)), 1)).flatten()
    losses = []
    offset = 0
    for group in groups:
        selected = torch.tensor(
            [r["result"] == max(row["result"] for row in group) for r in group], device=dev
        )
        if any(r["result"] != group[0]["result"] for r in group):
            row = scores[offset : offset + len(group)]
            losses.append(grouped_nll(row, torch.ones_like(selected), selected))
        offset += len(group)
    return torch.stack(losses).mean() if losses else scores.mean() * 0


def sample_cycle(rows, count, rng):
    order = list(range(len(rows)))
    rng.shuffle(order)
    position = 0
    while True:
        if position >= len(order):
            rng.shuffle(order)
            position = 0
        indices = order[position : position + count]
        position += count
        yield [rows[i] for i in indices]
