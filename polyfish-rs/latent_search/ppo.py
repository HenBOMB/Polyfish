"""Train the search-free policy and value head on newly collected games."""

import argparse
import gzip
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from train import NUM_ACTION_TYPES, PLAYER_STATE_DIM, SPATIAL_CHANNELS, PolyZeroNet

MAGIC = b"PFPPO002"
BOARD = 11
CHANNELS = SPATIAL_CHANNELS
PLAYER = PLAYER_STATE_DIM
SPATIAL = CHANNELS * BOARD * BOARD
DECISION = struct.Struct("<BBHHHHHff")
ENDING = struct.Struct("<BBHfHHHHH")
FEATURE = np.dtype([("index", "<u2"), ("value", "<f4")])
HEADS = ("action_type", "source_spatial", "target_spatial", "move_option")
WIDTHS = (NUM_ACTION_TYPES, BOARD * BOARD, BOARD * BOARD, 192)


@dataclass
class Decision:
    seat: int
    turn: int
    ply: int
    chosen: int
    logp: float
    value: float
    legal: np.ndarray
    features: np.ndarray
    advantage: float = 0.0
    outcome: float = 0.0


@dataclass
class Game:
    seed: int
    decisions: list
    result: float
    elimination: bool
    plies: int
    early_turns: int
    early_passes: int
    middle_turns: int
    middle_passes: int


def read_game(path):
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    if data[:8] != MAGIC or len(data) < 16 + ENDING.size:
        raise ValueError(f"invalid PPO archive {path}")
    (seed,) = struct.unpack_from("<q", data, 8)
    if path.name != f"{seed}.ppo.gz":
        raise ValueError(f"archived seed disagrees with filename {path}")
    offset = 16
    rows = []
    while offset < len(data) and data[offset] == 1:
        _, seat, turn, ply, chosen, n, nnz, logp, value = DECISION.unpack_from(data, offset)
        offset += DECISION.size
        legal = np.frombuffer(data, dtype=np.uint8, count=4 * n, offset=offset).reshape(n, 4)
        offset += legal.size
        features = np.frombuffer(data, dtype=FEATURE, count=nnz, offset=offset)
        offset += nnz * FEATURE.itemsize
        if seat not in (1, 2) or n < 2 or chosen >= n or (rows and rows[-1].ply >= ply):
            raise ValueError(f"invalid decision identity in {path} at ply {ply}")
        if not math.isfinite(logp) or logp > 1e-6 or not math.isfinite(value) or abs(value) > 1.0001:
            raise ValueError(f"invalid behavior log probability or value in {path}")
        if np.any(legal > WIDTHS):
            raise ValueError(f"invalid legal coding in {path}")
        ids = features["index"]
        if (
            len(ids) == 0
            or ids[-1] >= SPATIAL + PLAYER
            or np.any(ids[1:] <= ids[:-1])
            or not np.isfinite(features["value"]).all()
        ):
            raise ValueError(f"invalid PPO feature indices in {path}")
        rows.append(Decision(seat, turn, ply, chosen, logp, value, legal, features))
    if len(data) - offset != ENDING.size:
        raise ValueError(f"missing or trailing terminal record in {path}")
    tag, ending, final_turn, result, plies, early_turns, early_passes, middle_turns, middle_passes = (
        ENDING.unpack_from(data, offset)
    )
    if (
        tag != 2
        or ending not in (0, 1)
        or result not in (-1, 0, 1)
        or early_passes > early_turns
        or middle_passes > middle_turns
        or (rows and rows[-1].ply >= plies)
        or (rows and rows[-1].turn > final_turn)
    ):
        raise ValueError(f"invalid terminal outcome in {path}")
    return Game(
        seed, rows, result, bool(ending), plies, early_turns, early_passes, middle_turns, middle_passes
    )


def label_game(game, trace_lambda):
    for seat in (1, 2):
        sequence = [row for row in game.decisions if row.seat == seat]
        outcome = game.result if seat == 1 else -game.result
        future = None
        advantage = 0.0
        for row in reversed(sequence):
            if future is None:
                advantage = outcome - row.value
            else:
                if row.turn > future.turn:
                    raise ValueError(f"PPO seat moved backward in game {game.seed}")
                carry = trace_lambda ** (future.turn - row.turn)
                advantage = future.value - row.value + carry * advantage
            row.advantage = advantage
            row.outcome = row.value + advantage
            future = row


def collate(rows, device):
    width = ((max(len(row.legal) for row in rows) + 31) // 32) * 32
    x = np.zeros((len(rows), SPATIAL + PLAYER), dtype=np.float32)
    legal = np.zeros((len(rows), width, 4), dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=bool)
    for i, row in enumerate(rows):
        x[i, row.features["index"]] = row.features["value"]
        n = len(row.legal)
        legal[i, :n] = row.legal
        mask[i, :n] = True
    spatial = torch.from_numpy(x[:, :SPATIAL].copy()).reshape(-1, CHANNELS, BOARD, BOARD).to(device)
    player = torch.from_numpy(x[:, SPATIAL:].copy()).to(device)
    return spatial, player, torch.from_numpy(legal).to(device), torch.from_numpy(mask).to(device)


def legal_distribution(policy, legal, valid):
    scores = None
    for i, (key, width) in enumerate(zip(HEADS, WIDTHS)):
        logits = policy[key]
        if logits.shape[1] != width:
            raise ValueError(f"{key} logits have width {logits.shape[1]}, expected {width}")
        terms = F.pad(F.log_softmax(logits, dim=1), (0, 1)).gather(1, legal[..., i])
        scores = terms if scores is None else scores + terms
    return F.log_softmax(scores.masked_fill(~valid, -torch.inf), dim=1)


def predict(model, batch):
    spatial, player, legal, valid = batch
    policy, values = model(spatial, player)
    return legal_distribution(policy, legal, valid), values["win"].flatten().tanh()


def taken(logp, rows):
    chosen = torch.tensor([row.chosen for row in rows], device=logp.device).unsqueeze(1)
    return logp.gather(1, chosen).flatten()


def check_behavior(model, rows, device):
    packed = []
    logp_error = value_error = 0.0
    with torch.inference_mode():
        for start in range(0, len(rows), 128):
            part = rows[start : start + 128]
            batch = collate(part, device)
            logp, value = predict(model, batch)
            logp_error = max(
                logp_error,
                float(
                    (taken(logp, part) - torch.tensor([row.logp for row in part], device=device)).abs().max()
                ),
            )
            value_error = max(
                value_error,
                float((value - torch.tensor([row.value for row in part], device=device)).abs().max()),
            )
            packed.append((batch, logp))
    if not math.isfinite(logp_error + value_error) or logp_error > 0.002 or value_error > 0.002:
        raise ValueError(f"Rust/Python PPO parity failed, logp={logp_error:.5g} value={value_error:.5g}")
    return {"rows": len(rows), "max_logp_error": logp_error, "max_value_error": value_error}, packed


@torch.inference_mode()
def actual_kl(model, frozen):
    total = count = 0
    for batch, old in frozen:
        logp, _ = predict(model, batch)
        valid = batch[3]
        delta = old.masked_fill(~valid, 0) - logp.masked_fill(~valid, 0)
        kl = (old.exp() * delta).sum(1)
        total += float(kl.sum())
        count += kl.numel()
    return total / count


def actor_loss(old, new, advantages, clip=0.2):
    ratio = (new - old).clamp(-20.0, 20.0).exp()
    bounded = ratio.clamp(1 - clip, 1 + clip)
    return -torch.minimum(ratio * advantages, bounded * advantages).mean(), ratio


def update(model, optimizer, rows, advantages, device, entropy_weight):
    batch = collate(rows, device)
    distribution, critic = predict(model, batch)
    old = torch.tensor([row.logp for row in rows], device=device)
    targets = torch.tensor([row.outcome for row in rows], device=device)
    policy_loss, ratio = actor_loss(old, taken(distribution, rows), advantages)
    critic_loss = F.mse_loss(critic, targets)
    entropy = -(distribution.exp() * distribution.masked_fill(~batch[3], 0)).sum(1).mean()
    loss = policy_loss + 0.5 * critic_loss - entropy_weight * entropy
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite PPO loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    optimizer.step()
    return np.array(
        [
            float(x.detach())
            for x in (
                policy_loss,
                critic_loss,
                entropy,
                ((ratio - 1).abs() > 0.2).float().mean(),
                norm,
            )
        ]
    )


def snapshot(model, optimizer):
    weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    state = optimizer.state_dict()
    state["state"] = {
        key: {
            name: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
            for name, value in fields.items()
        }
        for key, fields in state["state"].items()
    }
    return weights, state


def train(args):
    start = time.monotonic()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = PolyZeroNet(CHANNELS, PLAYER, BOARD, BOARD).to(device)
    model.load_state_dict(load_file(args.model))
    model.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.optimizer:
        optimizer.load_state_dict(torch.load(args.optimizer, weights_only=True, map_location="cpu"))
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    games = [read_game(path) for path in sorted(args.data.glob("*.ppo.gz"))]
    if not games or len({game.seed for game in games}) != len(games):
        raise ValueError("empty PPO rollout or duplicate seed")
    for game in games:
        label_game(game, args.trace_lambda)
    rows = [row for game in games for row in game.decisions]
    if not rows:
        raise ValueError("PPO rollout has no sampled decisions")
    selected = rng.choice(len(rows), size=min(len(rows), args.parity_rows), replace=False)
    parity, frozen = check_behavior(model, [rows[i] for i in selected], device)
    print(json.dumps({"behavior_parity": parity}), flush=True)

    adv = np.array([row.advantage for row in rows], dtype=np.float32)
    adv_mean, adv_std = float(adv.mean()), float(adv.std())
    if not np.isfinite(adv).all() or adv_std < 1e-7:
        raise ValueError("PPO rollout has degenerate advantages")
    adv = (adv - adv_mean) / adv_std
    advantages = torch.from_numpy(adv).to(device)
    reference = snapshot(model, optimizer)
    accepted = []
    used = np.zeros(len(rows), dtype=bool)
    rejected = None
    updates = 0
    evaluated = 0
    check_rows = args.batch * 16
    for epoch in range(args.epochs):
        order = rng.permutation(len(rows))
        for block_start in range(0, len(order), check_rows):
            block = order[block_start : block_start + check_rows]
            sums = np.zeros(5)
            for start_at in range(0, len(block), args.batch):
                indices = block[start_at : start_at + args.batch]
                values = update(
                    model,
                    optimizer,
                    [rows[i] for i in indices],
                    advantages[indices.tolist()],
                    device,
                    args.entropy,
                )
                sums += values * len(indices)
                evaluated += 1
            kl = actual_kl(model, frozen)
            stats = dict(
                epoch=epoch + 1,
                kl=kl,
                rows=len(block),
                updates=math.ceil(len(block) / args.batch),
                **dict(
                    zip(
                        ("policy_loss", "critic_loss", "entropy", "clip_fraction", "gradient_norm"),
                        (sums / len(block)).tolist(),
                    )
                ),
            )
            if not math.isfinite(kl):
                raise ValueError("nonfinite PPO policy KL")
            if kl > args.target_kl:
                model.load_state_dict(reference[0])
                optimizer.load_state_dict(reference[1])
                rejected = stats
                break
            reference = snapshot(model, optimizer)
            accepted.append(stats)
            used[block] = True
            updates += stats["updates"]
            print(json.dumps(stats), flush=True)
        if rejected:
            break

    weights, state = reference
    args.output.mkdir(parents=True, exist_ok=True)
    temp = args.output / "model.staging"
    save_file(weights, temp)
    temp.replace(args.output / "model.safetensors")
    temp = args.output / "optimizer.staging"
    torch.save(state, temp)
    temp.replace(args.output / "optimizer.pt")
    summary = dict(
        games=len(games),
        decisions=len(rows),
        plies=sum(game.plies for game in games),
        eliminations=sum(game.elimination for game in games),
        advantage_mean=adv_mean,
        advantage_std=adv_std,
        early_turns=sum(game.early_turns for game in games),
        early_passes=sum(game.early_passes for game in games),
        middle_turns=sum(game.middle_turns for game in games),
        middle_passes=sum(game.middle_passes for game in games),
        behavior_parity=parity,
        accepted_blocks=accepted,
        rejected_block=rejected,
        optimizer_resumed=bool(args.optimizer),
        updates=updates,
        attempted_updates=evaluated,
        unique_gradient_decisions=int(used.sum()),
        gradient_games=int(
            np.unique(np.repeat(np.arange(len(games)), [len(g.decisions) for g in games])[used]).size
        ),
        seconds=time.monotonic() - start,
    )
    (args.output / "ppo_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--optimizer", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=31602)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--trace-lambda", type=float, default=0.95)
    parser.add_argument("--parity-rows", type=int, default=256)
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch, args.parity_rows) < 1
        or args.lr <= 0
        or args.target_kl <= 0
        or args.entropy < 0
        or not 0 <= args.trace_lambda <= 1
    ):
        parser.error("invalid PPO configuration")
    train(args)


if __name__ == "__main__":
    main()
