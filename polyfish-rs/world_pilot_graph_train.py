"""Train matched graph-pilot arms with whole-turn and per-move supervision."""

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from world_pilot_common import update_ema
from world_pilot_graph import ARMS, MAP, OBS, SCHEMA, TECH_BEGIN, VISIBILITY
from world_pilot_graph_data import Corpus, move_batch, stack, turn_batch
from world_pilot_graph_input import INPUT_SCHEMA, UNIT_ARMS, StructuredGraphPilot, make_model

BINARY_FIELDS = (*range(12), 14, *range(16, 25), 28, 29, 30, 34, 35, 36,
                 38, 39, 43, 44, 45, 47, 48, 49, 50, 51, 53, 55, 56, *range(58, 70))
NEGATIVE_LOSS_TOLERANCE = 1e-6


def grouped_nll(logits, eligible, selected):
    logp = F.log_softmax(logits.masked_fill(~eligible, -torch.inf), dim=-1)
    nll = -logp.masked_fill(~(eligible & selected), -torch.inf).logsumexp(-1)
    # Surface invalid rows through the pre-update guard even when other losses are positive.
    return nll.masked_fill(nll < -NEGATIVE_LOSS_TOLERANCE, torch.nan)


def checked_loss_value(loss, update):
    value = loss.detach().item()
    if not math.isfinite(value) or value < -NEGATIVE_LOSS_TOLERANCE:
        raise ValueError(f"invalid graph loss {value:.8g} at update {update}; expected a finite, nonnegative loss")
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
            occupied = (labels[:, begin:end].sum(1, keepdim=True) > .5)
            entities = entities + (bce[:, begin:end] * occupied).sum() / (occupied.sum().clamp_min(1) * 6)
    return loss.mean() + entity_weight * entities + F.smooth_l1_loss(economy, target[1]) + .3 * F.binary_cross_entropy_with_logits(
        tech, target[0][:, TECH_BEGIN:OBS - 1])


def occupancy_loss(model, fog, batch):
    if not model.enemy_supervise:
        return fog.new_zeros(())
    labels = batch[2].reshape_as(fog).to(fog.dtype)
    mask = board(batch[0])[:, VISIBILITY] < .5
    loss = F.binary_cross_entropy_with_logits(fog, labels, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def latent_loss(h, z, desired_h, desired_z):
    return F.mse_loss(z, desired_z) + .1 * F.mse_loss(h, desired_h)


def alternative_loss(model, ema, h, z, moves, before, binary, dev, entity_weight):
    alternatives = [(j, row["actions"][i]) for j, (row, i) in enumerate(moves) if i in row["actions"]]
    if not alternatives:
        return z.new_zeros(())
    indices, labels = zip(*alternatives)
    owners = torch.tensor(indices, device=dev)
    codes, successors = zip(*labels)
    target = stack(successors, dev)
    pred_h, pred_z = model.fast_state(h.index_select(0, owners), z.index_select(0, owners),
                                     torch.tensor(codes, device=dev))
    with torch.no_grad():
        target_h, target_z, _ = ema.encode_packed(target[0])
    loss = latent_loss(pred_h, pred_z, target_h, target_z)
    if model.successor_decode:
        loss = loss + .33 * decoder_loss(model, pred_h, pred_z, target, binary,
                                         before.index_select(0, owners), entity_weight)
    return loss


def round_loss(model, ema, turns, moves, binary, dev, pretrain, entity_weight,
               train_action_forks=False, slow_objective=None, metrics=None, *, compact_policy=False,
               policy_alignment=0):
    current, pre, reply, goal, outcome, counters = turn_batch(turns, dev)
    before, after, root, actor_goal, *actions = move_batch(
        moves, dev, completion_targets=True, compact_policy=compact_policy,
        policy_alignment=policy_alignment)
    x = torch.cat((current[0], before[0]))
    if slow_objective is None or pretrain:
        h, z, fog = model.encode_packed(x)
    else:
        h, raw_z, fog = model.encode_pre_tanh(model.input_from_packed(x))
        z = raw_z.tanh()
    n = len(turns)
    reconstruction = .5 * (decoder_loss(model, h[:n], z[:n], current, binary, entity_weight=entity_weight)
                             + decoder_loss(model, h[n:], z[n:], before, binary, entity_weight=entity_weight))
    belief = .5 * (occupancy_loss(model, fog[:n], current) + occupancy_loss(model, fog[n:], before))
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
    transition = (slow_strategic + .1 * F.mse_loss(ph, first)
                  + latent_loss(rh, rz, second, true_reply) + latent_loss(ah, az, third, true_after))
    if metrics is not None:
        metrics["slow_strategic_mse"] = slow_strategic.detach()
        metrics["sigreg_weighted"] = regularization.detach()
    if model.successor_decode:
        transition = transition + .33 * (
            decoder_loss(model, ph, pz, pre, binary, current[0], entity_weight)
            + decoder_loss(model, rh, rz, reply, binary, current[0], entity_weight)
            + decoder_loss(model, ah, az, after, binary, before[0], entity_weight))
    if train_action_forks:
        transition = transition + .25 * alternative_loss(model, ema, h[n:], z[n:], moves, before[0],
                                                          binary, dev, entity_weight)
    chosen_horizon = pz if model.own_horizon else rz
    true_horizon = true_pre if model.own_horizon else true_reply
    value_loss = F.mse_loss(model.value(true_horizon).tanh().flatten(), outcome) + .5 * F.mse_loss(
        model.value(chosen_horizon).tanh().flatten(), outcome)
    target_vector = counters[:, :6] - counters[:, 6:]
    weights = counters.new_tensor([1.6, .35, .15, .45, .15, .7])
    direct = model.direct(torch.cat((z[:n], g), 1)).tanh().flatten()
    direct_loss = F.mse_loss(direct, ((target_vector * weights).sum(1) / 3).tanh())
    outcome_loss = F.smooth_l1_loss(model.outcome(rz), counters)
    logits = model.score_actors(h[n:], z[n:], actor_goal, actor_target, codes, move_owners)
    if compact_policy:
        # Alignment rows scatter into an ignored tail and never enter the legal loss.
        nslots = valid.numel()
        logits = logits.new_zeros(nslots + policy_alignment).scatter(0, slots, logits)[:nslots]
    policy_loss = grouped_nll(logits.reshape_as(valid), valid, policy_targets).mean()
    return loss + transition + .5 * value_loss + outcome_loss + .2 * direct_loss + policy_loss + regularization


def proposal_loss(model, groups, dev):
    if not groups:
        return torch.zeros((), device=dev)
    obs = stack([group[0]["states"][0] for group in groups], dev)[0]
    _, z, _ = model.encode_packed(obs)
    goals = torch.tensor([row["goal"] for group in groups for row in group], device=dev)
    latent = z.repeat_interleave(torch.tensor([len(group) for group in groups], device=dev), dim=0, output_size=len(goals))
    scores = model.proposer(torch.cat((latent, model.goal_embedding(goals)), 1)).flatten()
    losses = []
    offset = 0
    for group in groups:
        selected = torch.tensor([r["result"] == max(row["result"] for row in group) for r in group], device=dev)
        if any(r["result"] != group[0]["result"] for r in group):
            row = scores[offset:offset + len(group)]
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
        indices = order[position:position + count]
        position += count
        yield [rows[i] for i in indices]


def train(args):
    from world_pilot_graph_eval import evaluate, objective

    start = time.monotonic()
    corpus = Corpus(args.data, args.split)
    path = Path(args.output)
    path.mkdir(parents=True, exist_ok=False)
    (path / "split.json").write_text(json.dumps(corpus.split, indent=2))
    train_turns, train_moves, train_groups = corpus.parts("train")
    train_groups = [group for group in train_groups if len({r["result"] for r in group}) > 1]
    validation = corpus.parts("validation")
    dev = torch.device(args.device)
    if dev.type == "cpu":
        torch.set_num_threads(args.threads)
    mask = binary_mask(dev)
    updates = (args.move_epochs * math.ceil(len(train_moves) / (args.batch * 2))
               if args.move_epochs else args.updates)
    report = {"schema": SCHEMA, "device": str(dev), "train_turns": len(train_turns),
              "train_moves": len(train_moves), "rankable_train_forks": len(train_groups),
              "data": args.data, "seed": args.seed, "batch": args.batch, "pretrain_updates": args.pretrain,
              "joint_updates": updates, "move_epochs": args.move_epochs, "train_action_forks": args.train_action_forks,
              "available_action_forks": sum(len(row["actions"]) for row in train_turns),
              "entity_decode_weight": args.entity_decode_weight, "arms": {}}
    print(json.dumps({**report, "corpus_seconds": time.monotonic() - start}), flush=True)
    for arm in args.arms:
        begin = time.monotonic()
        torch.manual_seed(args.seed)
        model = make_model(arm, args.horizon).to(dev)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        turns = sample_cycle(train_turns, args.batch, random.Random(args.seed + 1))
        moves = sample_cycle(train_moves, args.batch * 2, random.Random(args.seed + 2))
        groups = sample_cycle(train_groups, max(1, args.batch // 2), random.Random(args.seed + 3)) if train_groups else None
        losses = []
        joint_move_samples = 0
        joint_action_forks = 0
        for step in range(args.pretrain + updates):
            pretrain = step < args.pretrain
            if args.move_epochs and step == args.pretrain:
                moves = sample_cycle(train_moves, args.batch * 2, random.Random(args.seed + 2))
            move_rows = next(moves)
            if not pretrain:
                joint_move_samples += len(move_rows)
                if args.train_action_forks:
                    joint_action_forks += sum(i in row["actions"] for row, i in move_rows)
            loss = round_loss(model, ema, next(turns), move_rows, mask, dev, pretrain, args.entity_decode_weight,
                              args.train_action_forks)
            if not pretrain and groups is not None:
                loss = loss + .25 * proposal_loss(model, next(groups), dev)
            loss_value = checked_loss_value(loss, f"{arm}/{step + 1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            update_ema(ema, model, decay=.95)
            if (step + 1) % 20 == 0 or step + 1 == args.pretrain + updates:
                point = {"arm": arm, "update": step + 1, "loss": loss_value, "seconds": time.monotonic() - begin}
                losses.append(point)
                print(json.dumps(point), flush=True)
        metrics = evaluate(model, validation, dev, args.eval_limit)
        checkpoint = {"schema": SCHEMA, "arm": arm, "horizon": args.horizon, "latent": model.latent,
                      "state": model.cpu().state_dict(), "split": corpus.split}
        if isinstance(model, StructuredGraphPilot):
            checkpoint["input_schema"] = INPUT_SCHEMA
        torch.save(checkpoint, path / f"{arm}.pt")
        report["arms"][arm] = {"validation": metrics, "loss": losses, "seconds": time.monotonic() - begin,
                                "joint_move_samples": joint_move_samples, "joint_action_forks": joint_action_forks}
        print(json.dumps({"arm": arm, "validation": metrics}), flush=True)
        (path / "report.json").write_text(json.dumps(report, indent=2))
    candidates = [a for a in report["arms"] if ARMS[a].latent == 384] or list(report["arms"])
    report["selected"] = min(candidates, key=lambda a: objective(report["arms"][a]["validation"]))
    report["seconds"] = time.monotonic() - start
    (path / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"selected": report["selected"], "seconds": report["seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--split")
    parser.add_argument("--output", required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS,
                        default=[a for a in ARMS if a not in (*UNIT_ARMS, "structured384")])
    parser.add_argument("--horizon", choices=("own", "reply"), default="own")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--pretrain", type=int, default=30)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--move-epochs", type=int, default=0, help="Use this many complete move passes for joint training")
    parser.add_argument("--train-action-forks", action="store_true")
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=31602)
    parser.add_argument("--lr", type=float, default=0.0007)
    parser.add_argument("--entity-decode-weight", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.batch, args.pretrain, args.updates) < 1 or min(args.eval_limit, args.entity_decode_weight, args.move_epochs) < 0:
        parser.error("positive batch and training budgets and nonnegative eval limit required")
    train(args)


if __name__ == "__main__":
    main()
