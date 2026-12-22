"""Fit portfolio imitation and exact dynamics, then refresh dynamics and value with self-play."""

import argparse
import base64
import copy
import gzip
import json
import random
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from world_pilot_common import update_ema
from world_pilot_graph import ARMS, BOARD, NODE, OBS, PACKED, SCHEMA as GRAPH_SCHEMA
from world_pilot_graph_eval import Metrics, compare, load
from world_pilot_graph_input import INPUT_SCHEMA, StructuredGraphPilot, make_model
from world_pilot_graph_train import (
    binary_mask, board, checked_loss_value, decoded_board, decoder_loss, grouped_nll, latent_loss,
)
from world_pilot_portfolio_credit import END_TURN, annotate_self_play_credit
from world_pilot_portfolio_model import ATTACK_ORDER, MAX_ORDERS, SAVE_FOR_TECH, TECHNOLOGY_COUNT, PortfolioPilot


TRACE_SCHEMA = "polyfish-portfolio-v2"
LEGACY_TRACE_SCHEMA = "polyfish-portfolio-v1"
CHECKPOINT_SCHEMA = "polyfish-portfolio-checkpoint-v2"
LEGACY_CHECKPOINT_SCHEMA = "polyfish-portfolio-checkpoint-v1"
LEGACY_MAX_ORDERS = 3
ORDER_NAMES = ("capture", "approach", "explore", "defend", "save_for_tech", "attack")
GAMES_PER_CHUNK = 3
SELF_PLAY_CREDIT_WEIGHT = .25


def unpack_frames(frames, device):
    """Restore zero graph padding omitted by the engine's compact wire format."""
    data = np.zeros((len(frames), PACKED), dtype=np.float32)
    for row, frame in zip(data, frames, strict=True):
        compact = np.frombuffer(base64.b64decode(frame, validate=True), dtype="<f4")
        n = len(compact) - BOARD
        if not OBS + 2 * NODE <= n <= PACKED - BOARD or (n - OBS) % NODE:
            raise ValueError(f"invalid portfolio frame length: {len(compact)} floats")
        row[:n] = compact[:-BOARD]
        row[-BOARD:] = compact[-BOARD:]
    return torch.from_numpy(data).to(device)


def trace_paths(root):
    root = Path(root)
    paths = [root] if root.is_file() else sorted(root.rglob("*.jsonl.gz"))
    if not paths:
        raise ValueError(f"no portfolio traces at {root}")
    index = []
    for path in paths:
        with gzip.open(path, "rt") as source:
            first = next((json.loads(line) for line in source if line.strip()), None)
        if first is None or first["type"] != "turn":
            raise ValueError(f"{path}: expected a starting turn")
        index.append((first["seed"], path))
    return index


def order_binding(order):
    kind, source, target = order
    # All economy orders share one slot outside the unit and tile namespaces.
    return (BOARD, BOARD) if kind == SAVE_FOR_TECH else (source, target)


def valid_order(order, allow_technology):
    if not isinstance(order, list) or len(order) != 3 or any(type(value) is not int for value in order):
        return False
    kind, source, target = order
    if kind == SAVE_FOR_TECH:
        return allow_technology and source == BOARD and 0 <= target < TECHNOLOGY_COUNT
    spatial_kind = 0 <= kind < SAVE_FOR_TECH or (allow_technology and kind == ATTACK_ORDER)
    return spatial_kind and 0 <= source < BOARD and 0 <= target < BOARD


def validate_turn(path, row, schema):
    selected, candidates, completed = row["selected"], row["candidates"], row["completed"]
    limit = LEGACY_MAX_ORDERS if schema == LEGACY_TRACE_SCHEMA else MAX_ORDERS
    if (len(selected) > limit or len(completed) != len(selected)
            or any(type(i) is not int or not 0 <= i < len(candidates) for i in selected)
            or any(not valid_order(order, schema == TRACE_SCHEMA) for order in candidates)):
        raise ValueError(f"{path}: malformed orders on turn {row['turn']}")
    bindings = [order_binding(candidates[i]) for i in selected]
    if any(len({binding[axis] for binding in bindings}) != len(selected) for axis in (0, 1)):
        raise ValueError(f"{path}: conflicting orders on turn {row['turn']}")
    if not row["moves"]:
        raise ValueError(f"{path}: no moves on turn {row['turn']}")
    for move in row["moves"]:
        served = move["served"]
        if (not 0 <= move["chosen"] < len(move["legal"]) or len(move["active"]) != len(selected)
                or (served is not None and
                    (type(served) is not int or not 0 <= served < len(selected) or not move["active"][served]))):
            raise ValueError(f"{path}: malformed move trace on turn {row['turn']}")
        if (teacher := move.get("teacher")) is not None:
            action, slot = teacher["action"], teacher["served"]
            if (type(action) is not int or len(move["legal"]) <= 1
                    or not 0 <= action < len(move["legal"])
                    or (slot is not None and
                        (type(slot) is not int or not 0 <= slot < len(selected) or not move["active"][slot]))):
                raise ValueError(f"{path}: malformed actor teacher label on turn {row['turn']}")


def game_turns(path, seed):
    turns = []
    results = None
    schema = None
    with gzip.open(path, "rt") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["seed"] != seed or results is not None:
                raise ValueError(f"{path}: records must belong to one game followed by a result")
            if row["type"] == "result":
                results = row["results"]
                schema = row["schema"]
                if (schema not in (TRACE_SCHEMA, LEGACY_TRACE_SCHEMA) or len(results) != 2 or results[0] != -results[1]
                        or any(not -1 <= result <= 1 for result in results)):
                    raise ValueError(f"{path}: incompatible results or trace schema")
                continue
            if row["type"] != "turn" or row["seat"] not in (1, 2):
                raise ValueError(f"{path}: expected a turn for seat 1 or 2")
            turns.append(row)
    if not turns or results is None:
        raise ValueError(f"{path}: an incomplete game cannot supply training targets")
    for row in turns:
        validate_turn(path, row, schema)
        row["result"] = results[row["seat"] - 1]
    return turns


def sample_turns(paths, rng, *, credit=False):
    while True:
        shuffled = rng.sample(paths, len(paths))
        for start in range(0, len(shuffled), GAMES_PER_CHUNK):
            chunk = []
            for seed, path in shuffled[start:start + GAMES_PER_CHUNK]:
                turns = game_turns(path, seed)
                if credit:
                    annotate_self_play_credit(turns)
                chunk.extend(turns)
            rng.shuffle(chunk)
            yield from chunk


def validation_turns(paths, limit, rng):
    games = rng.sample(paths, min(len(paths), limit))
    base, extra = divmod(limit, len(games))
    for i, (seed, path) in enumerate(games):
        turns = game_turns(path, seed)
        yield from rng.sample(turns, min(len(turns), base + (i < extra)))


def partitions(args):
    teacher = trace_paths(args.teacher_data)
    self_play = trace_paths(args.self_play_data) if args.self_play_data else []
    if args.validation_data:
        validation = trace_paths(args.validation_data)
    else:
        seeds = sorted({seed for seed, _ in teacher})
        if len(seeds) < 2:
            raise ValueError("use at least two teacher seeds or pass a separate --validation-data")
        held_out = set(random.Random(args.seed).sample(seeds, max(1, len(seeds) // 5)))
        validation = [pair for pair in teacher if pair[0] in held_out]
        teacher = [pair for pair in teacher if pair[0] not in held_out]
    training = {seed for seed, _ in teacher + self_play}
    held_out = {seed for seed, _ in validation}
    if training & held_out:
        raise ValueError(f"training traces overlap validation seeds: {sorted(training & held_out)}")
    return teacher, self_play, validation, training, held_out


def load_portfolio(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["schema"] not in (CHECKPOINT_SCHEMA, LEGACY_CHECKPOINT_SCHEMA):
        raise ValueError("incompatible portfolio checkpoint")
    core = make_model(payload["arm"], payload["horizon"])
    expected_input = INPUT_SCHEMA if isinstance(core, StructuredGraphPilot) else None
    if payload["latent"] != core.latent or payload["input_schema"] != expected_input:
        raise ValueError("portfolio checkpoint backbone disagrees with its metadata")
    model = PortfolioPilot(core)
    if payload["schema"] == LEGACY_CHECKPOINT_SCHEMA:
        model.load_compatible_state_dict(payload["state"])
    else:
        model.load_state_dict(payload["state"])
    return model.to(device).eval(), payload


def initialize(args, device):
    if args.resume is None:
        return PortfolioPilot(make_model(args.arm, "own")).to(device), args.arm, "own", set()
    payload = torch.load(args.resume, map_location="cpu", weights_only=True)
    schema = payload["schema"]
    del payload
    if schema == GRAPH_SCHEMA:
        core, payload = load(args.resume, device)
        trained = payload.get("split", {}).get("train", [])
        model = PortfolioPilot(core).to(device)
    else:
        model, payload = load_portfolio(args.resume, device)
        trained = payload["train_seeds"]
    return model, payload["arm"], payload["horizon"], set(trained)


def decoder_target(packed):
    # The first graph row stores own stars, income, city count and unit count.
    return packed, packed[:, OBS + 4:OBS + 8].contiguous()


def turn_tensors(rows, device):
    width = max(1, max(len(row["candidates"]) for row in rows))
    candidates = np.zeros((len(rows), width, 3), dtype=np.int64)
    valid = np.zeros((len(rows), width), dtype=np.bool_)
    selected = np.zeros_like(valid)
    orders = np.zeros((len(rows), MAX_ORDERS, 3), dtype=np.int64)
    active = np.zeros((len(rows), MAX_ORDERS), dtype=np.bool_)
    for i, row in enumerate(rows):
        n = len(row["candidates"])
        if n:
            candidates[i, :n] = row["candidates"]
            valid[i, :n] = True
        ids = row["selected"]
        if ids:
            selected[i, ids] = True
            orders[i, :len(ids)] = candidates[i, ids]
            active[i, :len(ids)] = True
    return tuple(torch.from_numpy(value).to(device) for value in (candidates, valid, selected, orders, active))


def move_samples(rows, count, rng):
    for owner, row in enumerate(rows):
        moves = row["moves"]
        for index in rng.sample(range(len(moves)), min(len(moves), count)):
            move = moves[index]
            code = move["legal"][move["chosen"]]
            after = moves[index + 1]["before"] if index + 1 < len(moves) else row["end"]
            yield owner, move, code, after if code[0] < END_TURN else None


def policy_scores(model, h, z, orders, active, target, samples, device):
    codes = [code for _, move, _, _ in samples for code in move["legal"]]
    sizes = [len(move["legal"]) for _, move, _, _ in samples]
    width = max(sizes)
    owners = torch.tensor([i for i, size in enumerate(sizes) for _ in range(size)], device=device)
    slots = torch.tensor([i * width + j for i, size in enumerate(sizes) for j in range(size)], device=device)
    codes = torch.tensor(codes, device=device)
    chosen = torch.tensor([code for _, _, code, _ in samples], device=device)
    correct = (codes == chosen.index_select(0, owners)).all(1)
    logits = model.policy(h, z, orders, active, target, codes, owners)
    shape = (len(sizes), width)
    valid = torch.zeros(shape, dtype=torch.bool, device=device)
    targets = torch.zeros_like(valid)
    return (logits.new_zeros(valid.numel()).scatter(0, slots, logits).view(shape),
            valid.flatten().index_fill(0, slots, True).view(shape),
            targets.flatten().scatter(0, slots, correct).view(shape))


def proposal_loss(logits, counts, valid, selected, *, train_count=True):
    bce = F.binary_cross_entropy_with_logits(logits, selected.to(logits.dtype), reduction="none")
    positive = selected.sum(1)
    negative = valid.sum(1) - positive
    # A long candidate list should not erase the few positive order labels.
    losses = (bce * selected).sum(1) / positive.clamp_min(1)
    losses = losses + (bce * (valid & ~selected)).sum(1) / negative.clamp_min(1)
    groups = (positive > 0).long() + (negative > 0).long()
    candidate_loss = (losses / groups.clamp_min(1)).mean()
    return candidate_loss + F.cross_entropy(counts, positive) if train_count else candidate_loss


@dataclass
class EncodedBatch:
    current: torch.Tensor
    before: torch.Tensor
    h: torch.Tensor
    z: torch.Tensor
    root_h: torch.Tensor
    root_z: torch.Tensor
    move_h: torch.Tensor
    move_z: torch.Tensor
    candidates: torch.Tensor
    valid: torch.Tensor
    selected: torch.Tensor
    pre: tuple
    reply: tuple
    move_rows: torch.Tensor
    move_orders: torch.Tensor
    move_active: torch.Tensor


def forward_batch(model, rows, samples, device):
    """Use only the root, chosen order set and observed prefix for the actor."""
    current = unpack_frames([row["start"] for row in rows], device)
    before = unpack_frames([move["before"] for _, move, _, _ in samples], device)
    h, z, _ = model.core.encode_packed(torch.cat((current, before)))
    root_h, move_h = h.split((len(rows), len(samples)))
    root_z, move_z = z.split((len(rows), len(samples)))
    candidates, valid, selected, orders, active = turn_tensors(rows, device)
    pre_h, pre_z, reply_h, reply_z = model.forecast(root_h, root_z, orders, active)
    these_rows = torch.tensor([owner for owner, _, _, _ in samples], device=device)
    move_orders = orders.index_select(0, these_rows)
    move_active = torch.tensor([move["active"] + [False] * (MAX_ORDERS - len(move["active"]))
                                for _, move, _, _ in samples], dtype=torch.bool, device=device)
    return EncodedBatch(current, before, h, z, root_h, root_z, move_h, move_z, candidates, valid,
                        selected, (pre_h, pre_z), (reply_h, reply_z), these_rows, move_orders, move_active)


def transitions(rows, samples, encoded, core, device):
    reply = [i for i, row in enumerate(rows) if row["reply"] is not None]
    fast = [i for i, sample in enumerate(samples) if sample[3] is not None]
    yield "pre", *encoded.pre, encoded.current, [row["end"] for row in rows], list(range(len(rows)))
    if reply:
        indices = torch.tensor(reply, device=device)
        h, z = encoded.reply
        yield "reply", h[indices], z[indices], encoded.current[indices], [rows[i]["reply"] for i in reply], reply
    if fast:
        indices = torch.tensor(fast, device=device)
        codes = torch.tensor([samples[i][2] for i in fast], device=device)
        h, z = core.fast_state(encoded.move_h[indices], encoded.move_z[indices], codes)
        yield "fast", h, z, encoded.before[indices], [samples[i][3] for i in fast], fast


def fit_batch(model, ema, rows, teacher, samples, binary, device, *, self_play_credit=False):
    encoded = forward_batch(model, rows, samples, device)
    losses = {}
    if ema is not None:
        core = model.core
        own = torch.tensor([row["result"] for row in rows], dtype=torch.float32, device=device)
        recon_target = decoder_target(torch.cat((encoded.current, encoded.before)))
        losses["reconstruct"] = .5 * decoder_loss(core, encoded.h, encoded.z, recon_target, binary)
        for name, predicted_h, predicted_z, source, frames, indices in transitions(
                rows, samples, encoded, core, device):
            target = unpack_frames(frames, device)
            with torch.no_grad():
                exact_h, exact_z, _ = ema.core.encode_packed(target)
            losses[name] = latent_loss(predicted_h, predicted_z, exact_h, exact_z) + .33 * decoder_loss(
                core, predicted_h, predicted_z, decoder_target(target), binary, source, entity_weight=.2)
            if name != "fast":
                outcome = own[indices]
                # Terminal results supervise value on real and predicted endpoints.
                losses[f"{name}_value"] = (.25 * F.mse_loss(core.value(exact_z).tanh().flatten(), outcome)
                                           + .125 * F.mse_loss(core.value(predicted_z.detach()).tanh().flatten(), outcome))
    if teacher:
        valid = encoded.valid[:teacher]
        logits, counts = model.propose(encoded.root_h[:teacher], encoded.root_z[:teacher],
                                       encoded.candidates[:teacher], valid)
        losses["proposal"] = proposal_loss(logits, counts, valid, encoded.selected[:teacher],
                                            train_count=ema is not None)
        n = sum(owner < teacher for owner, _, _, _ in samples)
        actor_target = encoded.pre[1].detach().index_select(0, encoded.move_rows[:n])
        logits, legal, labels = policy_scores(
            model, encoded.move_h[:n], encoded.move_z[:n], encoded.move_orders[:n], encoded.move_active[:n],
            actor_target, samples[:n], device)
        losses["policy"] = grouped_nll(logits, legal, labels).mean()
    if self_play_credit:
        # A factual success licenses a positive label. Other candidates and the count stay unlabeled.
        labels = [(i, idx) for i in range(teacher, len(rows)) for idx in rows[i]["self_play_goal_credit"]]
        if labels:
            proposal_rows = sorted({i for i, _ in labels})
            local = {row: i for i, row in enumerate(proposal_rows)}
            owners, chosen = zip(*[(local[i], idx) for i, idx in labels])
            index = torch.tensor(proposal_rows, device=device)
            logits, _ = model.propose(encoded.root_h[index], encoded.root_z[index],
                                      encoded.candidates[index], encoded.valid[index])
            losses["self_play_proposal"] = SELF_PLAY_CREDIT_WEIGHT * F.softplus(
                -logits[torch.tensor(owners, device=device), torch.tensor(chosen, device=device)]
            ).mean()
        positions = [i for i, (row, move, _, _) in enumerate(samples)
                     if row >= teacher and move["self_play_credit"]]
        if positions:
            index = torch.tensor(positions, device=device)
            actor_target = encoded.pre[1].detach().index_select(0, encoded.move_rows[index])
            scores, legal, target = policy_scores(
                model, encoded.move_h[index], encoded.move_z[index], encoded.move_orders[index],
                encoded.move_active[index], actor_target, [samples[i] for i in positions], device)
            losses["self_play_policy"] = SELF_PLAY_CREDIT_WEIGHT * grouped_nll(scores, legal, target).mean()
    return losses


def matching_capacity(candidates, limit):
    """Find up to limit spatial assignments and one economy assignment."""
    edges = {}
    for order in candidates:
        source, target = order_binding(order)
        edges.setdefault(source, set()).add(target)
    owner = {}

    def assign(source, visited):
        for target in edges[source]:
            if target in visited:
                continue
            visited.add(target)
            if target not in owner or assign(owner[target], visited):
                owner[target] = source
                return True
        return False

    for source in edges:
        if len(owner) == limit:
            break
        assign(source, set())
    return len(owner)


def select_orders(scores, counts, candidates, limit=MAX_ORDERS):
    """Decode candidate and order-count logits into feasible candidate indices."""
    capacity = matching_capacity(candidates, min(limit, MAX_ORDERS))
    count = max(range(capacity + 1), key=counts.__getitem__)
    bindings = [order_binding(order) for order in candidates]
    ranked = sorted(range(len(candidates)), key=scores.__getitem__, reverse=True)
    picked, sources, targets = [], set(), set()
    for i, index in enumerate(ranked):
        if len(picked) == count:
            break
        source, target = bindings[index]
        if source in sources or target in targets:
            continue
        needed = count - len(picked) - 1
        if needed:
            remaining = [candidates[j] for j in ranked[i + 1:] if bindings[j][0] not in sources
                         and bindings[j][1] not in targets and bindings[j][0] != source
                         and bindings[j][1] != target]
            if matching_capacity(remaining, needed) < needed:
                continue
        sources.add(source)
        targets.add(target)
        picked.append(index)
    return picked


def proposal_metrics(metrics, rows, logits, counts):
    scores = logits.cpu().tolist()
    sizes = counts.cpu().tolist()
    for i, row in enumerate(rows):
        candidates = row["candidates"]
        expected = set(row["selected"])
        predicted = set(select_orders(scores[i], sizes[i], candidates))
        metrics.add("proposal_count_accuracy", torch.tensor(len(predicted) == len(expected)))
        metrics.add(f"proposal_count_{len(expected)}_accuracy", torch.tensor(len(predicted) == len(expected)))
        metrics.add("proposal_exact_set_accuracy", torch.tensor(predicted == expected))
        overlap = len(predicted & expected) / len(predicted | expected) if predicted or expected else 1.
        metrics.add("proposal_jaccard", torch.tensor(overlap))
        if expected:
            metrics.add("proposal_nonempty_exact_set_accuracy", torch.tensor(predicted == expected))
            metrics.add("proposal_selected_order_recall", torch.tensor(len(predicted & expected) / len(expected)))
            completed = row["completed"]
            metrics.add("teacher_completion_rate", torch.tensor(completed))
            metrics.add("teacher_portfolio_completion_rate", torch.tensor(all(completed)))
            for j, success in zip(row["selected"], completed, strict=True):
                name = ORDER_NAMES[candidates[j][0]]
                metrics.add(f"teacher_{name}_completion_rate", torch.tensor(success))
                metrics.add(f"proposal_{name}_recall", torch.tensor(j in predicted))


@torch.inference_mode()
def validate(model, row_stream, batch, sample_moves, binary, device, seed):
    model.eval()
    metrics = Metrics()
    tally = Counter()
    rng = random.Random(seed)
    while rows := list(islice(row_stream, batch)):
        samples = list(move_samples(rows, sample_moves, rng))
        encoded = forward_batch(model, rows, samples, device)
        logits, counts = model.propose(encoded.root_h, encoded.root_z, encoded.candidates, encoded.valid)
        proposal_metrics(metrics, rows, logits, counts)
        actor_target = encoded.pre[1].index_select(0, encoded.move_rows)
        logits, legal, labels = policy_scores(
            model, encoded.move_h, encoded.move_z, encoded.move_orders, encoded.move_active,
            actor_target, samples, device)
        selected = logits.masked_fill(~legal, -torch.inf).argmax(1)
        hit = labels.gather(1, selected[:, None]).flatten()
        end = torch.tensor([sample[2][0] == END_TURN for sample in samples], device=device)
        metrics.add("policy_top1", hit)
        metrics.add("policy_end_turn_top1", hit[end])
        metrics.add("policy_non_end_turn_top1", hit[~end])
        served = torch.tensor([sample[1]["served"] is not None for sample in samples], device=device)
        metrics.add("policy_served_order_top1", hit[served])
        served_technology = torch.tensor([
            move["served"] is not None and rows[owner]["candidates"][rows[owner]["selected"][move["served"]]][0]
            == SAVE_FOR_TECH for owner, move, _, _ in samples
        ], device=device)
        metrics.add("policy_served_spatial_order_top1", hit[served & ~served_technology])
        metrics.add("policy_served_save_for_tech_top1", hit[served_technology])
        tally.update(turns=len(rows), moves=len(samples), end_turn_moves=int(end.sum()))
        for row in rows:
            tally[f"turns_with_{len(row['selected'])}_orders"] += 1
            tally["selected_orders"] += len(row["selected"])
            tally["completed_orders"] += sum(row["completed"])
        core = model.core
        for name, predicted_h, predicted_z, source, frames, indices in transitions(
                rows, samples, encoded, core, device):
            target = unpack_frames(frames, device)
            true_h, true_z, _ = core.encode_packed(target)
            source_h, source_z, _ = core.encode_packed(source)
            raw, economy, _ = core.decode(predicted_h, predicted_z)
            compare(metrics, name, decoded_board(raw, binary), board(target), board(source))
            metrics.add(f"{name}_persistence_mae", (board(source) - board(target)).abs())
            metrics.add(f"{name}_latent_mse", (predicted_z - true_z).square())
            metrics.add(f"{name}_persistence_latent_mse", (source_z - true_z).square())
            metrics.add(f"{name}_map_latent_mse", (predicted_h - true_h).square())
            metrics.add(f"{name}_persistence_map_latent_mse", (source_h - true_h).square())
            true_economy = decoder_target(target)[1]
            scale = economy.new_tensor((30., 20., 10., 20.))
            metrics.add(f"{name}_economy_mae", ((economy - true_economy) * scale).abs())
            metrics.add(f"{name}_persistence_economy_mae",
                        ((decoder_target(source)[1] - true_economy) * scale).abs())
            if name != "fast":
                result = torch.tensor([rows[i]["result"] for i in indices], device=device)
                metrics.add(f"{name}_exact_value_mse", (core.value(true_z).tanh().flatten() - result).square())
                metrics.add(f"{name}_predicted_value_mse",
                            (core.value(predicted_z).tanh().flatten() - result).square())
            tally[f"{name}_targets"] += len(frames)
    return {"counts": dict(tally), **metrics.mean()}


def train(args):
    started = time.monotonic()
    teacher_paths, self_paths, validation_paths, training, held_out = partitions(args)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model, arm, horizon, earlier_training = initialize(args, device)
    if earlier_training & held_out:
        raise ValueError(f"initial checkpoint already trained on validation seeds: {sorted(earlier_training & held_out)}")
    if args.policy_heads_only:
        model.eval().requires_grad_(False)
        model.core.proposer.requires_grad_(True)
        model.core.actor.requires_grad_(True)
        ema = None
    else:
        model.train()
        ema = copy.deepcopy(model).eval().requires_grad_(False)
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    teacher = sample_turns(teacher_paths, random.Random(args.seed + 1))
    self_play = (sample_turns(self_paths, random.Random(args.seed + 2), credit=args.self_play_credit)
                 if self_paths else None)
    moves_rng = random.Random(args.seed + 3)
    binary = binary_mask(device)
    tally = Counter()
    print(json.dumps({"teacher_games": len(teacher_paths), "self_play_games": len(self_paths),
                      "validation_games": len(validation_paths), "device": str(device)}), flush=True)

    for step in range(1, args.max_updates + 1):
        n_teacher = args.batch if self_play is None else (args.batch + step % 2) // 2
        rows = [next(teacher) for _ in range(n_teacher)]
        if self_play is not None:
            rows.extend(next(self_play) for _ in range(args.batch - n_teacher))
        samples = list(move_samples(rows, args.moves_per_turn, moves_rng))
        losses = fit_batch(model, ema, rows, n_teacher, samples, binary, device,
                           self_play_credit=args.self_play_credit)
        loss = sum(losses.values())
        cost = checked_loss_value(loss, step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 3., error_if_nonfinite=True)
        optimizer.step()
        if ema is not None:
            update_ema(ema, model, decay=.95)
        tally.update(teacher_turns=n_teacher, self_play_turns=len(rows) - n_teacher,
                     teacher_moves=sum(owner < n_teacher for owner, _, _, _ in samples),
                     self_play_moves=sum(owner >= n_teacher for owner, _, _, _ in samples))
        if args.self_play_credit:
            for row in rows[n_teacher:]:
                for idx in row["self_play_goal_credit"]:
                    kind = ORDER_NAMES[row["candidates"][idx][0]]
                    tally.update(self_play_goal_labels=1)
                    tally[f"self_play_goal_{kind}"] += 1
            for owner, move, code, _ in samples:
                if owner >= n_teacher and move["self_play_credit"]:
                    tally.update(self_play_actor_labels=1)
                    if code[0] == END_TURN:
                        tally.update(self_play_credited_saving_passes=1)
        if step == 1 or step % 20 == 0 or step == args.max_updates:
            print(json.dumps({"update": step, "loss": cost,
                              "components": {key: float(value.detach()) for key, value in losses.items()},
                              "seconds": time.monotonic() - started}), flush=True)

    if args.self_play_credit and not (tally["self_play_goal_labels"] and tally["self_play_actor_labels"]):
        raise ValueError("the sampled self-play data supplied no goal or no actor credit")
    validation = validate(model, validation_turns(validation_paths, args.validation_turns, random.Random(args.seed)),
                          args.batch, args.moves_per_turn, binary, device, args.seed)
    refresh = None
    if self_paths:
        refresh = ("Frozen world model and order count. Teacher examples train the proposal and actor heads."
                   if args.policy_heads_only
                   else "Half teacher rehearsal. Both sources train exact dynamics and WDL value separately from imitation.")
        if args.self_play_credit:
            refresh += " Witnessed self-play successes add positive proposal and legal-action labels."
    report = {
        "schema": CHECKPOINT_SCHEMA, "arm": arm, "horizon": horizon, "device": str(device),
        "seed": args.seed, "batch": args.batch, "updates": args.max_updates, "resume": args.resume,
        "teacher_data": args.teacher_data, "self_play_data": args.self_play_data,
        "train_seeds": sorted(training | earlier_training), "validation_seeds": sorted(held_out),
        "imitation": "Strategist multi-label order/count and legal move targets on teacher traces",
        "refresh": refresh,
        "policy_heads_only": args.policy_heads_only,
        "self_play_credit_weight": SELF_PLAY_CREDIT_WEIGHT if args.self_play_credit else 0,
        "sample_counts": dict(tally), "validation": validation, "seconds": time.monotonic() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    core = model.core
    saved = {
        "schema": CHECKPOINT_SCHEMA, "arm": arm, "horizon": horizon, "latent": core.latent,
        "input_schema": INPUT_SCHEMA if isinstance(core, StructuredGraphPilot) else None,
        "state": model.cpu().state_dict(), "train_seeds": report["train_seeds"],
        "validation_seeds": report["validation_seeds"], "updates": args.max_updates,
    }
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as pending:
        temporary = Path(pending.name)
    try:
        torch.save(saved, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checkpoint": str(output), "validation": validation}), flush=True)


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cli = commands.add_parser("train")
    cli.add_argument("--teacher-data", required=True)
    cli.add_argument("--self-play-data")
    cli.add_argument("--self-play-credit", action="store_true",
                     help="supervise order and action choices from exact self-play successes")
    cli.add_argument("--policy-heads-only", action="store_true",
                     help="freeze the world model and order count during the refresh")
    cli.add_argument("--validation-data")
    cli.add_argument("--resume")
    cli.add_argument("--output", required=True, help="portfolio checkpoint path ending in .pt")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--arm", default="units256", choices=ARMS)
    cli.add_argument("--max-updates", type=positive_int, default=120)
    cli.add_argument("--batch", type=positive_int, default=4)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--moves-per-turn", type=positive_int, default=3)
    cli.add_argument("--validation-turns", type=positive_int, default=96)
    cli.add_argument("--threads", type=positive_int, default=2)
    cli.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    if Path(args.output).suffix != ".pt":
        cli.error("--output must end in .pt")
    if args.self_play_credit and not args.self_play_data:
        cli.error("--self-play-credit requires --self-play-data")
    if args.policy_heads_only and not args.resume:
        cli.error("--policy-heads-only requires --resume")
    train(args)


if __name__ == "__main__":
    main()
