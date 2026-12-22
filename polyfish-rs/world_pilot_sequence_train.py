"""Train the sequence generator, matched autoregressive control, or energy refiner."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from world_pilot_actor_search import END_TURN, require_device
from world_pilot_graph_eval import load
from world_pilot_sequence_ar_control import ARControl
from world_pilot_sequence_autoregressive import AutoregressiveSequence, initialize_autoregressive, teacher_tokens
from world_pilot_sequence_data import SENTINEL, SOURCES, Sequences, sha256
from world_pilot_sequence_model import (
    END, PAD, SequenceGenerator, SequenceRefiner, canonicalize, load_sequence_checkpoint,
    save_sequence_checkpoint,
)


def weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1)


def goal_reached(kind, progress):
    return torch.where(kind == 1, progress >= 2, progress >= 0)


def slot_mask(target, root, ar):
    active = target != PAD
    if ar:
        return active
    # The runtime already pads after an explicit EndTurn.
    return torch.cat((root[:, :1] != END_TURN, active[:, :-1] & (target[:, :-1] != END)), dim=1)


def goal_weight(batch):
    kind = batch.goal[:, 0]
    reached = goal_reached(kind, batch.end).float()
    improved = (batch.end - batch.start).clamp(0, 4).float().div(4)
    return 1 + 0.5 * reached + 0.5 * improved + 0.25 * (batch.kind == 0)


def sequence_loss(logits, batch, ar=False):
    mask = slot_mask(batch.target, batch.root, ar)
    supervision = goal_weight(batch)[:, None] * mask
    prediction = F.cross_entropy(logits.transpose(1, 2), batch.target, reduction="none")
    action = weighted_mean(prediction, supervision)
    allowed = logits.gather(-1, batch.legal.clamp_max(PAD)).masked_fill(batch.legal == SENTINEL, -1e4)
    legal_cost = logits.logsumexp(-1) - allowed.logsumexp(-1)
    legality = weighted_mean(legal_cost, mask)
    return action, legality


def synthetic_draft(batch, root_ids, iteration):
    """Corrupt one exact prefix with a separately labelled legal or illegal edit."""
    target, legal = batch.target, batch.legal
    rows = torch.arange(len(target), device=target.device)
    length = (target != PAD).sum(1)
    slot = torch.floor(torch.rand(len(target), device=target.device) * length).long()
    original = target[rows, slot]
    exact = legal[rows, slot]
    swapped = target[rows, (slot + 1).clamp_max(target.shape[1] - 1)]
    prior = torch.where(slot > 0, target[rows, (slot - 1).clamp_min(0)], root_ids)
    rival = torch.roll(target, shifts=1, dims=0)[rows, slot]
    sources = (prior, swapped, rival, torch.randint(END, (len(target),), device=target.device),
               torch.full_like(original, END))
    replace = sources[iteration % len(sources)]
    illegal = ~(exact == replace[:, None]).any(1)
    premature = (replace == END) & (slot + 1 < length) & ~illegal
    changed = (length > 0) & (replace < PAD) & (replace != original) & (illegal | premature)
    changed &= torch.rand(len(target), device=target.device) > 0.20
    draft = target.clone()
    draft[rows, slot] = torch.where(changed, replace, original)
    draft = canonicalize(draft, batch.root)
    return draft, changed & illegal


def metrics(logits, batch, mask):
    chosen = canonicalize(logits.argmax(-1), batch.root)
    legal = (batch.legal == chosen[..., None]).any(-1)
    count = mask.sum()
    return torch.stack((
        (chosen.eq(batch.target) & mask).sum(), (legal & mask).sum(), count,
        ((chosen == PAD) & (batch.target != PAD)).sum(), (batch.target != PAD).sum(),
    )).detach()


def continuation_cost(logits, batch):
    target_score = logits.gather(-1, batch.target[..., None]).squeeze(-1)
    draft_score = logits.gather(-1, batch.draft[..., None]).squeeze(-1)
    slots = torch.arange(1, 1 + batch.target.shape[1], device=logits.device)
    draft_score = draft_score.masked_fill(batch.invalid[:, None] != slots, -1e4)
    competing = torch.maximum(logits[..., END:PAD + 1].amax(-1), draft_score)
    return weighted_mean(F.relu(1 + competing - target_score), batch.target < END)


def correction_cost(logits, batch):
    """Prefer the committed move to the rejected code at its verified prefix."""
    slot = (batch.invalid - 1).clamp(0, batch.target.shape[1] - 1)
    rows = torch.arange(len(slot), device=slot.device)
    committed = batch.target[rows, slot]
    rejected = batch.draft[rows, slot]
    legal = batch.legal[rows, slot]
    valid = ((batch.kind == SOURCES.index("model_repair")) & (batch.invalid > 0)
             & (batch.invalid <= batch.target.shape[1]) & (committed < END) & (rejected < END)
             & (legal == committed[:, None]).any(-1) & ~(legal == rejected[:, None]).any(-1))
    slot_logits = logits[rows, slot]
    return weighted_mean(F.softplus(slot_logits[rows, rejected] - slot_logits[rows, committed]), valid)


def incompatibility_cost(logits, batch, root_ids):
    """Rank each verified action above unavailable repeats in its exact teacher prefix."""
    prior = torch.cat((root_ids[:, None], batch.target[:, :-1]), dim=1)
    slots = torch.arange(prior.shape[1], device=logits.device)
    earlier = slots[:, None] >= slots[None, :]
    active = canonicalize(batch.target, batch.root) < END
    # A code can legally repeat in a turn. Only the exact prefix supplies a negative label.
    available = (prior[:, None, :, None] == batch.legal[:, :, None]).any(-1)
    incompatible = earlier & active[..., None] & (prior[:, None] < END) & ~available
    prior_scores = logits.gather(-1, prior[:, None].expand(-1, prior.shape[1], -1))
    target_scores = logits.gather(-1, batch.target[..., None])
    gap = (prior_scores - target_scores).masked_fill(~incompatible, -torch.inf).amax(-1)
    return weighted_mean(F.softplus(gap), incompatible.any(-1))


def sequence_stop_targets(batch):
    # The first PAD requests a replan. Subsequent padding is outside the loss.
    return replace(batch, target=batch.target.masked_fill(batch.target == END, PAD),
                   legal=batch.legal.masked_fill(batch.legal == END, PAD),
                   draft=batch.draft.masked_fill(batch.draft == END, PAD))


def lookup_root_ids(root, lookup):
    codes = ((root[:, 0] * 122 + root[:, 1]) * 122 + root[:, 2]) * 193 + root[:, 3]
    slot = torch.searchsorted(lookup[0], codes).clamp_max(PAD - 1)
    return torch.where(lookup[0][slot] == codes, lookup[1][slot], PAD)


def run_batch(model, batch, step, root_lookup, continuation_weight=0, stop_sequences=False,
              incompatibility_weight=0, correction_weight=0):
    if stop_sequences:
        batch = sequence_stop_targets(batch)
    inputs = batch.h, batch.z, batch.goal, batch.root
    kind = model.kind
    margin = batch.h.new_zeros(())
    if kind == "refiner":
        root_ids = lookup_root_ids(batch.root, root_lookup)
        draft, invalid = synthetic_draft(batch, root_ids, step)
        natural = batch.kind == SOURCES.index("model_repair")
        draft = torch.where(natural[:, None], batch.draft, draft)
        invalid = torch.where(natural, batch.invalid >= 0, invalid)
        logits, energy = model(*inputs, draft)
        _, valid_energy = model(*inputs, batch.target)
        margin = weighted_mean(F.relu(1 + valid_energy - energy), invalid)
        action, legality = sequence_loss(logits, batch)
        loss = action + 0.5 * legality + 0.5 * margin
    elif kind == "ar_control":
        logits, availability = model(*inputs, batch.target, batch.legal)
        action, legality = sequence_loss(logits, batch, ar=True)
        loss = action + 0.5 * legality + 0.5 * availability
    else:
        if kind == "autoregressive":
            logits = model(*inputs, teacher_tokens(batch.target, batch.root))
        else:
            logits = model(*inputs)
            if stop_sequences:
                excluded = torch.arange(logits.shape[-1], device=logits.device) == END
                logits = logits.masked_fill(excluded, -1e4)
        action, legality = sequence_loss(logits, batch)
        loss = action + 0.5 * legality
    continuation = continuation_cost(logits, batch) if continuation_weight else logits.new_zeros(())
    incompatibility = (incompatibility_cost(logits, batch, lookup_root_ids(batch.root, root_lookup))
                       if incompatibility_weight else logits.new_zeros(()))
    correction = correction_cost(logits, batch) if correction_weight else logits.new_zeros(())
    loss = (loss + continuation_weight * continuation + incompatibility_weight * incompatibility
            + correction_weight * correction)
    info = torch.stack((loss, action, legality, margin, continuation, incompatibility, correction)).detach()
    return loss, info, metrics(logits, batch, slot_mask(batch.target, batch.root, kind == "ar_control"))


def summarize(losses, counts):
    loss, action, legal, energy, continuation, incompatibility, correction = losses.mean(dim=0).tolist()
    hit, legal_hit, n, early_pad, nonpad = counts.sum(dim=0).tolist()
    return {"loss": loss, "action_loss": action, "legality_loss": legal, "energy_margin": energy,
            "continuation_margin": continuation, "incompatibility_loss": incompatibility,
            "correction_loss": correction,
            "exact_action_rate": hit / max(n, 1), "legal_action_rate": legal_hit / max(n, 1),
            "missed_action_rate": early_pad / max(nonpad, 1)}


@torch.inference_mode()
def evaluate(model, corpus, rows, batch_size, device, root_lookup, continuation_weight, stop_sequences=False,
             incompatibility_weight=0):
    model.eval()
    losses, counts = [], []
    for step, ids in enumerate(rows.split(batch_size)):
        _, loss, count = run_batch(model, corpus.batch(ids, device), step, root_lookup,
                                   continuation_weight, stop_sequences, incompatibility_weight)
        losses.append(loss)
        counts.append(count)
    model.train()
    return summarize(torch.stack(losses), torch.stack(counts))


def export(model, output, backbone_digest, generator_digest):
    if model.kind == "ar_control":
        model.save(output, backbone_digest)
    else:
        save_sequence_checkpoint(model, output, backbone_digest, generator_digest)


def coherent_rows(dataset):
    """Keep one goal-directed teacher per exact board and first action."""
    d = dataset.data
    family, src, dest, option = d["root"].numpy().astype(np.int64).T
    root_key = (((d["decision"].numpy().astype(np.int64) * 12 + family) * 122 + src)
                * 122 + dest) * 193 + option
    target = d["target"].numpy()
    length = ((target != PAD) & (target != END)).sum(axis=1)
    source_order = np.array([0, 1, 3, 2, 1], dtype=np.int16)[d["kind"].numpy()]
    path_key = np.lexsort((source_order, -length, -d["end"].numpy(), root_key))
    _, first = np.unique(root_key[path_key], return_index=True)
    return torch.from_numpy(path_key[first])


def shuffled(rows, rng, size):
    return rows[torch.randperm(len(rows), generator=rng)].split(size)


def budgeted_teacher_rows(dataset, budget_path, data_seed):
    raw = budget_path.read_bytes()
    budget = json.loads(raw)
    counts = budget.get("counts") if isinstance(budget, dict) else None
    seeds = dataset.manifest["seeds"]
    if not isinstance(counts, dict) or counts.keys() != {str(seed) for seed in seeds}:
        raise ValueError("teacher map budget keys must match the training split's decimal seeds")
    rng = torch.Generator().manual_seed(data_seed + 3)
    rows = []
    for seed in seeds:
        indices = torch.from_numpy(np.flatnonzero(dataset.seed_by_path == seed))
        available = len(indices)
        count = counts[str(seed)]
        if type(count) is not int or not 0 <= count <= available:
            raise ValueError(f"teacher map budget for seed {seed} must be an integer from 0 to {available}")
        if count:
            rows.append(indices[torch.randperm(available, generator=rng)[:count]])
    return (torch.cat(rows) if rows else torch.empty(0, dtype=torch.long),
            hashlib.sha256(raw).hexdigest())


def fit(args):
    require_device(args.device)
    torch.set_num_threads(4)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    backbone, _ = load(args.checkpoint, args.device)
    backbone_digest = sha256(args.checkpoint)
    backbone.requires_grad_(False)
    split = json.loads(args.split.read_text())
    if set(split["train"]) & (set(split["validation"]) | set(split["test"])):
        raise ValueError("training maps overlap evaluation maps")
    train = Sequences(args.features / "train", backbone_digest, split["train"])
    dev = Sequences(args.features / "validation", backbone_digest, split["validation"])
    extra_features = args.natural_features or args.teacher_features
    extra = None if extra_features is None else Sequences(
        extra_features / "train", backbone_digest, split["train"])
    data_seed = args.seed if args.data_seed is None else args.data_seed
    rng = torch.Generator().manual_seed(data_seed)
    dev_rng = torch.Generator().manual_seed(args.seed + 1)
    validation_rows = torch.randperm(len(dev), generator=dev_rng)[:args.validation_rows]
    generator_digest = ""
    if args.arm == "ar_control":
        model = ARControl(backbone, args.proposal, backbone_digest)
    elif args.arm == "autoregressive":
        model = AutoregressiveSequence() if args.init is None else initialize_autoregressive(
            args.init, backbone_digest)
    elif args.arm == "generator":
        model = SequenceGenerator() if args.init is None else load_sequence_checkpoint(
            args.init, backbone_digest=backbone_digest)
    else:
        generator_digest = sha256(args.generator)
        if args.init is None:
            model = SequenceRefiner()
            generator = load_sequence_checkpoint(args.generator.with_suffix(".pt"), backbone_digest=backbone_digest)
            missing, extra = model.load_state_dict(generator.state_dict(), strict=False)
            if set(missing) != {"draft.weight", "energy.weight", "energy.bias"} or extra:
                raise ValueError("the refiner and generator base architectures differ")
            torch.nn.init.normal_(model.draft.weight, std=0.05)
        else:
            model = load_sequence_checkpoint(args.init, backbone_digest=backbone_digest,
                                             generator_digest=generator_digest)
    if model.kind != args.arm:
        raise ValueError("initial checkpoint does not match the requested training arm")
    model.to(args.device).train()
    root_lookup = None
    if args.arm == "refiner" or args.incompatibility_weight:
        codes = model.codes
        folded = ((codes[:, 0] * 122 + codes[:, 1]) * 122 + codes[:, 2]) * 193 + codes[:, 3]
        root_lookup = folded.sort()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    report = {"arm": args.arm, "configuration": {key: str(value) if isinstance(value, Path) else value
               for key, value in vars(args).items()}, "backbone_sha256": backbone_digest,
              "generator_sha256": generator_digest, "parameters": sum(p.numel() for p in model.parameters()),
              "initial_checkpoint_sha256": sha256(args.init) if args.init is not None else None,
              "train_paths": len(train),
              "natural_paths": len(extra) if args.natural_features is not None else 0,
              "teacher_paths": len(extra) if args.teacher_features is not None else 0,
              "validation_paths": len(dev), "selection": "validation loss",
              "history": []}
    args.output.mkdir(parents=True, exist_ok=True)
    losses, counts = [], []
    train_rows = coherent_rows(train) if args.coherent_teachers else torch.arange(len(train))
    train_schedule = shuffled(train_rows, rng, args.batch)
    report["eligible_train_paths"] = len(train_rows)
    cursor = 0
    extra_rng = torch.Generator().manual_seed(data_seed + 2)
    extra_cursor = 0
    if extra is not None:
        if args.teacher_map_budget is not None:
            extra_rows, report["teacher_map_budget_sha256"] = budgeted_teacher_rows(
                extra, args.teacher_map_budget, data_seed)
        else:
            extra_rows = (torch.where(extra.data["invalid"] >= 0)[0] if args.failed_drafts_only
                          else torch.arange(len(extra)))
        if args.stop_sequences and args.natural_features is not None:
            failure = extra.data["invalid"][extra_rows].long()
            slot = (failure - 1).clamp(0, extra.data["draft"].shape[1] - 1)
            fault = extra.data["draft"][extra_rows, slot]
            extra_rows = extra_rows[(failure < 0) | (fault != END)]
        if not len(extra_rows):
            raise ValueError("no eligible examples in the additional corpus")
        extra_schedule = shuffled(extra_rows, extra_rng, args.batch)
        report["eligible_teacher_paths" if args.teacher_features is not None else "eligible_natural_paths"] = len(extra_rows)
    best = float("inf")
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        if extra is not None and step % args.draft_every == 0:
            if extra_cursor == len(extra_schedule):
                extra_schedule = shuffled(extra_rows, extra_rng, args.batch)
                extra_cursor = 0
            batch = extra.batch(extra_schedule[extra_cursor], args.device)
            extra_cursor += 1
        else:
            if cursor == len(train_schedule):
                train_schedule = shuffled(train_rows, rng, args.batch)
                cursor = 0
            batch = train.batch(train_schedule[cursor], args.device)
            cursor += 1
        optimizer.zero_grad(set_to_none=True)
        loss, parts, count = run_batch(model, batch, step, root_lookup,
                                       args.continuation_margin, args.stop_sequences, args.incompatibility_weight,
                                       args.correction_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        losses.append(parts)
        counts.append(count)
        if step % args.eval_every == 0 or step == args.steps:
            fit_stats = summarize(torch.stack(losses), torch.stack(counts))
            dev_stats = evaluate(model, dev, validation_rows, args.batch, args.device, root_lookup,
                                 args.continuation_margin, args.stop_sequences, args.incompatibility_weight)
            if not all(torch.isfinite(torch.tensor(list(dev_stats.values())))):
                raise RuntimeError("validation became non-finite")
            result = {"step": step, "seconds": time.monotonic() - started,
                      "training": fit_stats, "validation": dev_stats}
            report["history"].append(result)
            if args.checkpoint_snapshots:
                export(model, args.output / "snapshots" / f"step_{step:05}", backbone_digest, generator_digest)
            if dev_stats["loss"] < best:
                best = dev_stats["loss"]
                report["selected_step"] = step
                export(model, args.output, backbone_digest, generator_digest)
            (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(result), flush=True)
            losses.clear()
            counts.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("generator", "autoregressive", "ar_control", "refiner"), required=True)
    for name in ("checkpoint", "features", "split", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--validation-rows", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=19281)
    parser.add_argument("--data-seed", type=int, help="shuffle training rows independently of the validation split")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--proposal", type=Path)
    parser.add_argument("--generator", type=Path, help="frozen generator SafeTensors")
    parser.add_argument("--init", type=Path, help="start from this sequence model checkpoint")
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--natural-features", type=Path, help="mix exact repairs of model-generated drafts")
    extra.add_argument("--teacher-features", type=Path, help="mix contiguous teacher demonstrations")
    parser.add_argument("--teacher-map-budget", type=Path, help="JSON counts of eligible teacher rows per training map")
    parser.add_argument("--failed-drafts-only", action="store_true", help="sample only draft rows with a verified error")
    parser.add_argument("--coherent-teachers", action="store_true", help="choose the best coherent path for each root move")
    parser.add_argument("--draft-every", type=int, default=2, help="frequency of batches from the additional corpus")
    parser.add_argument("--continuation-margin", type=float, default=0.,
                        help="penalize stopping or repeating an audited invalid draft move over a verified move")
    parser.add_argument("--incompatibility-weight", type=float, default=0.,
                        help="penalize repeated codes unavailable at the verified teacher prefix")
    parser.add_argument("--correction-weight", type=float, default=0.,
                        help="rank each verified replacement above the rejected illegal proposal")
    parser.add_argument("--stop-sequences", action="store_true",
                        help="train the generator to stop its sequence in place of a follow-up EndTurn")
    parser.add_argument("--checkpoint-snapshots", action="store_true", help="keep evaluation-step checkpoints")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_every, args.validation_rows, args.draft_every) < 1:
        parser.error("steps, batch, evaluation interval and validation size must be positive")
    if args.continuation_margin < 0:
        parser.error("continuation margin weight must be nonnegative")
    if not math.isfinite(args.incompatibility_weight) or args.incompatibility_weight < 0:
        parser.error("incompatibility weight must be finite and nonnegative")
    if args.incompatibility_weight and args.arm != "generator":
        parser.error("--incompatibility-weight applies only to the generator")
    if not math.isfinite(args.correction_weight) or args.correction_weight < 0:
        parser.error("--correction-weight must be finite and nonnegative")
    if args.correction_weight and (args.arm != "generator" or args.natural_features is None):
        parser.error("--correction-weight requires a generator and --natural-features")
    if args.arm == "ar_control" and args.proposal is None:
        parser.error("matched autoregressive training requires --proposal")
    if args.arm == "ar_control" and args.init is not None:
        parser.error("use --proposal to initialize the autoregressive control")
    if args.arm == "refiner" and args.generator is None:
        parser.error("refiner training requires --generator")
    if args.stop_sequences and args.arm not in ("generator", "autoregressive"):
        parser.error("explicit sequence stopping applies only to the sequence generators")
    if args.arm == "autoregressive" and not args.stop_sequences:
        parser.error("the autoregressive generator requires --stop-sequences")
    if args.teacher_features is not None and (args.arm not in ("generator", "autoregressive")
                                             or args.failed_drafts_only):
        parser.error("teacher examples apply to the sequence generators without draft-error filtering")
    if args.teacher_map_budget is not None and args.teacher_features is None:
        parser.error("--teacher-map-budget requires --teacher-features")
    fit(args)


if __name__ == "__main__":
    main()
