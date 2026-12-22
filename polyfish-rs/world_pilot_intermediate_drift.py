"""Compare starting, exact and predicted pre-action representations of the same draft prefixes."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_actor_search import require_device
from world_pilot_graph_eval import load
from world_pilot_intermediate_data import ARMS, PARTS, SCHEMA, States, prepare
from world_pilot_latent_proposals import candidate_table
from world_pilot_sequence_data import sha256
from world_pilot_sequence_model import FOLLOWUPS
from world_pilot_staged_sequence import ACTION_INPUT_PARAMETERS, load_staged


ROOT_ACTION_PARAMETERS = {
    "move_type.weight", "move_source.weight", "move_dest.weight", "move_option.weight",
    "root.weight", "root.bias",
}


class Scores(NamedTuple):
    local: np.ndarray
    gap: np.ndarray
    legal_alternative_local: np.ndarray


def score_queries(model, batch):
    h, z, goal, root, draft, depth, illegal, replacement = batch
    target = depth - 1
    matched = torch.where(replacement >= 0)[0]
    alternatives = draft[matched].scatter(1, target[matched, None], replacement[matched, None])
    arguments = [torch.cat((value, value[matched])) for value in (h, z, goal, root)]
    local, energy = model(*arguments, torch.cat((draft, alternatives)))
    target = torch.cat((target, target[matched]))
    local = local.gather(1, target[:, None]).squeeze(1)
    k = len(draft)
    gap = energy[matched] - energy[k:]
    return local[:k], illegal, matched, local[k:], gap


def training_loss(model, batch):
    local, illegal, matched, repaired, gap = score_queries(model, batch)
    legality = F.binary_cross_entropy_with_logits(local, illegal.to(local.dtype))
    margin = (F.softplus(1 - gap).sum() + 0.5 * F.softplus(repaired).sum()) / max(len(matched), 1)
    return legality + margin


def balanced_batches(data, batch, steps, seed):
    rng = torch.Generator().manual_seed(seed)
    faulty = torch.where(data.metadata["illegal"])[0]
    legal = torch.where(~data.metadata["illegal"])[0]
    if not len(faulty) or not len(legal) or not (data.metadata["replacement"] >= 0).any():
        raise ValueError("the training split needs legal and illegal candidates with matched repairs")
    half = batch // 2
    for _ in range(steps):
        hard = faulty[torch.randint(len(faulty), (half,), generator=rng)]
        valid = legal[torch.randint(len(legal), (batch - half,), generator=rng)]
        yield torch.cat((hard, valid))


@torch.inference_mode()
def infer(model, data, arm, device, batch):
    model.eval()
    errors = torch.empty(len(data), dtype=torch.float32)
    gaps = torch.full((len(data),), torch.nan)
    legal_alternative = torch.full_like(gaps, torch.nan)
    for indices in torch.arange(len(data)).split(batch):
        local, _, matched, repaired, gap = score_queries(model, data.batch(indices, arm, device))
        errors[indices] = local.cpu()
        paired = indices[matched.cpu()]
        gaps[paired] = gap.cpu()
        legal_alternative[paired] = repaired.cpu()
    paired = data.metadata["replacement"] >= 0
    if not all(torch.isfinite(scores).all() for scores in (errors, gaps[paired], legal_alternative[paired])):
        raise RuntimeError(f"{arm} produced a non-finite score")
    return Scores(errors.numpy(), gaps.numpy(), legal_alternative.numpy())


def validation_threshold(logits, labels):
    order = np.argsort(logits)[::-1]
    scores, labels = logits[order], labels[order]
    if not labels.any() or labels.all():
        raise ValueError("validation threshold requires legal and illegal actions")
    recall = np.cumsum(labels) / labels.sum()
    false_alarm = np.cumsum(~labels) / (~labels).sum()
    boundaries = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    best = boundaries[np.argmax((recall - false_alarm)[boundaries])]
    return float(scores[best])


def conditional_mean(values, eligible):
    return float(values[eligible].mean()) if eligible.any() else None


def episode_scores(data, local, threshold):
    queries = data.episodes.numpy()
    observed = queries >= 0
    masked_local = np.where(observed, local[queries], -np.inf)
    top = masked_local.argmax(axis=1) + 1
    first = np.where(masked_local >= threshold, np.arange(1, FOLLOWUPS + 1), FOLLOWUPS + 1).min(axis=1)
    return top, first, data.seed_ids[queries[:, 0]]


def summarize(data, scores, threshold):
    local, gap, _ = scores
    top, first, _ = episode_scores(data, local, threshold)
    fault = data.fault.numpy()
    depth = data.metadata["depth"].numpy()
    legal = ~data.metadata["illegal"].numpy()
    paired = data.metadata["replacement"].numpy() >= 0
    repeat = repeated_target(data)
    repeated_error = repeat[data.episodes.numpy()[np.arange(len(fault)), np.maximum(fault - 1, 0)]]
    alarm = local >= threshold
    layers = {}
    for i in range(0, FOLLOWUPS + 1):
        position = (depth == i) if i else np.ones(len(depth), dtype=bool)
        errors = (fault == i) if i else fault > 0
        covered = position & paired
        by_depth = {
            "queries": int(position.sum()), "error_episodes": int(errors.sum()),
            "paired": int(covered.sum()), "pair_rank": conditional_mean(gap > 0, covered),
            "pair_rank_non_repeat": conditional_mean(gap > 0, covered & ~repeat),
            "paired_non_repeat": int((covered & ~repeat).sum()),
            "non_repeat_error_episodes": int((errors & ~repeated_error).sum()),
            "energy_margin_mean": conditional_mean(gap, covered),
            "first_error_top1": conditional_mean(top == fault, errors),
            "first_error_top1_non_repeat": conditional_mean(top == fault, errors & ~repeated_error),
            "first_error_first_alarm": conditional_mean(first == fault, errors),
            "early_alarm_on_error": conditional_mean(first < fault, errors),
            "error_recall": conditional_mean(alarm, position & ~legal),
            "legal_false_alarm": conditional_mean(alarm, position & legal),
        }
        layers[str(i) if i else "all"] = by_depth
    layers["all"]["depth_balanced_top1_without_depth_1"] = average_depths(layers, "first_error_top1")
    layers["all"]["depth_balanced_first_alarm_without_depth_1"] = average_depths(
        layers, "first_error_first_alarm")
    layers["all"]["never_alarm_on_complete_valid"] = conditional_mean(
        first == FOLLOWUPS + 1, data.complete_valid.numpy())
    return {"threshold_from_validation": threshold, "by_detection_depth": layers,
            "oracle_pair_one_slot": oracle_pair_edits(data, scores, threshold)}


def oracle_pair_edits(data, scores, threshold):
    """Offer the same logged legal and illegal candidates, once with each as incumbent."""
    fault = data.fault.numpy()
    broken = fault > 0
    indices = data.episodes.numpy()
    at_fault = indices[np.arange(len(indices)), np.maximum(fault - 1, 0)]
    earlier = np.arange(1, FOLLOWUPS + 1) < fault[:, None]
    alarm_before_fault = ((scores.local[indices] >= threshold) & earlier).any(axis=1)
    gap = scores.gap[at_fault]
    offered = broken & np.isfinite(gap)
    fix_candidate = offered & ~alarm_before_fault & (scores.local[at_fault] >= threshold)
    break_candidate = offered & ~alarm_before_fault & (scores.legal_alternative_local[at_fault] >= threshold)
    fixed = fix_candidate & (gap > 0)
    broken_by_edit = break_candidate & (gap < 0)
    return {
        "observed_failed_drafts": int(broken.sum()),
        "same_position_oracle_alternative_available": int(offered.sum()),
        "earlier_alarm_without_a_logged_alternative": int((offered & alarm_before_fault).sum()),
        "illegal_incumbent_flagged_at_fault": int(fix_candidate.sum()),
        "selected_exact_legal_alternative": int(fixed.sum()),
        "verified_whole_draft_fixes_at_last_move": int((fixed & data.ends_on_fault.numpy()).sum()),
        "legal_incumbent_flagged_at_matched_slot": int(break_candidate.sum()),
        "selected_exact_illegal_alternative": int(broken_by_edit.sum()),
        "labeled_slots_after_first_error": 0,
    }


def average_depths(layers, key):
    observed = [layers[str(i)][key] for i in range(2, FOLLOWUPS + 1) if layers[str(i)][key] is not None]
    return float(np.mean(observed)) if observed else None


def repeated_target(data):
    draft = data.metadata["draft"].long()
    depth = data.metadata["depth"].long() - 1
    target = draft.gather(1, depth[:, None])
    codes = torch.tensor(candidate_table()[1])
    duplicates = ((draft == target) & (torch.arange(FOLLOWUPS) < depth[:, None])).any(1)
    repeated_root = (codes[target.squeeze(1)] == data.metadata["root"]).all(1)
    return (duplicates | repeated_root).numpy()


def clustered_delta(before, after, seeds, eligibility):
    if not eligibility.any():
        return None
    values = after[eligibility].astype(float) - before[eligibility]
    maps, index = np.unique(seeds[eligibility], return_inverse=True)
    counts = np.bincount(index)
    totals = np.bincount(index, weights=values)
    draws = np.random.default_rng(12817).integers(len(maps), size=(2000, len(maps)))
    estimates = totals[draws].sum(1) / counts[draws].sum(1)
    return {"delta": float(values.mean()), "maps": len(maps),
            "paired_map_interval_95": np.quantile(estimates, [.025, .975]).tolist()}


def compare(data, baseline, candidate, base_threshold, candidate_threshold):
    first, first_alarm, seeds = episode_scores(data, baseline.local, base_threshold)
    second, second_alarm, _ = episode_scores(data, candidate.local, candidate_threshold)
    depth = data.metadata["depth"].numpy()
    fault = data.fault.numpy()
    pairs = data.metadata["replacement"].numpy() >= 0
    groups = {}
    for i in range(0, FOLLOWUPS + 1):
        layer = str(i) if i else "all"
        selected = pairs & (depth == i) if i else pairs
        episodes = fault == i if i else fault > 0
        groups[layer] = {
            "pair_rank": clustered_delta(baseline.gap > 0, candidate.gap > 0, data.seed_ids, selected),
            "first_error_top1": clustered_delta(first == fault, second == fault, seeds, episodes),
            "first_error_first_alarm": clustered_delta(first_alarm == fault, second_alarm == fault, seeds, episodes),
        }
    return groups


def latent_drift(data):
    values = np.zeros((FOLLOWUPS + 1, 5))
    for part in data.parts:
        for layer in range(1, FOLLOWUPS + 1):
            eligible = torch.where(part["depth"] == layer)[0]
            for selected in eligible.split(512):
                if not len(selected):
                    continue
                initial = part["start"][selected].long()
                after = part["exact"][selected].long()
                h, z = part["h"][after].float(), part["z"][after].float()
                errors = []
                for actual, predicted, starting in (
                    (h, part["fast_h"][after], part["h"][initial]),
                    (z, part["fast_z"][after], part["z"][initial]),
                ):
                    errors.extend([(actual - state).square().flatten(1).mean(1).sum().item()
                                   for state in (predicted, starting)])
                values[layer] += [len(selected), *errors]
    return {str(i): dict(zip(("spatial_fast_rmse", "spatial_start_rmse", "global_fast_rmse",
                             "global_start_rmse"), np.sqrt(value[1:] / value[0]).tolist(), strict=True))
            for i, value in enumerate(values) if value[0]}


def fit_arm(args, data, arm, digest, output):
    torch.manual_seed(args.seed)
    model = load_staged(args.scorer, args.device, digest)
    if model.kind != "sequence_scorer":
        raise ValueError("the Stage A checkpoint must contain a fitted scorer")
    frozen = ACTION_INPUT_PARAMETERS[model.action_representation] | ROOT_ACTION_PARAMETERS
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name not in frozen)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    training = data["train"]
    check = data["validation"]
    labels = check.metadata["illegal"].numpy()
    losses, history = [], []
    started = perf_counter()
    model.train()
    for step, indices in enumerate(balanced_batches(training, args.batch, args.steps, args.seed + 1), 1):
        loss = training_loss(model, training.batch(indices, arm, args.device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 5.)
        optimizer.step()
        losses.append(loss.detach())
        if step % args.eval_every == 0 or step == args.steps:
            scores = infer(model, check, arm, args.device, args.batch)
            threshold = validation_threshold(scores.local, labels)
            summary = summarize(check, scores, threshold)
            entry = {"step": step, "train_loss": torch.stack(losses).mean().item(),
                     "seconds": perf_counter() - started, **summary}
            history.append(entry)
            losses.clear()
            print(json.dumps({"arm": arm, "step": step, **summary["by_detection_depth"]["all"]}), flush=True)
            model.train()
    checkpoint = {"schema": SCHEMA, "arm": arm, "backbone_sha256": digest,
                  "action_representation": model.action_representation,
                  "stage_a_scorer_sha256": sha256(args.scorer),
                  "frozen_parameters": sorted(frozen),
                  "state": {key: value.cpu() for key, value in model.state_dict().items()}}
    torch.save(checkpoint, output / f"{arm}.pt")
    return model.eval(), threshold, history


def fit(args, digest):
    manifest_path = args.features / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema"] != SCHEMA or manifest["backbone_sha256"] != digest:
        raise ValueError("pre-action cache used a different frozen backbone")
    data = {part: States(args.features, part, manifest) for part in PARTS}
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": SCHEMA, "backbone_sha256": digest, "stage_a_scorer_sha256": sha256(args.scorer),
        "features_sha256": sha256(manifest_path),
        "optimization": {key: getattr(args, key) for key in ("seed", "steps", "batch", "lr", "eval_every", "device")},
        "counts": {part: inventory(manifest["shards"][part]) for part in PARTS},
        "histories": {}, "test": {},
    }
    scores, thresholds = {}, {}
    for arm in ARMS:
        model, threshold, history = fit_arm(args, data, arm, digest, args.output)
        report["action_representation"] = model.action_representation
        report["histories"][arm] = history
        scores[arm] = infer(model, data["test"], arm, args.device, args.batch)
        thresholds[arm] = threshold
        if arm == "exact":
            scores["exact_head_predicted"] = infer(model, data["test"], "predicted", args.device, args.batch)
            thresholds["exact_head_predicted"] = threshold
        del model
    report["test"] = {arm: summarize(data["test"], score, thresholds[arm]) for arm, score in scores.items()}
    pairs = (("starting", "exact"), ("starting", "predicted"), ("exact", "predicted"), ("exact", "exact_head_predicted"))
    report["test_deltas"] = {
        f"{second}_minus_{first}": compare(data["test"], scores[first], scores[second],
                                         thresholds[first], thresholds[second])
        for first, second in pairs
    }
    report["test_latent_drift"] = latent_drift(data["test"])
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def inventory(shards):
    summary = {"maps": len(shards)}
    for row in shards.values():
        for key, value in row.items():
            if type(value) is int:
                summary[key] = summary.get(key, 0) + value
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    subs = parser.add_subparsers(dest="action", required=True)
    cache = subs.add_parser("prepare")
    cache.add_argument("--corpus", type=Path, required=True)
    cache.add_argument("--output", type=Path, required=True)
    cache.add_argument("--batch", type=int, default=128)
    compare_inputs = subs.add_parser("fit")
    for flag in ("features", "scorer", "output"):
        compare_inputs.add_argument(f"--{flag}", type=Path, required=True)
    compare_inputs.add_argument("--steps", type=int, default=1500)
    compare_inputs.add_argument("--batch", type=int, default=96)
    compare_inputs.add_argument("--eval-every", type=int, default=500)
    compare_inputs.add_argument("--seed", type=int, default=19281)
    compare_inputs.add_argument("--lr", type=float, default=0.00015)
    args = parser.parse_args()
    require_device(args.device)
    torch.set_num_threads(4)
    digest = sha256(args.backbone)
    if args.batch < 2:
        parser.error("batch size must be at least two")
    if args.action == "prepare":
        backbone, _ = load(args.backbone, args.device)
        prepare(args.corpus, args.output, backbone, digest, args.device, args.batch)
    else:
        if min(args.steps, args.eval_every) <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("training budget and learning rate must be positive")
        fit(args, digest)


if __name__ == "__main__":
    main()
