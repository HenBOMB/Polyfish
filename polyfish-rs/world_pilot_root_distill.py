"""Fit a root-only copy of GraphPilot.actor to wider search outcomes."""

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from world_pilot_actor_search import require_device
from world_pilot_common import parse_json
from world_pilot_graph_eval import load
from world_pilot_latent_arena import encode
from world_pilot_sequence_metrics import paired_rate


DATA_SCHEMA = "polyfish-root-distill-v1"
MODEL_SCHEMA = "polyfish-root-ranker-v1"
POOL_CAP = 5
TIE_EPSILON = 1e-6


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def root_candidates(model, boards, goals, device, with_features=True):
    h, z = encode(model, boards, device)
    owner = torch.arange(len(boards), device=device)
    goals_tensor = torch.tensor(goals, device=device)
    target = model.score_plans(h, z, goals_tensor, owner)[:, 3:]
    sizes = [len(row["moves"]) for row in boards]
    moves = torch.tensor([code for row in boards for code in row["moves"]], device=device)
    owners = torch.repeat_interleave(owner, torch.tensor(sizes, device=device), output_size=len(moves))
    features = model.actor_inputs(h, z, goals_tensor, target, moves, owners)
    logits = model.actor(features).flatten().cpu().split(sizes)
    return logits, features.cpu().split(sizes) if with_features else None


def legal_root_rows(moves, exact, logits, features, *, include_unjudged):
    seen = set()
    rows = []
    for index, code in enumerate(map(tuple, moves)):
        if code in seen:
            continue
        seen.add(code)
        progress, value = exact.get(index, (None, None))
        candidate = {"legality_index": len(rows), "actor_logit": float(logits[index]),
                     "teacher_progress": progress, "teacher_score": value}
        if value is not None or include_unjudged:
            candidate["actor_input"] = features[index].tolist()
        rows.append(candidate)
    return rows


@dataclass
class Group:
    group_id: str
    seed: int | None
    panel: str | None
    actor_logits: np.ndarray
    features: np.ndarray
    progress: np.ndarray
    values: np.ndarray
    judged: np.ndarray
    best: np.ndarray
    informative: bool


@dataclass
class Corpus:
    groups: list[Group]
    manifest: dict
    digest: str

    @property
    def seeds(self):
        return {group.seed for group in self.groups if group.seed is not None}

    def provenance(self):
        return {"sha256": self.digest, "manifest": self.manifest,
                "seeds": sorted(self.seeds), "groups": len(self.groups),
                "groups_with_seed": sum(group.seed is not None for group in self.groups)}


def best_at_endpoint(indices, progress, values):
    if not len(indices):
        return indices
    top_progress = indices[progress[indices] == progress[indices].max()]
    return top_progress[values[top_progress].max() - values[top_progress] <= TIE_EPSILON]


def read_group(row, input_width, full_features):
    group_id = row["group_id"]
    seed, panel = row.get("seed"), row.get("panel")
    candidates = row["candidates"]
    if not isinstance(group_id, str) or not group_id or not candidates:
        raise ValueError("a group requires an ID and at least one legal root")
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer")
    if panel is not None and not isinstance(panel, str):
        raise ValueError("panel must be a string")
    if any(type(candidate["legality_index"]) is not int for candidate in candidates):
        raise ValueError("legality indices must be integers")
    candidates = sorted(candidates, key=lambda candidate: candidate["legality_index"])
    if any(c["legality_index"] != i for i, c in enumerate(candidates)):
        raise ValueError("legal roots must have unique contiguous legality indices")
    actor_logits = np.array([c["actor_logit"] for c in candidates], dtype=np.float64)
    if actor_logits.shape != (len(candidates),) or not np.isfinite(actor_logits).all():
        raise ValueError("actor logits must be finite scalars")
    judged = np.array([i for i, c in enumerate(candidates) if c["teacher_score"] is not None], dtype=np.int64)
    values = np.array([c["teacher_score"] for c in candidates], dtype=np.float64)
    if values.shape != (len(candidates),) or not np.isfinite(values[judged]).all():
        raise ValueError("teacher scores must be finite scalars or null")
    raw_progress = [c.get("teacher_progress") for c in candidates]
    if (any(p is not None and type(p) is not int for p in raw_progress)
            or len({raw_progress[i] is None for i in judged}) > 1):
        raise ValueError("teacher progress must be integer and supplied for every judged root or none")
    progress = np.array([0 if p is None else p for p in raw_progress], dtype=np.int64)
    inputs = [candidates[i]["actor_input"] for i in (range(len(candidates)) if full_features else judged)]
    features = np.array(inputs, dtype=np.float32)
    if len(inputs) and (features.shape != (len(inputs), input_width) or not np.isfinite(features).all()):
        raise ValueError(f"actor inputs must be finite vectors of width {input_width}")
    best = best_at_endpoint(judged, progress, values)
    return Group(group_id, seed, panel, actor_logits, features, progress, values, judged, best,
                 informative=len(best) < len(judged))


def load_corpus(path, digest, width, splits, full_features):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        manifest = parse_json(stream.readline())
        if not isinstance(manifest, dict) or manifest.get("schema") != DATA_SCHEMA:
            raise ValueError(f"{path} has incompatible root distillation data")
        if manifest.get("backbone_sha256") != digest:
            raise ValueError(f"{path} belongs to a different backbone")
        if manifest.get("split") not in splits:
            raise ValueError(f"{path} must have split {' or '.join(splits)}")
        groups, seen = [], set()
        for line_num, line in enumerate(stream, start=2):
            try:
                group = read_group(parse_json(line), width, full_features)
                if group.group_id in seen:
                    raise ValueError("duplicate group ID")
                seen.add(group.group_id)
                groups.append(group)
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                raise ValueError(f"{path}:{line_num} {error}") from error
    if not groups:
        raise ValueError(f"{path} contains no action groups")
    return Corpus(groups, manifest, sha256(path))


@dataclass
class PairGroup:
    features: np.ndarray
    winners: np.ndarray
    losers: np.ndarray
    weights: np.ndarray


def judge_pairs(group, same_progress_margin):
    judged = group.judged
    progress = group.progress[judged]
    values = group.values[judged]
    progress_gap = progress[:, None] - progress[None, :]
    value_gap = values[:, None] - values[None, :]
    winners, losers = np.nonzero((progress_gap > 0) | (
        (progress_gap == 0) & (value_gap > TIE_EPSILON) & (value_gap >= same_progress_margin)))
    progress_delta = progress_gap[winners, losers]
    value_delta = value_gap[winners, losers]
    strength = np.where(progress_delta > 0, progress_delta.clip(0, 3), value_delta.clip(0, 1))
    weight = (1 + strength) * (1 + np.isin(judged[winners], group.best))
    return PairGroup(group.features, winners, losers, (weight / weight.sum()).astype(np.float32))


def pairwise_loss(actor, groups, device):
    offsets = np.cumsum([0] + [len(group.features) for group in groups[:-1]])
    features = np.concatenate([group.features for group in groups], axis=0)
    winners = np.concatenate([group.winners + start for group, start in zip(groups, offsets)])
    losers = np.concatenate([group.losers + start for group, start in zip(groups, offsets)])
    weights = np.concatenate([group.weights for group in groups])
    features, winners, losers, weights = [torch.as_tensor(a, device=device)
                                         for a in (features, winners, losers, weights)]
    logits = actor(features).flatten()
    return (weights * F.softplus(logits[losers] - logits[winners])).sum() / len(groups)


def endpoint(group, indices):
    judged = indices[np.isin(indices, group.judged)]
    if not len(judged):
        return None
    progress, values = group.progress[judged], group.values[judged]
    maximum = int(progress.max())
    return maximum, float(values[progress == maximum].max())


def pool_result(group, logits):
    ranked = np.argsort(-logits, kind="stable")
    pool = ranked[:POOL_CAP]
    result = {"pool": pool.tolist()}
    if not len(group.best):
        return result
    best_progress, best_value = endpoint(group, group.best)
    canonical = group.best[group.values[group.best].argmax()]
    contained = np.isin(pool, group.best)
    selected = endpoint(group, pool)
    result.update({
        "best_rank": int(np.flatnonzero(np.isin(ranked, group.best))[0] + 1),
        "hit_at_5": bool(contained.any()), "strict_hit_at_5": bool(canonical in pool),
        "best_tie_fraction_at_5": float(contained.sum() / len(group.best)),
        "best_tested_endpoint_in_pool": selected,
        "progress_regret": None if selected is None else best_progress - selected[0],
        "value_regret_at_equal_progress": (None if selected is None or selected[0] != best_progress
                                           else best_value - selected[1]),
    })
    return result


def group_result(group, logits):
    base = pool_result(group, group.actor_logits)
    new = pool_result(group, logits)
    return {
        "group_id": group.group_id, "seed": group.seed, "panel": group.panel,
        "legal": len(logits), "judged": len(group.judged), "informative": group.informative,
        "teacher_best": group.best.tolist(), "teacher_best_endpoint": endpoint(group, group.best),
        "baseline": base, "distilled": new,
        "entered": sorted(set(new["pool"]) - set(base["pool"])),
        "exited": sorted(set(base["pool"]) - set(new["pool"])),
    }


def mean(rows):
    return sum(rows) / len(rows) if len(rows) else None


def side_summary(rows):
    return {
        "hits_at_5": sum(row["hit_at_5"] for row in rows),
        "recall_at_5": mean([row["hit_at_5"] for row in rows]),
        "strict_recall_at_5": mean([row["strict_hit_at_5"] for row in rows]),
        "mean_best_tie_fraction_at_5": mean([row["best_tie_fraction_at_5"] for row in rows]),
        "mean_best_rank": mean([row["best_rank"] for row in rows]),
        "groups_with_judged_root_in_pool": sum(row["progress_regret"] is not None for row in rows),
        "mean_progress_regret": mean([row["progress_regret"] for row in rows
                                      if row["progress_regret"] is not None]),
        "groups_with_equal_best_progress": sum(row["value_regret_at_equal_progress"] is not None for row in rows),
        "mean_value_regret_at_equal_progress": mean([row["value_regret_at_equal_progress"] for row in rows
                                                     if row["value_regret_at_equal_progress"] is not None]),
    }


def matched_summary(rows):
    hits = [(row["baseline"]["hit_at_5"], row["distilled"]["hit_at_5"]) for row in rows]
    paired_regret = {}
    for metric in ("progress_regret", "value_regret_at_equal_progress"):
        deltas = [row["distilled"][metric] - row["baseline"][metric] for row in rows
                  if row["distilled"][metric] is not None and row["baseline"][metric] is not None]
        paired_regret[metric] = {"groups": len(deltas), "mean_distilled_minus_baseline": mean(deltas)}
    return {
        "groups": len(rows), "groups_with_tied_best": sum(len(row["teacher_best"]) > 1 for row in rows),
        "groups_with_pool_turnover": sum(bool(row["entered"]) for row in rows),
        "entered_roots": sum(len(row["entered"]) for row in rows),
        "exited_roots": sum(len(row["exited"]) for row in rows),
        "groups_gaining_best": sum(not base and new for base, new in hits),
        "groups_losing_best": sum(base and not new for base, new in hits),
        "recall_delta_at_5": mean([int(new) - int(base) for base, new in hits]),
        "paired_regret": paired_regret,
        **{side: side_summary([row[side] for row in rows]) for side in ("baseline", "distilled")},
    }


def summarize(rows):
    return {
        "groups": len(rows), "groups_without_judged_root": sum(not row["judged"] for row in rows),
        "legal_roots": sum(row["legal"] for row in rows), "judged_roots": sum(row["judged"] for row in rows),
        "groups_with_unjudged_roots": sum(row["judged"] < row["legal"] for row in rows),
        "all_judged": matched_summary([row for row in rows if row["judged"]]),
        "informative": matched_summary([row for row in rows if row["informative"]]),
    }


@torch.inference_mode()
def score_corpus(actor, corpus, batch_size, device):
    rows = []
    max_logit_delta = 0.0
    for start in range(0, len(corpus.groups), batch_size):
        groups = corpus.groups[start:start + batch_size]
        features = np.concatenate([group.features for group in groups])
        scores = actor(torch.as_tensor(features, device=device)).flatten().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("root scorer returned nonfinite logits")
        offset = 0
        for group in groups:
            logits = scores[offset:offset + len(group.actor_logits)]
            offset += len(logits)
            max_logit_delta = max(max_logit_delta, float(np.max(np.abs(logits - group.actor_logits))))
            rows.append(group_result(group, logits))
    panels = defaultdict(list)
    for row in rows:
        if row["panel"] is not None:
            panels[row["panel"]].append(row)
    return {**summarize(rows), "panels": {panel: summarize(items) for panel, items in panels.items()},
            "max_abs_logit_delta_vs_original_actor": max_logit_delta}, rows


def selection_key(report):
    row = report["informative"]["distilled"]
    progress_regret = row["mean_progress_regret"]
    value_regret = row["mean_value_regret_at_equal_progress"]
    return (row["hits_at_5"], row["groups_with_judged_root_in_pool"],
            -progress_regret if progress_regret is not None else -float("inf"),
            -value_regret if value_regret is not None else -float("inf"))


def write_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def train(args):
    digest = sha256(args.backbone)
    backbone, _ = load(args.backbone, "cpu")
    actor = deepcopy(backbone.actor).float().to(args.device)
    width = actor[0].in_features
    del backbone
    training = load_corpus(args.train_data, digest, width, ("train",), False)
    validation = load_corpus(args.validation_data, digest, width, ("validation",), True)
    if (training.seeds & validation.seeds or {g.group_id for g in training.groups}
            & {g.group_id for g in validation.groups}):
        raise ValueError("training and validation groups or maps overlap")
    pairs = [pair for group in training.groups if len((pair := judge_pairs(group, args.same_progress_margin)).weights)]
    if not pairs or not any(group.informative for group in validation.groups):
        reason = ("training has no pairs above the outcome margin" if not pairs
                  else "validation has no groups with differing teacher outcomes")
        if getattr(args, "skip_uninformative", False):
            return {"status": "no_ranking_signal", "reason": reason,
                    "train_pairs": sum(len(group.weights) for group in pairs)}
        raise ValueError(reason)
    original, _ = score_corpus(actor, validation, args.batch_size, args.device)
    initialization = None
    if initial := getattr(args, "initial_ranker", None):
        actor, _ = load_distilled_actor(actor, initial, args.initial_backbone_sha, args.device)
        initialization = {"sha256": sha256(initial), "backbone_sha256": args.initial_backbone_sha}
        initial_scores, _ = score_corpus(actor, validation, args.batch_size, args.device)
    else:
        initial_scores = original
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    best, best_weights, history = None, None, []
    for epoch in range(1, args.epochs + 1):
        actor.train()
        order = rng.permutation(len(pairs))
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = [pairs[i] for i in order[start:start + args.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            loss = pairwise_loss(actor, batch, args.device)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        actor.eval()
        scores, _ = score_corpus(actor, validation, args.batch_size, args.device)
        history.append({"epoch": epoch, "train_pairwise_loss": total_loss / len(pairs), "validation": scores})
        if best is None or selection_key(scores) > selection_key(best["validation"]):
            best = history[-1]
            best_weights = {f"root_actor.{name}": tensor.detach().cpu().clone().contiguous()
                            for name, tensor in actor.state_dict().items()}
        print(json.dumps({"epoch": epoch, "train_pairwise_loss": history[-1]["train_pairwise_loss"],
                          "informative": scores["informative"]}, allow_nan=False), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temporary:
        weights = Path(temporary) / "root_ranker.safetensors"
        metadata = {"schema": MODEL_SCHEMA, "backbone_sha256": digest,
                    "selected_epoch": str(best["epoch"]),
                    "train_sha256": training.digest, "validation_sha256": validation.digest,
                    "train_seeds": json.dumps(sorted(training.seeds)),
                    "validation_seeds": json.dumps(sorted(validation.seeds))}
        save_file(best_weights, weights, metadata=metadata)
        report = Path(temporary) / "training.json"
        write_report(report, {
            "root_ranker_sha256": sha256(weights), "backbone_sha256": digest, "pool_cap": POOL_CAP,
            "tie_epsilon": TIE_EPSILON, "train_data": training.provenance(),
            "validation_data": validation.provenance(), "train_pair_groups": len(pairs),
            "train_pairs": sum(len(group.weights) for group in pairs),
            "seed": args.seed, "batch_size_groups": args.batch_size, "epochs": args.epochs,
            "device": args.device, "lr": args.lr, "weight_decay": args.weight_decay,
            "same_progress_margin": args.same_progress_margin,
            "pair_weighting": "per-group normalized, double for co-best winner, scale by clipped outcome gap",
            "selection": ["informative recall@5", "informative judged-pool coverage",
                          "lower progress regret", "lower value regret at equal progress", "earlier epoch"],
            "initial_actor_parity": original, "initialization": initialization,
            "initial_ranker_validation": initial_scores, "selected_epoch": best["epoch"], "history": history,
        })
        weights.replace(args.output_dir / weights.name)
        report.replace(args.output_dir / report.name)
    return {"status": "trained", "selected_epoch": best["epoch"], "train_pairs": sum(len(group.weights) for group in pairs)}


def load_distilled_actor(actor, path, digest, device):
    with safe_open(path, framework="pt", device="cpu") as archive:
        metadata = archive.metadata() or {}
    if metadata.get("schema") != MODEL_SCHEMA or metadata.get("backbone_sha256") != digest:
        raise ValueError("root ranker belongs to a different schema or backbone")
    if not metadata.get("selected_epoch"):
        raise ValueError("root ranker requires a validation-selected epoch")
    actor = deepcopy(actor).float().eval()
    weights = load_file(path)
    if (set(weights) != {f"root_actor.{key}" for key in actor.state_dict()}
            or any(tensor.dtype != torch.float32 or not torch.isfinite(tensor).all() for tensor in weights.values())):
        raise ValueError("root ranker requires finite float32 actor tensors")
    actor.load_state_dict({key.removeprefix("root_actor."): tensor for key, tensor in weights.items()})
    return actor.to(device), metadata


def evaluate(args):
    digest = sha256(args.backbone)
    backbone, _ = load(args.backbone, "cpu")
    actor, metadata = load_distilled_actor(backbone.actor, args.ranker, digest, args.device)
    corpus = load_corpus(args.data, digest, actor[0].in_features, ("validation", "heldout", "test"), True)
    if corpus.manifest["split"] == "validation":
        if corpus.digest != metadata["validation_sha256"]:
            raise ValueError("validation data differs from the split used for checkpoint selection")
    elif (corpus.digest in {metadata["train_sha256"], metadata["validation_sha256"]}
          or corpus.seeds & set(json.loads(metadata["train_seeds"]) + json.loads(metadata["validation_seeds"]))):
        raise ValueError("held-out data overlaps training or validation")
    report, details = score_corpus(actor, corpus, args.batch_size, args.device)
    roots_by_map = defaultdict(list)
    for row in details:
        if row["informative"] and row["seed"] is not None:
            roots_by_map[row["seed"]].append(row)
    per_seed = {
        side: {seed: (sum(row[side]["hit_at_5"] for row in rows), len(rows))
               for seed, rows in roots_by_map.items()}
        for side in ("baseline", "distilled")
    }
    report["paired_map_recall_at_5"] = paired_rate(per_seed["baseline"], per_seed["distilled"])
    write_report(args.output, {"backbone_sha256": digest, "root_ranker_sha256": sha256(args.ranker),
                               "ranker_metadata": metadata, "data": corpus.provenance(),
                               "pool_cap": POOL_CAP, "tie_epsilon": TIE_EPSILON, "device": args.device,
                               **report})
    if args.details is not None:
        with args.details.open("w") as stream:
            for row in details:
                stream.write(json.dumps(row, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    fitting = subcommands.add_parser("train", help="fit and select a checkpoint using training and validation only")
    fitting.add_argument("--train-data", type=Path, required=True)
    fitting.add_argument("--validation-data", type=Path, required=True)
    fitting.add_argument("--output-dir", type=Path, required=True)
    fitting.add_argument("--epochs", type=int, default=12)
    fitting.add_argument("--lr", type=float, default=3e-4)
    fitting.add_argument("--weight-decay", type=float, default=1e-4)
    fitting.add_argument("--same-progress-margin", type=float, default=0.02)
    fitting.add_argument("--seed", type=int, default=0)
    scoring = subcommands.add_parser("evaluate", help="measure a validation-selected checkpoint on a fixed split")
    scoring.add_argument("--data", type=Path, required=True)
    scoring.add_argument("--ranker", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--details", type=Path)
    for command in (fitting, scoring):
        command.add_argument("--backbone", type=Path, required=True)
        command.add_argument("--device", default="cpu")
        command.add_argument("--batch-size", type=int, default=64, help="maximum exact decision groups per batch")
        command.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    require_device(args.device)
    torch.set_num_threads(args.threads)
    if args.command == "train":
        if (min(args.epochs, args.lr) <= 0 or min(args.weight_decay, args.same_progress_margin, args.seed) < 0
                or not np.isfinite([args.lr, args.weight_decay, args.same_progress_margin]).all()):
            parser.error("training parameters must be finite, with positive epochs and learning rate")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
