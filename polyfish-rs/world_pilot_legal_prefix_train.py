"""Fit fast dynamics and follow-up legality on exact own-turn prefixes."""

import argparse
import copy
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from world_pilot_actor_search import goal_progress, require_device
from world_pilot_graph_eval import export_metal, load
from world_pilot_latent_arena import encode
from world_pilot_latent_proposals import (
    DEPTH, END_TURN, candidate_table, label_mask, load_proposal_checkpoint, save_proposal_checkpoint,
)


SCHEMA = "polyfish-legal-prefix-v1"
DIAGNOSTICS = Path(__file__).resolve().parent / "diagnostics"
BACKBONE = DIAGNOSTICS / "slow_joint_sigreg_20261121/run400/ema.pt"
PROPOSAL = DIAGNOSTICS / "a1_energy_repair/train/snapshots/step_01500/proposals.pt"
FAST_MODULES = ("fast", "fast_map")
_, CODES, _, _, _ = candidate_table()
PAD = len(CODES)
END = PAD - 1
NATIVE_TACTICAL = 7


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_report(path, report):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def take(array, rows, device, dtype):
    return torch.as_tensor(array[rows], dtype=dtype).to(device)


class Prefixes:
    def __init__(self, base, part, backbone_digest, *, encode_roots=False):
        path = base / part
        self.metadata_path = path / "metadata.json"
        self.metadata = json.loads(self.metadata_path.read_text())
        if (self.metadata.get("schema"), self.metadata.get("part"),
                self.metadata.get("backbone_sha256")) != (SCHEMA, part, backbone_digest):
            raise ValueError(f"incorrect split or backbone in {self.metadata_path}")
        with np.load(path / "data.npz", allow_pickle=False) as data:
            self.h, self.z, self.legal, self.progress = (data[key] for key in ("h", "z", "legal", "progress"))
            self.states, self.moves, self.length, self.goal, self.seed, self.group = (
                data[key] for key in ("states", "moves", "length", "goal", "seed", "group")
            )
            self.visible = (data["visible"] if "visible" in data
                            else np.broadcast_to(True, (len(self.h), 11, 11)))
        count, paths = len(self.h), len(self.states)
        shapes = ((self.h, (count, 32, 11, 11), np.float16), (self.z, (count, 256), np.float16),
                  (self.progress, (count,), np.int16), (self.visible, (count, 11, 11), np.bool_),
                  (self.states, (paths, DEPTH + 1), np.int32), (self.moves, (paths, DEPTH, 4), np.int16),
                  (self.length, (paths,), np.uint8), (self.goal, (paths, 3), np.int16),
                  (self.seed, (paths,), np.int64), (self.group, (paths,), np.int32))
        if (min(count, paths) == 0 or any(a.shape != s or a.dtype != dtype for a, s, dtype in shapes)
                or self.legal.ndim != 2 or self.legal.shape[0] != count
                or self.legal.shape[1] == 0 or self.legal.dtype != np.int16):
            raise ValueError(f"incorrect array dimensions or types in {path}")
        if not (np.isfinite(self.h).all() and np.isfinite(self.z).all()):
            raise ValueError(f"nonfinite frozen latent in {path}")
        active = np.arange(DEPTH + 1)[None] <= self.length[:, None]
        if (self.length.max() > DEPTH or (self.states[active] < 0).any()
                or (self.states[active] >= count).any() or (self.states[~active] != -1).any()
                or self.legal.min() < 0 or self.legal.max() > PAD
                or set(self.seed.tolist()) != set(self.metadata["seeds"])):
            raise ValueError(f"invalid prefix indices, legal labels or map assignments in {path}")
        moves = self.moves[active[:, 1:]]
        if (np.any(moves < 0) or np.any(moves > [11, 121, 121, 192])
                or np.any(moves[:, 0] == END_TURN) or np.any(self.goal < 0)
                or np.any(self.goal[:, :2] > [2, 121])):
            raise ValueError(f"invalid goal or transition inside exact prefix in {path}")
        token_ids = {code: i for i, code in enumerate(CODES)}
        self.move_id = np.asarray([token_ids.get(tuple(move), PAD) for move in self.moves.reshape(-1, 4)],
                                  dtype=np.int16).reshape(paths, DEPTH)
        for step in range(1, DEPTH):
            mask = self.length > step
            tokens = self.move_id[mask, step]
            labels = self.legal[self.states[mask, step]]
            if np.any((tokens < PAD) & ~(labels == tokens[:, None]).any(axis=1)):
                raise ValueError(f"a logged tactical successor is absent from the exact list in {path}")
        self.observations = None
        if encode_roots:
            endpoint = self.states[np.arange(paths), self.length]
            needed = set(self.states[:, 0]) | set(endpoint)
            self.observations_path = path / "observations.jsonl.gz"
            observations = {}
            with gzip.open(self.observations_path, "rt") as source:
                for index, line in enumerate(source):
                    row = json.loads(line)
                    if row["state"] != index or index >= count or row["progress"] != self.progress[index]:
                        raise ValueError(f"observation indices disagree with the corpus in {self.observations_path}")
                    if index in needed:
                        observations[index] = {"packed": row["packed"]}
            if observations.keys() != needed:
                raise ValueError(f"missing root or endpoint observations in {self.observations_path}")
            self.observations = observations

    def __len__(self):
        return len(self.states)

    def latent(self, indexes, device):
        return take(self.h, indexes, device, torch.float32), take(self.z, indexes, device, torch.float32)

    def encode_states(self, model, indexes, device):
        if self.observations is None:
            return self.latent(indexes, device)
        unique, inverse = np.unique(indexes, return_inverse=True)
        h, z = encode(model, [self.observations[i] for i in unique], device)
        rows = torch.as_tensor(inverse, device=device)
        return h.half().float().index_select(0, rows), z.half().float().index_select(0, rows)

    def validation_paths(self, cap, seed):
        if cap == 0 or cap >= len(self):
            return np.arange(len(self))
        _, inverse, counts = np.unique(self.group, return_inverse=True, return_counts=True)
        groups = np.random.default_rng(seed).permutation(len(counts))
        n = np.searchsorted(counts[groups].cumsum(), cap) + 1
        return np.flatnonzero(np.isin(inverse, groups[:n]))

    def identity(self):
        result = {"metadata_sha256": digest(self.metadata_path), "paths": len(self),
                  "states": len(self.h), "seeds": self.metadata["seeds"]}
        if self.observations is not None:
            result["observations_sha256"] = digest(self.observations_path)
        return result


def rollout(model, data, paths, dev):
    """Advance only legal non-EndTurn steps, starting from the exact root embedding."""
    rows = np.arange(len(paths))
    h, z = data.encode_states(model, data.states[paths, 0], dev)
    yield 0, rows, h, z
    for step in range(1, DEPTH + 1):
        active = np.flatnonzero(data.length[paths[rows]] >= step)
        if not len(active):
            break
        if len(active) != len(rows):
            indices = torch.as_tensor(active, device=dev)
            h, z = h.index_select(0, indices), z.index_select(0, indices)
            rows = rows[active]
        moves = take(data.moves[:, step - 1], paths[rows], dev, torch.long)
        h, z = model.fast_state(h, z, moves)
        yield step, rows, h, z


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def errors(data, paths, step, h, z, prior_h, prior_z, dev):
    before_ids, target_ids = data.states[paths, step - 1], data.states[paths, step]
    root_ids = data.states[paths, 0]
    before_h, before_z = data.latent(before_ids, dev)
    true_h, true_z = data.latent(target_ids, dev)
    h_delta, z_delta = true_h - before_h, true_z - before_z
    visible = data.visible[root_ids] & data.visible[before_ids] & data.visible[target_ids]
    visible = torch.as_tensor(visible, device=dev)
    changed = h_delta.abs().amax(1) > .04
    h_error = (h - true_h).abs().mean(1)
    z_error = (z - true_z).abs().mean()
    h_step_error = ((h - prior_h) - h_delta).abs().mean(1)
    z_step_error = ((z - prior_z) - z_delta).abs().mean()
    changed_h = masked_mean(h_error, visible & changed)
    stable_h = masked_mean(h_error, visible & ~changed)
    incremental_h = masked_mean(h_step_error, visible & changed) + .5 * masked_mean(h_step_error, visible & ~changed)
    terms = torch.stack((changed_h, stable_h, z_error, incremental_h, z_step_error))
    return terms


def dynamics_batches(model, data, paths, dev):
    previous_h = previous_z = None
    for step, rows, h, z in rollout(model, data, paths, dev):
        terms = None
        if step:
            active = np.flatnonzero(data.length[paths[previous_rows]] >= step)
            if len(active) != len(previous_rows):
                index = torch.as_tensor(active, device=dev)
                previous_h = previous_h.index_select(0, index)
                previous_z = previous_z.index_select(0, index)
            terms = errors(data, paths[rows], step, h, z, previous_h, previous_z, dev)
        yield step, rows, h, z, terms
        previous_rows, previous_h, previous_z = rows, h, z


def fast_objective(terms):
    changed_h, stable_h, z, h_step, z_step = terms.unbind()
    return changed_h + .7 * stable_h + z + .25 * h_step + .25 * z_step


def dynamics_loss(model, data, paths, dev):
    weighted = [(len(rows), fast_objective(terms))
                for step, rows, _, _, terms in dynamics_batches(model, data, paths, dev) if step]
    return sum(count * loss for count, loss in weighted) / sum(count for count, _ in weighted)


def proposal_labels(data, paths, step, dev):
    labels = take(data.legal, data.states[paths, step], dev, torch.long)
    if step < DEPTH:
        tokens = np.where(data.length[paths] > step, data.move_id[paths, step], PAD)
    else:
        tokens = np.full(len(paths), PAD, dtype=np.int16)
    return (labels, label_mask(labels, PAD), torch.as_tensor(tokens, device=dev, dtype=torch.long))


def proposal_objective(head, teacher, h, z, ref_h, ref_z, goals, labels, legal, targets):
    availability, preference = head(h, z, goals)
    with torch.no_grad():
        reference = sum(teacher(ref_h, ref_z, goals))[:, :END]
    joint = (availability + preference)[:, :END]
    tactical = legal[:, :END]
    covered = legal.any(1)
    has_tactical = tactical.any(1)
    positive = (F.softplus(-availability) * legal).sum(1) / legal.sum(1).clamp_min(1)
    negative = F.softplus(availability).masked_fill(legal, 0).topk(64, dim=1).values.mean(1)
    hard_negatives = joint.masked_fill(tactical, -1e4).topk(NATIVE_TACTICAL, dim=1).values.mean(1)
    positive_scores = F.pad(joint, (0, 2), value=0).gather(1, labels)
    positive_mask = labels < END
    shortlist = masked_mean(F.softplus(1 + hard_negatives[:, None] - positive_scores), positive_mask)
    # Distill the tuned ordering over currently legal tactical options.
    conditional = F.log_softmax(joint.masked_fill(~tactical, -1e4), dim=1)
    reference = F.log_softmax(reference.masked_fill(~tactical, -1e4), dim=1)
    preference_loss = masked_mean((reference.exp() * (reference - conditional)).sum(1), has_tactical)
    target_loss = masked_mean(-conditional.gather(1, targets.clamp_max(END - 1)[:, None]).squeeze(1),
                              targets < END)
    return (masked_mean(positive + negative, covered) + .5 * shortlist
            + .35 * preference_loss + .25 * target_loss)


def proposal_loss(head, teacher, model, reference, data, paths, dev):
    with torch.no_grad():
        fitted = list(rollout(model, data, paths, dev))
        original = list(rollout(reference, data, paths, dev))
    weighted = []
    for (step, rows, h, z), (_, _, ref_h, ref_z) in zip(fitted[1:], original[1:], strict=True):
        indices = data.states[paths[rows], step]
        covered = np.flatnonzero((data.legal[indices] < PAD).any(1))
        if not len(covered):
            continue
        index = torch.as_tensor(covered, device=dev)
        picks = paths[rows[covered]]
        goals = take(data.goal, picks, dev, torch.long)
        labels, legal, targets = proposal_labels(data, picks, step, dev)
        loss = proposal_objective(head, teacher, h.index_select(0, index), z.index_select(0, index),
                                  ref_h.index_select(0, index), ref_z.index_select(0, index),
                                  goals, labels, legal, targets)
        weighted.append((len(picks), loss))
    return sum(count * loss for count, loss in weighted) / sum(count for count, _ in weighted)


def axis_metrics(values, columns):
    return dict(zip(columns, values, strict=True))


def actor_rank(model, head, h, z, goals, targets, width):
    """Mirror the native actor-selected first slot and proposal-ranked alternatives."""
    joint = sum(head(h, z, goals))[:, :END]
    shortlist = joint.topk(NATIVE_TACTICAL, dim=1).indices
    end = shortlist.new_full((len(shortlist), 1), END)
    options = torch.cat((shortlist, end), dim=1)
    owners = torch.arange(len(options), device=z.device).repeat_interleave(options.size(1))
    scores = model.score_actors(h, z, goals, targets, head.codes[options.flatten()], owners)
    first = options.gather(1, scores.reshape_as(options).argmax(1, keepdim=True))
    ranked_logits = F.pad(joint, (0, 1), value=-1e9).scatter(1, first, 1e9)
    return shortlist, ranked_logits.topk(width, dim=1).indices


def root_choices(data, paths, depth, exact, predicted, value):
    groups = defaultdict(list)
    for row, path in enumerate(paths):
        groups[(int(data.group[path]), *data.goal[path])].append(row)
    metrics = defaultdict(list)
    for rows in groups.values():
        root_ids = {row: tuple(data.moves[paths[row], 0]) for row in rows}
        if len(set(root_ids.values())) < 2:
            continue
        selected = max(rows, key=lambda row: (predicted[row], value[row]))
        best = max(exact[row] for row in rows)
        selected_root = max(exact[row] for row in rows if root_ids[row] == root_ids[selected])
        target = 2 if data.goal[paths[selected], 0] == 1 else 0
        for key, result in (("best_root", selected_root == best), ("best_path", exact[selected] == best),
                            ("regret", best - exact[selected]), ("progress", exact[selected]),
                            ("oracle_progress", best), ("fulfilled", exact[selected] == target),
                            ("path_depth", depth[selected])):
            metrics[key].append(result)
    return {"groups": len(metrics["best_root"]),
            **{key: float(np.mean(values)) if values else None for key, values in metrics.items()}}


@torch.no_grad()
def evaluate(model, head, data, paths, args):
    depth_totals = np.zeros((DEPTH + 1, 9), dtype=np.float64)
    proposal_totals = np.zeros((DEPTH + 1, 13), dtype=np.float64)
    predicted = np.zeros((len(paths), DEPTH + 1), dtype=np.int16)
    values = np.zeros_like(predicted, dtype=np.float32)
    exact_endpoint_errors = []
    supported = np.minimum(data.length[paths], 1).astype(np.int64)
    for offset in range(0, len(paths), args.batch):
        batch = paths[offset:offset + args.batch]
        if data.observations is not None:
            states = data.states[batch, data.length[batch]]
            h, z = data.encode_states(model, states, args.device)
            raw, economy, _ = model.decode(h, z)
            goals = take(data.goal, batch, args.device, torch.long)
            progress = goal_progress(raw, economy, goals).cpu().numpy()
            exact_endpoint_errors.append(np.abs(progress - data.progress[states]))
        for step, rows, h, z, terms in dynamics_batches(model, data, batch, args.device):
            picks = batch[rows]
            goals = take(data.goal, picks, args.device, torch.long)
            raw, economy, _ = model.decode(h, z)
            progress = goal_progress(raw, economy, goals).cpu().numpy()
            true_progress = data.progress[data.states[picks, step]]
            predicted[offset + rows, step] = progress
            values[offset + rows, step] = model.value(z).tanh().flatten().cpu().numpy()
            n = len(rows)
            depth_totals[step, :3] += (n, np.abs(progress - true_progress).sum(), (progress == true_progress).sum())
            if terms is not None:
                depth_totals[step, 3:] += n * torch.cat((terms, fast_objective(terms)[None])).cpu().numpy()
            if step == 0:
                _, slow, _, reply, _ = model.slow(h, z, goals)
                targets = slow if model.own_horizon else reply
                continue
            if step == DEPTH or head is None:
                continue
            _, legal, teacher = proposal_labels(data, picks, step, args.device)
            shortlist, ranked = actor_rank(model, head, h, z, goals,
                                           targets.index_select(0, torch.as_tensor(rows, device=args.device)),
                                           args.rank_width)
            exact_short = legal.gather(1, shortlist)
            exact_rank = legal.gather(1, ranked)
            first = ranked[:, 0]
            tactical = legal[:, :END].sum(1)
            teacher_supported = teacher < END
            short_matches = (shortlist == teacher[:, None]).any(1)
            rank_matches = (ranked == teacher[:, None]).any(1)
            covered = legal.any(1)
            totals = torch.stack((covered.sum(), (tactical > 0).sum(), tactical.sum(),
                                  exact_short.sum(), (exact_rank & (ranked != END)).sum(),
                                  (exact_rank[:, 0] & (first != END)).sum(), exact_rank[:, 0].sum(),
                                  ((first == END) & (tactical > 0)).sum(), teacher_supported.sum(),
                                  short_matches.sum(), rank_matches.sum(), exact_short.any(1).sum(),
                                  ((first == END) & covered).sum()))
            proposal_totals[step] += totals.cpu().numpy()
            indices = offset + rows
            extend = (supported[indices] == step) & rank_matches.cpu().numpy()
            supported[indices[extend]] += 1
    names = ("changed_h_mae", "stable_h_mae", "z_mae", "step_h_mae", "step_z_mae", "objective")
    depths, proposal = {}, {}
    for step, (n, absolute, exact, *terms) in enumerate(depth_totals):
        if n:
            depths[str(step)] = {"paths": int(n), "progress_mae": absolute / n, "progress_accuracy": exact / n}
            if step:
                depths[str(step)].update(axis_metrics(np.asarray(terms) / n, names))
    n, _, _, *terms = depth_totals[1:].sum(0)
    fit = axis_metrics(np.asarray(terms) / n, names) if n else None
    for step, counts in [*(enumerate(proposal_totals)), ("all", proposal_totals.sum(0))]:
        covered, tactical, count, short, ranked, play, legal_first, premature, teacher, short_hit, rank_hit, any_short, stop = counts
        if covered:
            proposal[str(step)] = {"prefixes": int(covered), "prefixes_with_tactical": int(tactical),
                                   "tactical_shortlist_precision": short / (covered * NATIVE_TACTICAL),
                                   "tactical_shortlist_recall": short / max(1, count),
                                   "tactical_ranked_recall": ranked / max(1, count),
                                   "legal_tactical_first_rate": play / max(1, tactical),
                                   "legal_first_rate": legal_first / covered,
                                   "premature_stop_rate": premature / max(1, tactical),
                                   "end_turn_first_rate": stop / covered,
                                   "shortlist_has_legal_tactical": any_short / covered,
                                   "recorded_tactical_actions": int(teacher),
                                   "recorded_shortlist_hit": short_hit / max(1, teacher),
                                   "recorded_ranked_hit": rank_hit / max(1, teacher)}
    indexes = np.arange(len(paths))

    def endpoint(depth):
        exact = data.progress[data.states[paths, depth]]
        guess = predicted[indexes, depth]
        goal_met = exact == np.where(data.goal[paths, 0] == 1, 2, 0)
        return {"mean_depth": float(depth.mean()), "depth_histogram": np.bincount(depth, minlength=DEPTH + 1).tolist(),
                "mean_exact_progress": float(exact.mean()), "goal_fulfilled_rate": float(goal_met.mean()),
                "progress_mae": float(np.abs(guess - exact).mean()),
                "best_root": root_choices(data, paths, depth, exact, guess, values[indexes, depth])}

    report = {"paths": len(paths), "dynamics": fit, "depths": depths,
              "recorded_exact_prefix": endpoint(data.length[paths])}
    if exact_endpoint_errors:
        errors = np.concatenate(exact_endpoint_errors)
        report["exact_encoded_endpoint"] = {"progress_mae": float(errors.mean()),
                                            "progress_accuracy": float((errors == 0).mean())}
    if head is not None:
        report.update(proposal=proposal, recorded_prefix_supported_by_ranked_options=endpoint(supported))
    return report


def cycle(rows, batch, seed):
    rng = np.random.default_rng(seed)
    while True:
        shuffled = rng.permutation(rows)
        for start in range(0, len(rows), batch):
            yield shuffled[start:start + batch]


def checked_update(loss, optimiser, parameters):
    value = float(loss.detach())
    if not np.isfinite(value):
        raise ValueError("non-finite training loss")
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimiser.step()
    return value


def snapshot(module):
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}


def load_source(args):
    backbone_digest = digest(args.checkpoint)
    proposal_digest = digest(args.proposal)
    model, saved = load(args.checkpoint, args.device)
    raw_proposal = torch.load(args.proposal, map_location="cpu", weights_only=True)
    if raw_proposal["backbone_sha256"] != backbone_digest:
        raise ValueError("initial proposal does not match the frozen backbone")
    head = load_proposal_checkpoint(args.proposal, args.device)
    if (model.latent, head.latent, head.hidden) != (256, 256, 48):
        raise ValueError("native fast/proposal fitting needs the 256-wide backbone and 48-wide head")
    return model.requires_grad_(False), saved, head.requires_grad_(False), backbone_digest, proposal_digest


def disjoint(*splits):
    seen = set()
    for part in splits:
        seeds = set(part.metadata["seeds"])
        if seen & seeds:
            raise ValueError("map seeds overlap across the fixed split")
        seen.update(seeds)


def fit(args):
    reference, saved, teacher, backbone_digest, proposal_digest = load_source(args)
    train, val = (Prefixes(args.data_dir, part, backbone_digest, encode_roots=args.encode_roots)
                  for part in ("train", "validation"))
    disjoint(train, val)
    fit_rows = np.flatnonzero(train.length > 0)
    found = (train.legal[np.maximum(train.states[:, 1:], 0)] < PAD).any(2)
    proposal_rows = np.flatnonzero((found & (train.states[:, 1:] >= 0)).any(1))
    if not len(fit_rows) or not len(proposal_rows):
        raise ValueError("training needs legal transitions and labeled follow-up choices")
    validation = val.validation_paths(args.validation_paths, args.seed)
    model, head = copy.deepcopy(reference), copy.deepcopy(teacher)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "training.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    report = {"schema": SCHEMA, "checkpoint_sha256": backbone_digest, "proposal_sha256": proposal_digest,
              "split": {"train": train.identity(), "validation": val.identity()},
              "settings": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
              "fast": [], "proposal": []}

    def record(stage, step, metrics, selected, loss=None):
        entry = {"step": step, "selected": selected, "validation": metrics}
        if loss is not None:
            entry["train_loss"] = loss
        report[stage].append(entry)
        report[f"{stage}_selected_step"] = selected
        write_report(report_path, report)
        compact = metrics["dynamics"] if stage == "fast" else metrics["proposal"].get("all")
        print(json.dumps({"stage": stage, "step": step, "selected": selected,
                          "train_loss": loss, "validation": compact}, allow_nan=False), flush=True)

    baseline = evaluate(reference, None, val, validation, args)
    if baseline["dynamics"] is None:
        raise ValueError("validation needs legal transitions")
    best_loss, best_step, best = baseline["dynamics"]["objective"], 0, snapshot(model)
    record("fast", 0, baseline, 0)
    for name in FAST_MODULES:
        getattr(model, name).requires_grad_(True)
    fast_params = [tensor for tensor in model.parameters() if tensor.requires_grad]
    groups = [{"params": fast_params, "lr": args.fast_lr}]
    trainable = tuple(f"{name}." for name in FAST_MODULES)
    if args.encoder_lr:
        index = len(model.blocks) - 1
        groups.append({"params": list(model.blocks[index].requires_grad_(True).parameters()),
                       "lr": args.encoder_lr})
        trainable += (f"blocks.{index}.",)
    params = [tensor for group in groups for tensor in group["params"]]
    optimizer = torch.optim.AdamW(groups, lr=args.fast_lr)
    rows = cycle(fit_rows, args.batch, args.seed)
    window = []
    for step in range(1, args.fast_steps + 1):
        window.append(checked_update(dynamics_loss(model, train, next(rows), args.device), optimizer, params))
        if step % args.check_every == 0 or step == args.fast_steps:
            result = evaluate(model, None, val, validation, args)
            score = result["dynamics"]["objective"]
            if score < best_loss:
                best_loss, best_step, best = score, step, snapshot(model)
            record("fast", step, result, best_step, float(np.mean(window)))
            window.clear()
    model.requires_grad_(False).load_state_dict(best)
    for name, tensor in saved["state"].items():
        if not name.startswith(trainable) and not torch.equal(tensor, best[name]):
            raise ValueError(f"frozen parameter changed: {name}")
    checkpoint = args.output / "fast.pt"
    if best_step == 0:
        checkpoint.write_bytes(args.checkpoint.read_bytes())
    else:
        torch.save({**saved, "state": best, "legal_prefix_updates": best_step,
                    "legal_prefix_base_sha256": backbone_digest}, checkpoint)
    export_metal(checkpoint, args.output / "metal")

    def proposal_selection(metrics):
        result = metrics["proposal"].get("all")
        if result is None:
            raise ValueError("validation needs labeled follow-up choices at deployable depths")
        return (.45 * result["tactical_shortlist_recall"] + .25 * result["tactical_ranked_recall"]
                + .2 * result["legal_tactical_first_rate"] + .1 * result["recorded_shortlist_hit"])

    baseline = evaluate(model, head, val, validation, args)
    best_score, best_step, best = proposal_selection(baseline), 0, snapshot(head)
    record("proposal", 0, baseline, 0)
    head.requires_grad_(True)
    params = list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.proposal_lr)
    rows = cycle(proposal_rows, args.batch, args.seed + 1)
    for step in range(1, args.proposal_steps + 1):
        loss = proposal_loss(head, teacher, model, reference, train, next(rows), args.device)
        window.append(checked_update(loss, optimizer, params))
        if step % args.check_every == 0 or step == args.proposal_steps:
            result = evaluate(model, head, val, validation, args)
            score = proposal_selection(result)
            if score > best_score:
                best_score, best_step, best = score, step, snapshot(head)
            record("proposal", step, result, best_step, float(np.mean(window)))
            window.clear()
    head.requires_grad_(False).load_state_dict(best)
    report["fast_sha256"] = digest(checkpoint)
    save_proposal_checkpoint(head, args.output, report["fast_sha256"])
    report["tuned_proposal_sha256"] = digest(args.output / "proposals.pt")
    write_report(report_path, report)


def held_out(args):
    baseline, _, original, backbone_digest, proposal_digest = load_source(args)
    report = json.loads((args.output / "training.json").read_text())
    if (report["checkpoint_sha256"], report["proposal_sha256"], report["fast_sha256"],
            report["tuned_proposal_sha256"]) != (backbone_digest, proposal_digest, digest(args.output / "fast.pt"),
                                                  digest(args.output / "proposals.pt")):
        raise ValueError("evaluation weights differ from the selected training checkpoints")
    test = Prefixes(args.data_dir, "test", backbone_digest,
                    encode_roots=report["settings"].get("encode_roots", False))
    train_ids = set(report["split"]["train"]["seeds"])
    validation_ids = set(report["split"]["validation"]["seeds"])
    if (train_ids | validation_ids) & set(test.metadata["seeds"]):
        raise ValueError("held-out seeds overlap training or validation")
    model, _ = load(args.output / "fast.pt", args.device)
    head = load_proposal_checkpoint(args.output / "proposals.pt", args.device)
    paths = np.arange(len(test))
    result = {"schema": SCHEMA, "split": test.identity(),
              "rank_width": args.rank_width, "native_tactical_shortlist": NATIVE_TACTICAL,
              "note": "Held-out replay metrics use logged legal actions. Ranked-option depth counts consecutive logged actions present in the returned ranking. Native free-running evaluation uses the engine separately.",
              "selected_steps": {stage: report[f"{stage}_selected_step"] for stage in ("fast", "proposal")},
              "arms": {name: evaluate(dynamics, proposal, test, paths, args) for name, dynamics, proposal in
                       (("frozen", baseline, original), ("fast_only", model, original), ("fast_and_proposal", model, head))}}
    write_report(args.output / "heldout.json", result)
    print(args.output / "heldout.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "eval"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--proposal", type=Path, default=PROPOSAL)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=24907)
    parser.add_argument("--check-every", type=int, default=100)
    parser.add_argument("--validation-paths", type=int, default=2048, help="0 evaluates every validation path")
    parser.add_argument("--rank-width", type=int, default=12)
    parser.add_argument("--fast-steps", type=int, default=500)
    parser.add_argument("--proposal-steps", type=int, default=500)
    parser.add_argument("--fast-lr", type=float, default=.00015)
    parser.add_argument("--encode-roots", action="store_true", help="re-encode saved board observations")
    parser.add_argument("--encoder-lr", type=float, default=0.,
                        help="learning rate for the final spatial residual block")
    parser.add_argument("--proposal-lr", type=float, default=.00012)
    args = parser.parse_args()
    if (min(args.batch, args.threads, args.check_every, args.fast_lr, args.proposal_lr) <= 0
            or min(args.fast_steps, args.proposal_steps, args.validation_paths, args.seed) < 0
            or not 0 <= args.encoder_lr <= args.fast_lr
            or (args.encoder_lr > 0 and not args.encode_roots)
            or not 1 <= args.rank_width <= END):
        parser.error("invalid batch, steps, seed, validation size, rank width or learning rates")
    require_device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    (fit if args.stage == "fit" else held_out)(args)


if __name__ == "__main__":
    main()
