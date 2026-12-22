"""Fit and compare portfolio rankers on exact turn continuations."""

import argparse
import copy
from dataclasses import dataclass
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_common import mlp
from world_pilot_graph import BOARD
from world_pilot_portfolio_model import MAX_ORDERS, SAVE_FOR_TECH, TECHNOLOGY_COUNT
from world_pilot_portfolio_train import load_portfolio, positive_int, unpack_frames


SCHEMA = "polyfish-portfolio-ranker-v1"
ATTACK = 5
KINDS = 6
KEEP_MARGIN = 0.02
ARENA_ENCODE_BATCH = 32
GAME_MODES = {"domination": 2, "might": 4}


class PortfolioFeatures(nn.Module):
    def __init__(self, local_width):
        super().__init__()
        self.kind = nn.Embedding(KINDS, 16)
        self.order = mlp(local_width + self.kind.embedding_dim, 96, 64)

    def forward(self, kinds, local, active):
        orders = self.order(torch.cat((self.kind(kinds), local), dim=-1))
        count = active.sum(-1, keepdim=True).clamp_min(1)
        mean = (orders * active.unsqueeze(-1)).sum(-2) / count
        typed_counts = (F.one_hot(kinds, KINDS) * active.unsqueeze(-1)).sum(-2)
        return torch.cat((mean, typed_counts.to(mean.dtype).log1p()), dim=-1)


class PortfolioRanker(nn.Module):
    def __init__(self, variant, width, local_width):
        super().__init__()
        self.variant = variant
        self.train_seeds = frozenset()
        self.validation_seeds = frozenset()
        if variant != "exact":
            self.portfolio = PortfolioFeatures(local_width)
            self.head = mlp(width + 64 + KINDS, 128, width if variant == "slow" else 1)
        if variant in ("exact", "slow"):
            self.critic = mlp(width, 128, 1)
        if variant == "slow":
            self.critic.requires_grad_(False)
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, z, kinds, local, active, replies=None):
        if self.variant == "exact":
            return self.critic(replies).squeeze(-1), None
        root = z.unsqueeze(1).expand(-1, kinds.size(1), -1)
        features = torch.cat((root, self.portfolio(kinds, local, active)), dim=-1)
        output = self.head(features)
        if self.variant == "slow":
            forecast = root + output
            return self.critic(forecast).squeeze(-1), forecast
        return output.squeeze(-1), None


def backbone_digest(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def ranker_for(model, variant):
    core = model.core
    local_width = 2 * core.stem.out_channels + core.tech.embedding_dim
    return PortfolioRanker(variant, core.latent, local_width).to(next(model.parameters()).device)


def load_ranker(path, model):
    """Restore a ranker trained against the supplied frozen portfolio checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["schema"] != SCHEMA or payload["variant"] not in ("direct", "imitation", "exact", "slow"):
        raise ValueError(f"{path}: incompatible portfolio ranker")
    if payload["backbone_digest"] != backbone_digest(model):
        raise ValueError(f"{path}: portfolio ranker belongs to a different frozen backbone")
    ranker = ranker_for(model, payload["variant"])
    ranker.load_state_dict(payload["state"])
    ranker.train_seeds = frozenset(payload["train_seeds"])
    ranker.validation_seeds = frozenset(payload["validation_seeds"])
    return ranker.eval().requires_grad_(False)


def valid_order(order):
    if len(order) != 3 or any(type(value) is not int for value in order):
        return False
    kind, source, target = order
    if kind == SAVE_FOR_TECH:
        return source == BOARD and 0 <= target < TECHNOLOGY_COUNT
    return 0 <= kind < KINDS and 0 <= source < BOARD and 0 <= target < BOARD


def resolve_panels(rows):
    panels = []
    for row in rows:
        candidates = row["candidates"]
        if not all(map(valid_order, candidates)) or len({tuple(order) for order in candidates}) != len(candidates):
            raise ValueError(f"{row.get('id')}: malformed or duplicate orders")
        panel = []
        seen = set()
        for portfolio in row["portfolios"]:
            if (len(portfolio) > MAX_ORDERS or len(set(portfolio)) != len(portfolio)
                    or any(type(i) is not int or not 0 <= i < len(candidates) for i in portfolio)):
                raise ValueError(f"{row.get('id')}: malformed portfolio")
            key = tuple(sorted(portfolio))
            if key in seen:
                raise ValueError(f"{row.get('id')}: duplicate portfolio")
            seen.add(key)
            orders = [candidates[i] for i in key]
            spatial = [order for order in orders if order[0] != SAVE_FOR_TECH]
            if (len(orders) - len(spatial) > 1
                    or any(len({order[axis] for order in spatial}) != len(spatial) for axis in (1, 2))):
                raise ValueError(f"{row.get('id')}: incompatible order bindings")
            panel.append(orders)
        if not panel:
            raise ValueError(f"{row.get('id')}: empty portfolio panel")
        panels.append(panel)
    return panels


@torch.no_grad()
def encode_panels(model, rows, panels):
    device = next(model.parameters()).device
    h, z = model.core.encode_packed(unpack_frames([row["packed"] for row in rows], device))[:2]
    width = max(len(panel) for panel in panels)
    slots = max(1, max(len(orders) for panel in panels for orders in panel))
    orders = np.zeros((len(rows), width, slots, 3), dtype=np.int64)
    active = np.zeros(orders.shape[:-1], dtype=np.bool_)
    valid = np.zeros(orders.shape[:2], dtype=np.bool_)
    for i, panel in enumerate(panels):
        valid[i, :len(panel)] = True
        for j, portfolio in enumerate(panel):
            if portfolio:
                orders[i, j, :len(portfolio)] = portfolio
                active[i, j, :len(portfolio)] = True
    kinds, source, target = torch.from_numpy(orders).to(device).unbind(-1)
    active = torch.from_numpy(active).to(device)
    technology = kinds == SAVE_FOR_TECH
    spatial = active & ~technology
    boards = torch.arange(len(rows), device=device)[:, None, None] * BOARD
    tiles = h.flatten(2).transpose(1, 2).reshape(-1, h.size(1))
    source_h = tiles[boards + source.masked_fill(~spatial, 0)] * spatial.unsqueeze(-1)
    target_h = tiles[boards + target.masked_fill(~spatial, 0)] * spatial.unsqueeze(-1)
    tech = model.core.tech(target.masked_fill(~technology, 0)) * technology.unsqueeze(-1)
    local = torch.cat((source_h, target_h, tech), dim=-1)
    return z, kinds, local, active, torch.from_numpy(valid).to(device)


@torch.inference_mode()
def select_ranker(ranker, model, rows, mask_attack=False):
    """Return indices into each supplied root's portfolio panel."""
    if ranker.variant == "exact":
        raise ValueError("the exact critic needs observed reply frames")
    choices = []
    for start in range(0, len(rows), ARENA_ENCODE_BATCH):
        group = rows[start:start + ARENA_ENCODE_BATCH]
        z, kinds, local, active, eligible = encode_panels(model, group, resolve_panels(group))
        if mask_attack:
            eligible &= ~((kinds == ATTACK) & active).any(-1)
        if not eligible.any(-1).all().item():
            raise ValueError("a masked panel has no portfolio without Attack")
        scores, _ = ranker(z, kinds, local, active)
        if not scores.isfinite().all().item():
            raise ValueError(f"nonfinite scores from the {ranker.variant} ranker")
        choices.extend(scores.masked_fill(~eligible, -torch.inf).argmax(-1).tolist())
    return choices


@dataclass
class Root:
    id: str
    seed: int
    strategist: int
    strategist_five: int
    z: torch.Tensor
    kinds: torch.Tensor
    local: torch.Tensor
    active: torch.Tensor
    replies: torch.Tensor
    values: torch.Tensor


def read_rows(path):
    seen = set()
    with gzip.open(path, "rt") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in seen or type(row["seed"]) is not int:
                raise ValueError(f"{path}:{number}: invalid or duplicate root ID or map seed")
            seen.add(key)
            yield row


def target_values(row, panel):
    for key in ("strategist", "strategist_five"):
        i = row[key]
        if key == "strategist_five" and i is None:
            continue
        if type(i) is not int or not 0 <= i < len(panel):
            raise ValueError(f"{row['id']}: invalid {key} index")
        if key == "strategist_five" and any(kind == ATTACK for kind, _, _ in panel[i]):
            raise ValueError(f"{row['id']}: five-kind Strategist uses an Attack order")
    if len(row["branches"]) != len(panel):
        raise ValueError(f"{row['id']}: the portfolio and branch counts differ")
    values = [branch["value"] for branch in row["branches"]]
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values):
        raise ValueError(f"{row['id']}: invalid win/draw/loss mean")
    for branch in row["branches"]:
        parts = branch.get("values")
        if parts is not None and (len(parts) != 2 or any(value not in (0, 0.5, 1) for value in parts)
                                  or branch["value"] != sum(parts) / 2):
            raise ValueError(f"{row['id']}: branch value differs from its two outcomes")
    return torch.tensor(values, dtype=torch.float32)


@torch.no_grad()
def read_split(model, path, encode_batch, blocked_seeds=(), blocked_ids=(), game_mode=None):
    device = next(model.parameters()).device
    source = iter(read_rows(path))
    roots = []
    while rows := list(islice(source, encode_batch)):
        for row in rows:
            if game_mode is not None and row.get("game_mode", GAME_MODES["domination"]) != GAME_MODES[game_mode]:
                raise ValueError(f"{path}: root {row['id']} was not collected under {game_mode} rules")
            if row["seed"] in blocked_seeds or row["id"] in blocked_ids:
                raise ValueError(f"{path}: root {row['id']} on map {row['seed']} overlaps a previous split")
        panels = resolve_panels(rows)
        values = [target_values(row, panel) for row, panel in zip(rows, panels, strict=True)]
        z, kinds, local, active, _ = (tensor.cpu() for tensor in encode_panels(model, rows, panels))
        frames = iter(branch["reply"] for row in rows for branch in row["branches"])
        encoded = []
        while group := list(islice(frames, encode_batch)):
            packed = unpack_frames(group, device)
            encoded.append(model.core.encode_packed(packed)[1].cpu())
        replies = torch.cat(encoded).split([len(panel) for panel in panels])
        for i, row in enumerate(rows):
            n = len(panels[i])
            five = -1 if row["strategist_five"] is None else row["strategist_five"]
            roots.append(Root(row["id"], row["seed"], row["strategist"], five, z[i],
                              kinds[i, :n], local[i, :n], active[i, :n], replies[i], values[i]))
    if not roots:
        raise ValueError(f"{path}: empty root split")
    return roots


@dataclass
class Batch:
    z: torch.Tensor
    kinds: torch.Tensor
    local: torch.Tensor
    active: torch.Tensor
    replies: torch.Tensor
    values: torch.Tensor
    strategist: torch.Tensor
    strategist_five: torch.Tensor
    valid: torch.Tensor

    @property
    def attack(self):
        return ((self.kinds == ATTACK) & self.active).any(-1)

    def scores(self, model):
        return model(self.z, self.kinds, self.local, self.active, self.replies)


def collate(roots, device):
    n = len(roots)
    width = max(len(root.values) for root in roots)
    slots = max(root.kinds.size(1) for root in roots)
    kinds = torch.zeros((n, width, slots), dtype=torch.long)
    local = torch.zeros((n, width, slots, roots[0].local.size(-1)))
    active = torch.zeros_like(kinds, dtype=torch.bool)
    replies = torch.zeros((n, width, roots[0].z.numel()))
    values = torch.zeros((n, width))
    valid = torch.zeros_like(values, dtype=torch.bool)
    for i, root in enumerate(roots):
        b, s = root.kinds.shape
        kinds[i, :b, :s] = root.kinds
        local[i, :b, :s] = root.local
        active[i, :b, :s] = root.active
        replies[i, :b] = root.replies
        values[i, :b] = root.values
        valid[i, :b] = True
    tensors = (torch.stack([root.z for root in roots]), kinds, local, active, replies, values,
               torch.tensor([root.strategist for root in roots]),
               torch.tensor([root.strategist_five for root in roots]), valid)
    return Batch(*(tensor.to(device) for tensor in tensors))


def pairwise(scores, values, valid):
    preferred = (values.unsqueeze(2) > values.unsqueeze(1)) & valid.unsqueeze(1) & valid.unsqueeze(2)
    margin = scores.unsqueeze(2) - scores.unsqueeze(1)
    counts = preferred.sum((1, 2))
    nll = (F.softplus(-margin) * preferred).sum((1, 2)) / counts.clamp_min(1)
    correct = ((margin > 0) * preferred).sum((1, 2))
    ties = ((margin == 0) * preferred).sum((1, 2))
    accuracy = (correct + 0.5 * ties) / counts.clamp_min(1)
    return nll, accuracy, counts


def reply_error(forecast, batch):
    error = (forecast - batch.replies).square().mean(-1)
    return (error * batch.valid).sum(-1) / batch.valid.sum(-1)


def training_loss(ranker, batch, latent_weight):
    scores, forecast = batch.scores(ranker)
    if ranker.variant == "imitation":
        return F.cross_entropy(scores.masked_fill(~batch.valid, -torch.inf), batch.strategist)
    nll, _, counts = pairwise(scores, batch.values, batch.valid)
    loss = nll.sum() / (counts > 0).sum().clamp_min(1)
    if forecast is not None:
        loss = loss + latent_weight * reply_error(forecast, batch).mean()
    return loss


def sample_batches(roots, size, seed):
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(roots))
        for start in range(0, len(order), size):
            yield [roots[i] for i in order[start:start + size]]


@torch.inference_mode()
def measure(roots, rankers, batch_size, device):
    records = {name: [] for name in ("oracle", "strategist", *rankers)}
    if all(root.strategist_five >= 0 for root in roots):
        records["strategist_five"] = []
    if "direct" in rankers:
        records["direct_masked"] = []
    if "slow" in rankers:
        records["slow_masked"] = []
    for start in range(0, len(roots), batch_size):
        batch = collate(roots[start:start + batch_size], device)
        optimum, oracle = batch.values.masked_fill(~batch.valid, -torch.inf).max(dim=1)
        minimum = batch.values.masked_fill(~batch.valid, torch.inf).min(dim=1).values
        decisive = optimum > minimum
        choices = {"oracle": oracle, "strategist": batch.strategist}
        if "strategist_five" in records:
            choices["strategist_five"] = batch.strategist_five
        stats = {name: {} for name in records}
        for name, ranker in rankers.items():
            scores, forecast = batch.scores(ranker)
            if not scores.isfinite().all().item():
                raise ValueError(f"nonfinite scores from the {name} ranker")
            logits = scores.masked_fill(~batch.valid, -torch.inf)
            choices[name] = logits.argmax(dim=1)
            nll, accuracy, _ = pairwise(scores, batch.values, batch.valid)
            stats[name] = {"pairwise_nll": nll, "pair_accuracy": accuracy,
                           "imitation_nll": F.cross_entropy(logits, batch.strategist, reduction="none")}
            if name in ("direct", "slow"):
                choices[f"{name}_masked"] = logits.masked_fill(batch.attack, -torch.inf).argmax(dim=1)
            if forecast is not None:
                stats[name]["reply_mse"] = reply_error(forecast, batch)
        for name, chosen in choices.items():
            column = chosen.unsqueeze(1)
            selected = batch.values.gather(1, column).flatten()
            metrics = {"value": selected, "regret": optimum - selected,
                       "optimal": selected == optimum, "decisive": decisive,
                       "teacher_match": chosen == batch.strategist,
                       "attack_offered": (batch.attack & batch.valid).any(1),
                       "attack_selected": batch.attack.gather(1, column).flatten(), **stats[name]}
            columns = {key: tensor.tolist() for key, tensor in metrics.items()}
            records[name].extend(dict(zip(columns, values, strict=True))
                                 for values in zip(*columns.values(), strict=True))
    return records


def averages(rows):
    informative = [row for row in rows if row["decisive"]]
    attack_offered = [row for row in rows if row["attack_offered"]]
    result = {"roots": len(rows), "decisive_roots": len(informative), "attack_roots": len(attack_offered)}
    for key in ("value", "regret", "optimal", "teacher_match", "attack_selected", "imitation_nll", "reply_mse"):
        if key in rows[0]:
            result[key] = sum(row[key] for row in rows) / len(rows)
    for key in ("pair_accuracy", "pairwise_nll"):
        if key in rows[0]:
            result[key] = sum(row[key] for row in informative) / len(informative) if informative else None
    if informative:
        result["decisive_regret"] = sum(row["regret"] for row in informative) / len(informative)
    if attack_offered:
        result["attack_offered_regret"] = sum(row["regret"] for row in attack_offered) / len(attack_offered)
    return result


def paired_regret(roots, contender, reference, draws, seed):
    by_seed = {}
    for root, left, right in zip(roots, contender, reference, strict=True):
        pair = by_seed.setdefault(root.seed, [0.0, 0])
        pair[0] += left["regret"] - right["regret"]
        pair[1] += 1
    sums, counts = np.asarray([by_seed[s] for s in sorted(by_seed)]).T
    rng = np.random.default_rng(seed)
    selection = rng.integers(len(sums), size=(draws, len(sums)))
    deltas = sums[selection].sum(1) / counts[selection].sum(1)
    return {"delta_regret": float(sums.sum() / counts.sum()),
            "ci95": np.quantile(deltas, [0.025, 0.975]).tolist(), "maps": len(sums)}


def evaluate(roots, rankers, args, device):
    records = measure(roots, rankers, args.batch, device)
    comparisons = {}
    for name in records:
        references = ["strategist"] if name not in ("strategist", "oracle") else []
        if name in ("direct", "slow") and "imitation" in records:
            references.append("imitation")
        if name in ("exact", "slow", "direct_masked") and "direct" in records:
            references.append("direct")
        if name == "direct" and "prior" in records:
            references.append("prior")
        if name == "slow_masked":
            references.append("slow")
        if name in ("direct_masked", "slow_masked") and "strategist_five" in records:
            references.append("strategist_five")
        for reference in references:
            comparisons[f"{name}_vs_{reference}"] = paired_regret(
                roots, records[name], records[reference], args.bootstrap_draws, args.seed)
    return {"arms": {name: averages(rows) for name, rows in records.items()}, "paired": comparisons}


def fit(ranker, training, validation, args, device):
    optimizer = torch.optim.AdamW((p for p in ranker.parameters() if p.requires_grad), lr=args.lr)
    batches = sample_batches(training, args.batch, args.seed)
    best_key, best_step, best_state = None, None, None
    history = []
    for step, roots in enumerate(islice(batches, args.updates), 1):
        ranker.train()
        batch = collate(roots, device)
        loss = training_loss(ranker, batch, args.latent_weight)
        if not loss.isfinite().item():
            raise ValueError(f"nonfinite {ranker.variant} loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(ranker.parameters(), 3.0, error_if_nonfinite=True)
        optimizer.step()
        if step % args.eval_every and step != args.updates:
            continue
        ranker.eval()
        records = measure(validation, {ranker.variant: ranker}, args.batch, device)[ranker.variant]
        metrics = averages(records)
        key = ((metrics["imitation_nll"], metrics["regret"]) if ranker.variant == "imitation"
               else (metrics["regret"], metrics["pairwise_nll"] or 0))
        history.append({"step": step, "batch_loss": loss.item(), **metrics})
        if best_key is None or key < best_key:
            best_key, best_step, best_state = key, step, copy.deepcopy(ranker.state_dict())
    ranker.load_state_dict(best_state)
    return {"selected_update": best_step, "history": history}


def write_checkpoint(directory, ranker, digest, training, validation, fit_info, game_mode):
    path = directory / f"{ranker.variant}.pt"
    payload = {"schema": SCHEMA, "variant": ranker.variant, "backbone_digest": digest,
               "state": {key: tensor.cpu() for key, tensor in ranker.state_dict().items()},
               "train_seeds": training, "validation_seeds": validation,
               "selected_update": fit_info["selected_update"], "game_mode": game_mode}
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as pending:
        temp = Path(pending.name)
    try:
        torch.save(payload, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return str(path)


def seeds(roots):
    return sorted({root.seed for root in roots})


def ids(roots):
    return {root.id for root in roots}


def train(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, metadata = load_portfolio(args.backbone, device)
    model.requires_grad_(False)
    digest = backbone_digest(model)
    prior_maps = set(metadata["train_seeds"]) | set(metadata.get("validation_seeds", ()))
    prior = load_ranker(args.warm_start, model) if args.warm_start else None
    if prior is not None:
        if prior.variant != "direct":
            raise ValueError("the warm-start checkpoint must be a direct ranker")
        prior_maps.update(prior.train_seeds | prior.validation_seeds)
    training = read_split(model, args.train, args.encode_batch, game_mode=args.game_mode)
    training_seeds = seeds(training)
    validation = read_split(model, args.validation, args.encode_batch,
                            set(training_seeds) | (prior.train_seeds | prior.validation_seeds if prior else set()),
                            ids(training), args.game_mode)
    validation_seeds = seeds(validation)
    decisive_counts = {name: sum(int(root.values.max() > root.values.min()) for root in roots)
                       for name, roots in (("training", training), ("validation", validation))}
    for name, count in decisive_counts.items():
        if not count:
            raise ValueError(f"the {name} split has no non-tied outcomes")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "slow.pt").exists():
        raise ValueError("use a fresh output directory to avoid reusing a slow checkpoint across gate decisions")
    rankers, fits = {}, {}
    for variant in ("direct", "imitation", "exact"):
        torch.manual_seed(args.seed)
        ranker = ranker_for(model, variant)
        if variant == "direct" and prior is not None:
            ranker.load_state_dict(prior.state_dict())
        rankers[variant] = ranker
        fits[variant] = fit(ranker, training, validation, args, device)
    if prior is not None:
        rankers["prior"] = prior
    validation_report = evaluate(validation, rankers, args, device)
    exact_delta = validation_report["paired"]["exact_vs_direct"]
    slow_enabled = exact_delta["delta_regret"] < 0
    if slow_enabled:
        torch.manual_seed(args.seed)
        rankers["slow"] = ranker_for(model, "slow")
        rankers["slow"].critic.load_state_dict(rankers["exact"].critic.state_dict())
        fits["slow"] = fit(rankers["slow"], training, validation, args, device)
        validation_report = evaluate(validation, rankers, args, device)
    checkpoints = {
        name: write_checkpoint(
            args.output, ranker, digest,
            sorted(set(training_seeds) | prior.train_seeds) if name == "direct" and prior is not None else training_seeds,
            sorted(set(validation_seeds) | prior.validation_seeds) if name == "direct" and prior is not None else validation_seeds,
            fits[name], args.game_mode,
        )
        for name, ranker in rankers.items() if name in fits
    }
    report = {"schema": SCHEMA, "backbone": str(args.backbone), "backbone_digest": digest,
              "game_mode": args.game_mode, "warm_start": str(args.warm_start) if prior is not None else None,
              "train": {"path": str(args.train), "seeds": training_seeds, "roots": len(training),
                        "decisive_roots": decisive_counts["training"]},
              "validation": {"path": str(args.validation), "seeds": validation_seeds, **validation_report},
              "backbone_training_maps": sorted(metadata["train_seeds"]),
              "backbone_validation_maps": sorted(metadata.get("validation_seeds", ())),
              "validation_maps_seen_by_backbone": sorted(set(validation_seeds) & prior_maps),
              "training": {"seed": args.seed, "updates": args.updates, "batch": args.batch,
                           "eval_every": args.eval_every, "lr": args.lr, "device": args.device,
                           "slow_reply_mse_weight": args.latent_weight},
              "bootstrap": {"unit": "map", "estimate": "root-weighted regret difference",
                            "sign": "contender minus reference, negative favors contender",
                            "draws": args.bootstrap_draws, "seed": args.seed},
              "slow_gate": {"criterion": "exact mean validation regret below direct mean validation regret",
                            "trained": slow_enabled, **exact_delta},
              "checkpoints": checkpoints, "fits": fits}
    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.test is not None:
        blocked_seeds = set(training_seeds) | set(validation_seeds) | prior_maps
        blocked_ids = ids(training) | ids(validation)
        test = read_split(model, args.test, args.encode_batch, blocked_seeds, blocked_ids, args.game_mode)
        result = evaluate(test, rankers, args, device)
        report["test"] = {"path": str(args.test), "seeds": seeds(test), **result}
        report["phase_gate"] = {"criterion": "test regret improves by at least 0.02 over expanded Strategist "
                                 "and the paired 95% interval excludes zero",
                                "minimum_improvement": KEEP_MARGIN, "retain": {}}
        for name in ("direct", "slow"):
            if name in rankers:
                paired = result["paired"][f"{name}_vs_strategist"]
                report["phase_gate"]["retain"][name] = (paired["delta_regret"] <= -KEEP_MARGIN
                                                        and paired["ci95"][1] < 0)
        summary_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"summary": str(summary_path), "checkpoints": checkpoints, "slow_gate": report["slow_gate"]}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, type=Path)
    parser.add_argument("--game-mode", choices=tuple(GAME_MODES), default="domination")
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", "--val", required=True, type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", type=positive_int, default=320)
    parser.add_argument("--eval-every", type=positive_int, default=40)
    parser.add_argument("--batch", type=positive_int, default=32)
    parser.add_argument("--encode-batch", type=positive_int, default=12)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--bootstrap-draws", type=positive_int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--latent-weight", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.seed < 0 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--seed must be nonnegative and --lr must be finite and positive")
    if not np.isfinite(args.latent_weight) or args.latent_weight <= 0:
        parser.error("--latent-weight must be finite and positive")
    train(args)


if __name__ == "__main__":
    main()
