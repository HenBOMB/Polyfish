"""Train shared masked reconstruction and exact-replay sequence scoring."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_actor_search import require_device
from world_pilot_graph import BOARD
from world_pilot_latent_proposals import END_TURN, NO_OPTION, SIDE, STEP
from world_pilot_sequence_data import SOURCES, Sequences, sha256
from world_pilot_sequence_model import (
    END, FOLLOWUPS, PAD, SCHEMA, VOCAB, WIDTH, SequenceGenerator, _codes_sha256,
    save_sequence_checkpoint,
)
from world_pilot_sequence_train import coherent_rows, shuffled


STOP, INACTIVE, MASK = PAD, VOCAB, VOCAB + 1
ACTION_INPUT_PARAMETERS = {"id": {"draft.weight"}, "structured_v1": {"action_input.weight", "action_input.bias"}}
SCORER_PARAMETERS = {"local_error.weight", "local_error.bias", "energy.weight", "energy.bias"}
ACTION_INPUT_WIDTH = 89
GATE_PAIR = 0.70
GATE_LOCAL = 0.55
CLEAN_PERIOD, CLEAN_OFFSET = 8, 7


def canonical(ids):
    stop = ids >= END
    earlier = F.pad(stop[:, :-1], (1, 0), value=False).cumsum(1) > 0
    return torch.where(earlier, INACTIVE, torch.where(stop, STOP, ids))


def duplicate(draft, root, catalog):
    codes = catalog[draft.clamp(0, END - 1)]
    equal = (draft[:, :, None] == draft[:, None, :]).tril(diagonal=-1).any(-1)
    same_root = (codes == root[:, None]).all(-1)
    return (draft < END) & (equal | same_root)


def structured_action_table(codes):
    """Precompute catalog features and source/destination gather indices for both staged models."""
    family, source, dest, option = codes[:END].unbind(-1)
    tiles = torch.stack((source, dest), dim=-1)
    has_tile = tiles < BOARD
    has_option = option < NO_OPTION
    xy = torch.stack((tiles % SIDE, tiles // SIDE), dim=-1)
    coords = xy.masked_fill(~has_tile[..., None], 0).float() / (SIDE - 1)
    delta = (xy[:, 1] - xy[:, 0]).masked_fill(~has_tile.all(-1, keepdim=True), 0).float() / (SIDE - 1)
    geometry = torch.cat((
        F.one_hot(family, num_classes=12), coords.flatten(1), delta,
        (option.float() / NO_OPTION).masked_fill(~has_option, 0)[:, None], has_option[:, None], has_tile,
    ), dim=1)
    geometry = F.pad(geometry, (0, 3, 0, MASK + 1 - END))
    geometry[MASK, 22] = 1
    geometry[END:STOP + 1, 23] = 1
    geometry[INACTIVE, 24] = 1
    return geometry, F.pad(tiles, (0, 0, 0, MASK + 1 - END), value=BOARD)


class MaskedSequence(SequenceGenerator):
    kind = "masked"

    def __init__(self, action_representation="id"):
        super().__init__()
        if action_representation not in ACTION_INPUT_PARAMETERS:
            raise ValueError(f"unknown staged action representation {action_representation!r}")
        self.action_representation = action_representation
        # Encoder-specific random draws must leave the scorer heads and training RNG aligned.
        with torch.random.fork_rng(devices=[]):
            if action_representation == "id":
                self.draft = nn.Embedding(VOCAB + 2, WIDTH)
                nn.init.normal_(self.draft.weight, std=0.02)
                with torch.no_grad():
                    self.draft.weight[MASK].zero_()
            else:
                self.action_input = nn.Linear(ACTION_INPUT_WIDTH, WIDTH)
                geometry, indices = structured_action_table(self.codes)
                self.register_buffer("action_geometry", geometry, persistent=False)
                self.register_buffer("action_tiles", indices, persistent=False)

    def structured_features(self, h, draft):
        """Gather observed starting-board tile features with a zero row for missing tiles."""
        tiles = F.pad(h.detach().flatten(2), (0, 1))
        indices = self.action_tiles[draft].flatten(1)[:, None].expand(-1, tiles.shape[1], -1)
        local = tiles.gather(2, indices).transpose(1, 2).reshape(*draft.shape, 2 * tiles.shape[1])
        return torch.cat((self.action_geometry[draft].to(h.dtype), local), dim=-1)

    def action_embedding(self, h, draft):
        if self.action_representation == "id":
            return self.draft(draft)
        return self.action_input(self.structured_features(h, draft))

    def forward(self, h, z, goal, root, draft):
        logits = self.logits(*self.features(h, z, goal, root, self.action_embedding(h, draft)))
        logits[..., END] = -1e4
        return logits


class SequenceScorer(MaskedSequence):
    kind = "sequence_scorer"

    def __init__(self, action_representation="id"):
        super().__init__(action_representation)
        self.local_error = nn.Linear(WIDTH + 1, 1)
        self.energy = nn.Linear(WIDTH, 1)

    def forward(self, h, z, goal, root, draft):
        x, _ = self.features(h, z, goal, root, self.action_embedding(h, draft))
        repeat = duplicate(draft, root, self.codes).to(x.dtype)
        local = self.local_error(torch.cat((x, repeat[..., None]), -1)).squeeze(-1)
        active = draft < END
        pool = (x * active[..., None]).sum(1) / active.sum(1, keepdim=True).clamp_min(1)
        max_local = local.masked_fill(~active, -1e4).amax(1)
        energy = self.energy(pool).squeeze(-1) + torch.where(active.any(1), F.softplus(max_local), 0)
        return local, energy


def calibration_features(local, energy, draft, root, catalog):
    repeat = duplicate(draft, root, catalog)
    first = repeat & (repeat.cumsum(1) == 1)
    position = torch.eye(FOLLOWUPS, device=draft.device).expand(len(draft), -1, -1)
    local_features = torch.cat((local[..., None], repeat[..., None], first[..., None], position), -1)
    energy_features = torch.stack((energy, repeat.sum(1), repeat.any(1)), -1)
    return local_features, energy_features


class CalibratedScorer(nn.Module):
    def __init__(self, base, calibration, device="cpu"):
        super().__init__()
        self.base = base
        for key in ("local", "energy", "bias"):
            self.register_buffer(key, torch.tensor(calibration[key], dtype=torch.float32, device=device))

    def forward(self, h, z, goal, root, draft):
        local, energy = self.base(h, z, goal, root, draft)
        x, y = calibration_features(local, energy, draft, root, self.base.codes)
        return x @ self.local + self.bias, y @ self.energy


def verify_checkpoint(saved, model, backbone_digest):
    if saved.get("schema") != SCHEMA:
        raise ValueError("incompatible staged sequence checkpoint")
    if saved.get("tactical_codes_sha256") != _codes_sha256(model):
        raise ValueError("staged checkpoint vocabulary differs")
    if backbone_digest is not None and saved.get("backbone_sha256") != backbone_digest:
        raise ValueError("staged checkpoint encodes a different backbone")


def load_staged(path, device="cpu", backbone_digest=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cls = {"masked": MaskedSequence, "sequence_scorer": SequenceScorer}.get(saved.get("kind"))
    if cls is None:
        raise ValueError("incompatible staged sequence checkpoint")
    model = cls(saved.get("action_representation", "id"))
    verify_checkpoint(saved, model, backbone_digest)
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


def initialize_staged(model, path, backbone_digest, reset_action_input=False):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    verify_checkpoint(saved, model, backbone_digest)
    scoring = model.kind == "sequence_scorer"
    allowed = {"masked"} if scoring else {"generator", "masked"}
    if saved.get("kind") not in allowed:
        raise ValueError(f"incompatible initialization for {model.kind}; expected {', '.join(sorted(allowed))}")
    expected_missing = SCORER_PARAMETERS.copy() if scoring else set()
    action_params = ACTION_INPUT_PARAMETERS[model.action_representation]
    state = saved["state"]
    if saved["kind"] == "generator":
        expected_missing.update(action_params)
    else:
        previous = saved.get("action_representation", "id")
        previous_params = ACTION_INPUT_PARAMETERS.get(previous)
        if previous_params is None or not previous_params.issubset(state):
            raise ValueError("invalid action representation in the initialization checkpoint")
        if reset_action_input:
            state = {name: tensor for name, tensor in state.items() if name not in previous_params}
            expected_missing.update(action_params)
        elif previous != model.action_representation:
            raise ValueError("changing the checkpoint action representation requires --reset-action-input")
    missing, extra = model.load_state_dict(state, strict=False)
    if set(missing) != expected_missing or extra:
        raise ValueError(f"unexpected parameters in the initialization checkpoint for {model.kind}")
    if reset_action_input:
        # Paired runs start with identical predictions and learn their input weights from step one.
        for name in action_params:
            nn.init.zeros_(model.get_parameter(name))


def model_input(batch):
    return batch.h, batch.z, batch.goal, batch.root


def mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


@torch.inference_mode()
def decode_staged(model, h, z, goal, root, *, passes=0, scorer=None, unguided=False):
    inputs = h, z, goal, root
    all_masked = torch.full((len(root), FOLLOWUPS), MASK, dtype=torch.long, device=root.device)
    draft = canonical(model(*inputs, all_masked).argmax(-1)).masked_fill(root[:, :1] == 10, INACTIVE)
    for _ in range(passes):
        suspicious = duplicate(draft, root, model.codes) if scorer is None else scorer(*inputs, draft)[0] > 0
        suspicious &= draft < END
        logits = model(*inputs, draft.masked_fill(suspicious, MASK))
        ranked = logits[..., :END].topk(3, dim=-1).indices
        candidates = [torch.where(suspicious, ranked[..., i], draft) for i in range(3)]
        if unguided or scorer is None:
            draft = candidates[0]
        else:
            _, energy = scorer(*inputs, draft)
            for candidate in candidates:
                _, revised = scorer(*inputs, candidate)
                better = revised < energy
                draft = torch.where(better[:, None], candidate, draft)
                energy = torch.where(better, revised, energy)
    energy = None if scorer is None else scorer(*inputs, draft)[1]
    return draft.clamp_max(STOP), energy


def masked_loss(model, batch, rng, partial, force_all=False, force_partial=False):
    target = canonical(batch.target)
    active = (target != INACTIVE) & (batch.root[:, :1] != 10)
    slots = torch.arange(FOLLOWUPS, device=target.device)[None]
    noise = torch.rand(target.shape, generator=rng).to(target.device)
    mode = torch.rand((len(target), 1), generator=rng).to(target.device)
    count = torch.where(mode < 0.5, 1, 2)
    sampled = noise.masked_fill(~active, 2).argsort(1).argsort(1) < count
    natural = (batch.invalid > 0)[:, None]
    draft = canonical(batch.draft)
    changed = (draft != target) | (slots == batch.invalid[:, None] - 1)
    context = torch.where(natural, draft, target)
    subset = torch.where(natural, changed | (sampled & (mode > 0.6)), sampled)
    use_all = (not partial or force_all) | (mode < 0.45)
    mask = sampled if force_partial else use_all | subset
    inputs = context.masked_fill(mask, MASK)
    logits = model(*model_input(batch), inputs)
    selected = active & mask
    action = F.cross_entropy(logits.transpose(1, 2), target.clamp_max(STOP), reduction="none")
    exact_legal = batch.legal.masked_fill(batch.legal == END, STOP)
    allowed = logits.gather(-1, exact_legal.clamp_max(STOP)).masked_fill(exact_legal >= VOCAB, -1e4)
    # Terminal and short records supervise the sequence stop at their final recorded decision.
    legal_cost = logits.logsumexp(-1) - allowed.logsumexp(-1)
    loss = mean(action + 0.5 * legal_cost, selected)
    accuracy = mean((logits.argmax(-1) == target).float(), selected)
    return loss, accuracy, selected.sum()


def score_pairs(batch, rng, allow_natural):
    good = canonical(batch.target)
    natural = canonical(batch.draft)
    active = good < END
    # A previous action or a nearby corpus action is a realistic high-score wrong candidate.
    choices = torch.roll(good, 1, 1)
    other = torch.roll(good, 1, 0)
    noise = torch.rand(good.shape, generator=rng).to(good.device)
    sampled = torch.randint(0, END, good.shape, generator=rng).to(good.device)
    candidate = torch.where((noise > 0.6) & (choices < END), choices,
                            torch.where((noise > 0.24) & (other < END), other, sampled))
    wrong = active & ~(candidate[:, :, None] == batch.legal).any(-1)
    priority = torch.rand(good.shape, generator=rng).to(good.device)
    changed_slot = priority.masked_fill(~wrong, -1).argmax(1)
    slots = torch.arange(FOLLOWUPS, device=good.device)[None]
    changed = slots == changed_slot[:, None]
    bad = torch.where(changed, candidate, good)
    length = active.sum(1)
    nat_slot = batch.invalid - 1
    nat_token = natural.gather(1, nat_slot.clamp(0, FOLLOWUPS - 1)[:, None]).squeeze(1)
    eligible = ((batch.invalid > 0) & (batch.invalid <= FOLLOWUPS) & (nat_token < END)
                & ((natural < END).sum(1) == length))
    use_natural = eligible & allow_natural
    bad = torch.where(use_natural[:, None], natural, bad)
    valid = (batch.root[:, 0] != 10) & (use_natural | wrong.any(1))
    return good, bad, torch.where(use_natural, nat_slot, changed_slot), valid


def scoring_loss(model, batch, rng, allow_natural, balanced_local=False):
    good, bad, fault, valid = score_pairs(batch, rng, allow_natural)
    inputs = model_input(batch)
    positive, good_energy = model(*inputs, good)
    negative, bad_energy = model(*inputs, bad)
    slots = torch.arange(FOLLOWUPS, device=good.device)[None]
    local_good = mean(F.softplus(positive), (good < END) & valid[:, None])
    failure = (slots == fault[:, None]) & valid[:, None]
    prefix = (slots < fault[:, None]) & valid[:, None]
    if balanced_local:
        local_bad = mean(F.softplus(-negative), failure) + 0.5 * mean(F.softplus(negative), prefix)
    else:
        local_bad = mean(F.binary_cross_entropy_with_logits(negative, failure.float(), reduction="none"),
                         failure | prefix)
    rank = mean(F.softplus(1 + good_energy - bad_energy), valid)
    accurate = mean((good_energy < bad_energy).float(), valid)
    return rank + local_good + local_bad, accurate, valid.sum()


def clean_rows(data, scoring):
    rows = ((data["kind"] == SOURCES.index("model_repair")) & (data["invalid"] == -1)
            & (data["draft"] == data["target"]).all(1) & (data["root"][:, 0] != 10))
    if scoring:
        rows &= (data["target"] < END).any(1)
    return torch.where(rows)[0]


def preservation_loss(model, batch):
    draft = canonical(batch.draft)
    active = draft < END
    local, energy = model(*model_input(batch), draft)
    loss = mean(F.softplus(local), active) + F.relu(energy).mean()
    untouched = ((local <= 0) | ~active).all(1) & (energy <= 0)
    return loss, untouched.float().mean(), untouched.numel()


def natural_failure_strata(data, rows, catalog):
    """Keep replay-verified faults and derive coordinate hints from their legal prefixes."""
    invalid = data["invalid"][rows]
    rows = rows[(invalid > 0) & (invalid <= FOLLOWUPS)
                & (data["kind"][rows] == SOURCES.index("model_repair"))
                & (data["root"][rows, 0] != END_TURN)]
    fault = data["invalid"][rows].long() - 1
    draft = data["draft"][rows].long()
    token = draft.gather(1, fault[:, None]).squeeze(1)
    verified = torch.arange(FOLLOWUPS) < fault[:, None]
    target = data["target"][rows]
    same_prefix = ((draft == target) | ~verified).all(1)
    legal = data["legal"][rows, fault]
    illegal = ~(legal == token[:, None]).any(1)
    replacement = target.gather(1, fault[:, None])
    verified_replacement = (legal == replacement).any(1)
    keep = (token >= 0) & (token < END) & same_prefix & illegal & verified_replacement
    rows, fault, draft, token = rows[keep], fault[keep], draft[keep], token[keep]

    failed = catalog[token]
    past = torch.cat((data["root"][rows, None], catalog[draft.clamp(0, END)]), dim=1)
    rank = torch.arange(1, FOLLOWUPS + 2)
    verified = rank[None] <= fault[:, None] + 1
    repeat = ((past == failed[:, None]).all(-1) & verified).any(1)

    # A verified Step moves the unit. An Attack's coordinates alone do not describe its outcome.
    steps = (verified & (past[..., 0] == STEP))[..., None]
    tiles = failed[:, None, 1:3]
    departed = (steps & (past[..., 1, None] == tiles)) * rank[None, :, None]
    arrived = (steps & (past[..., 2, None] == tiles)) * rank[None, :, None]
    last_departure, last_arrival = departed.amax(1), arrived.amax(1)
    vacated = ~repeat & (failed[:, 1] < BOARD) & (last_departure[:, 0] > last_arrival[:, 0])
    conflict = ~repeat & (failed[:, 2] < BOARD) & (last_arrival[:, 1] > last_departure[:, 1])
    other = ~(repeat | vacated | conflict)
    flags = torch.stack((repeat, other, vacated, conflict), dim=1)
    return rows, fault, flags


def balanced_natural_batches(data, rows, catalog, batch_size, updates, rng):
    rows, faults, flags = natural_failure_strata(data, rows, catalog)
    depths = faults.unique()
    if not len(depths):
        raise ValueError("the natural training corpus has no verified failures for balanced sampling")
    # Visit observed depths in equal proportions, with a seeded choice for any remainder.
    depth_order = depths[torch.randperm(len(depths), generator=rng)]
    pooled = depth_order[torch.arange(batch_size * updates) % len(depths)]
    scheduled = torch.empty_like(pooled)
    names = ("duplicate", "other_nonduplicate", "vacated_source_hint", "destination_conflict_hint")
    nonduplicate_mass = {"other_nonduplicate": 1., "coordinate_conflict": 2.}
    masses = torch.tensor(list(nonduplicate_mass.values()))
    duplicate_scale, duplicate_cap = 0.5, 0.05
    by_slot = {}
    for fault in range(FOLLOWUPS):
        candidates = torch.where(faults == fault)[0]
        positions = torch.where(pooled == fault)[0]
        local_flags = flags[candidates]
        if len(positions):
            category = torch.where(local_flags[:, 0], 0, torch.where(local_flags[:, 1], 1, 2))
            counts = torch.bincount(category, minlength=3)
            duplicate_share = (duplicate_scale * counts[0] / len(candidates)).clamp(max=duplicate_cap)
            remaining = masses * (counts[1:] > 0)
            remaining = remaining * (1 - duplicate_share) / remaining.sum().clamp_min(1)
            category_mass = torch.cat((duplicate_share[None], remaining))
            weights = category_mass[category] / counts[category]
            picks = torch.multinomial(weights, len(positions), replacement=True, generator=rng)
            scheduled[positions] = rows[candidates[picks]]
            sampled_flags = local_flags[picks]
        else:
            sampled_flags = local_flags[:0]
        by_slot[str(fault + 1)] = {
            "available": {"total": len(candidates), **dict(zip(names, local_flags.sum(0).tolist()))},
            "sampled": {"total": len(positions), **dict(zip(names, sampled_flags.sum(0).tolist()))},
        }
    report = {"verified_paths": len(rows), "scheduled_batches": updates, "nonduplicate_mass": nonduplicate_mass,
              "duplicate_share_scale": duplicate_scale, "duplicate_share_cap": duplicate_cap,
              "by_first_error_slot": by_slot}
    return iter(scheduled.reshape(updates, batch_size)), report


@torch.inference_mode()
def evaluate_scorer(model, data, device, batch_size):
    model.eval()
    rows = torch.where((data.data["invalid"] > 0) & (data.data["invalid"] <= FOLLOWUPS))[0]
    paired, local, length, maps, positive, negative = [], [], [], [], [], []
    for selected in rows.split(batch_size):
        batch = data.batch(selected, device)
        good, bad = canonical(batch.target), canonical(batch.draft)
        fault = batch.invalid - 1
        good_length = (good < END).sum(1)
        valid = ((bad < END).sum(1) == good_length) & (fault < good_length)
        local_scores, bad_energy = model(*model_input(batch), bad)
        _, good_energy = model(*model_input(batch), good)
        top = local_scores.masked_fill(bad >= END, -1e4).argmax(1)
        paired.extend((bad_energy[valid] > good_energy[valid]).tolist())
        local.extend((top[valid] == fault[valid]).tolist())
        length.extend(good_length[valid].tolist())
        positive.extend(good_energy[valid].tolist())
        negative.extend(bad_energy[valid].tolist())
        maps.extend(data.seed_by_path[selected.numpy()][valid.cpu().numpy()].tolist())
    if not paired:
        raise ValueError("no length-matched held-out natural errors")
    maps, paired, local, length = map(np.asarray, (maps, paired, local, length))
    rng = np.random.default_rng(78210)
    unique = np.unique(maps)
    counts = np.asarray([[sum(maps == seed), paired[maps == seed].sum(), local[maps == seed].sum()]
                         for seed in unique])
    draws = counts[rng.integers(len(counts), size=(2000, len(counts)))].sum(1)
    interval = np.quantile(draws[:, 1:] / draws[:, :1], [0.025, 0.975], axis=0).T.tolist()
    auc = {}
    for count in np.unique(length):
        mask = length == count
        valid_energy = np.sort(np.asarray(positive)[mask])
        broken_energy = np.asarray(negative)[mask]
        auc[str(count)] = float((np.searchsorted(valid_energy, broken_energy, "left")
                                 + np.searchsorted(valid_energy, broken_energy, "right")).mean()
                                / (2 * len(valid_energy)))
    pair, pos = paired.mean().item(), local.mean().item()
    return {"pairs": len(paired), "maps": len(unique), "pair_rank": pair, "first_error_top1": pos,
            "pair_interval_95": interval[0], "local_interval_95": interval[1], "auc_by_length": auc,
            "gate": pair >= GATE_PAIR and pos >= GATE_LOCAL and interval[0][0] > 0.5}


def fit(args):
    require_device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    split = json.loads(args.split.read_text())
    if len(set(split["train"] + split["validation"] + split["test"])) != sum(map(len, split.values())):
        raise ValueError("staged training split has overlapping maps")
    reference = split if args.reference_split is None else json.loads(args.reference_split.read_text())
    if not set(reference["train"]).issubset(split["train"]) or reference["validation"] != split["validation"]:
        raise ValueError("reference features need a subset of training maps and the same validation maps")
    digest = sha256(args.backbone)
    train = Sequences(args.features / "train", digest, reference["train"])
    natural = Sequences(args.natural / "train", digest, split["train"])
    mode = args.mode
    scoring = mode.startswith("score")
    if scoring:
        model = SequenceScorer(args.action_representation)
        dev = Sequences(args.validation_natural / "validation", digest, split["validation"])
    else:
        model = MaskedSequence(args.action_representation)
        dev = Sequences(args.features / "validation", digest, reference["validation"])
    initialize_staged(model, args.init, digest, args.reset_action_input)
    model.to(args.device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = torch.Generator().manual_seed(args.data_seed)
    masks = torch.Generator().manual_seed(args.data_seed + 1)
    indices = coherent_rows(train)
    eligible = natural.data["invalid"] > 0
    length_matched = mode == "score_length_matched"
    if length_matched:
        eligible &= (natural.data["target"] < END).all(1) & (natural.data["draft"] < END).all(1)
    repairs = torch.where(eligible)[0]
    base = iter(shuffled(indices, rng, args.batch))
    if args.balanced_natural:
        updates = args.steps // 4
        if length_matched:
            updates = args.steps - ((args.steps + CLEAN_PERIOD - CLEAN_OFFSET) // CLEAN_PERIOD
                                    if args.preserve_clean else 0)
        natural_rng = torch.Generator().manual_seed(args.data_seed + 4)
        extra, strata = balanced_natural_batches(natural.data, repairs, model.codes.cpu(),
                                                  args.batch, updates, natural_rng)
    else:
        extra = iter(shuffled(repairs, rng, args.batch))
    history, losses, accuracies = [], [], []
    clean_losses, clean_accuracies = [], []
    if args.preserve_clean:
        clean = clean_rows(natural.data, scoring)
        if not len(clean):
            raise ValueError("the natural training corpus has no verified clean drafts for preservation")
        clean_rng = torch.Generator().manual_seed(args.data_seed + 2)
        clean_masks = torch.Generator().manual_seed(args.data_seed + 3)
        clean_batches = iter(shuffled(clean, clean_rng, args.batch))
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    for step in range(1, args.steps + 1):
        preserving = args.preserve_clean and step % CLEAN_PERIOD == CLEAN_OFFSET
        if preserving:
            rows = next(clean_batches, None)
            if rows is None:
                clean_batches = iter(shuffled(clean, clean_rng, args.batch))
                rows = next(clean_batches)
            batch = natural.batch(rows, args.device)
        elif length_matched or step % 4 == 0:
            rows = next(extra, None)
            if rows is None:
                if args.balanced_natural:
                    raise RuntimeError("balanced natural batch schedule exhausted")
                extra = iter(shuffled(repairs, rng, args.batch))
                rows = next(extra)
            batch = natural.batch(rows, args.device)
        else:
            rows = next(base, None)
            if rows is None:
                base = iter(shuffled(indices, rng, args.batch))
                rows = next(base)
            batch = train.batch(rows, args.device)
        if preserving and scoring:
            loss, accuracy, _ = preservation_loss(model, batch)
        elif preserving:
            loss, accuracy, _ = masked_loss(model, batch, clean_masks, True, force_partial=True)
        elif scoring:
            loss, accuracy, _ = scoring_loss(model, batch, masks, mode != "score_synthetic", length_matched)
        else:
            loss, accuracy, _ = masked_loss(model, batch, masks, mode == "masked")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        if preserving:
            clean_losses.append(loss.detach())
            clean_accuracies.append(accuracy.detach())
        else:
            losses.append(loss.detach())
            accuracies.append(accuracy.detach())
        if step % args.eval_every == 0 or step == args.steps:
            entry = {"step": step, "seconds": perf_counter() - started,
                     "train_loss": torch.stack(losses).mean().item() if losses else None,
                     "train_accuracy": torch.stack(accuracies).mean().item() if accuracies else None}
            losses, accuracies = [], []
            if args.preserve_clean:
                entry["preservation"] = {"batches": len(clean_losses),
                                         "loss": torch.stack(clean_losses).mean().item() if clean_losses else None,
                                         "accuracy": torch.stack(clean_accuracies).mean().item() if clean_accuracies else None}
                clean_losses, clean_accuracies = [], []
            with torch.inference_mode():
                model.eval()
                if scoring:
                    entry["validation"] = evaluate_scorer(model, dev, args.device, args.batch)
                else:
                    check = torch.Generator().manual_seed(args.seed + 11)
                    validation_rows = torch.randperm(len(dev), generator=check)[:2048]
                    results = [masked_loss(model, dev.batch(row, args.device), check, False, force_all=True)
                               for row in validation_rows.split(args.batch)]
                    sums = torch.stack([torch.stack((loss * n, accuracy * n, n)) for loss, accuracy, n in results]).sum(0)
                    entry["validation"] = {"all_masked_loss": (sums[0] / sums[2]).item(),
                                           "all_masked_accuracy": (sums[1] / sums[2]).item()}
                model.train()
            print(json.dumps(entry), flush=True)
            history.append(entry)
            save_sequence_checkpoint(model, args.output / f"step_{step:05d}", digest)
            report = {"mode": mode, "init_sha256": sha256(args.init),
                "train_paths": len(indices), "natural_paths": len(repairs), "history": history,
                "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}
            if args.preserve_clean:
                report["clean_paths"] = len(clean)
            if args.balanced_natural:
                report["balanced_natural"] = strata
            (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("masked", "all_masked", "score_synthetic", "score_natural", "score_length_matched"), required=True)
    for option in ("backbone", "features", "natural", "split", "init", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--validation-natural", type=Path)
    parser.add_argument("--reference-split", type=Path, help="frozen map split for the reference teacher features")
    parser.add_argument("--action-representation", choices=ACTION_INPUT_PARAMETERS, default="id")
    parser.add_argument("--reset-action-input", action="store_true",
                        help="zero the draft input weights for a matched representation comparison")
    parser.add_argument("--preserve-clean", action="store_true",
                        help="train on verified unbroken natural drafts in one out of every eight steps")
    parser.add_argument("--balanced-natural", action="store_true",
                        help="balance verified natural failures across slots and favor nonduplicate conflicts")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=19281)
    parser.add_argument("--data-seed", type=int, default=19297)
    parser.add_argument("--lr", type=float, default=0.00015)
    args = parser.parse_args()
    if args.mode.startswith("score") and args.validation_natural is None:
        parser.error("score training requires Rust replay labels on validation maps")
    if args.balanced_natural and args.mode not in {"masked", "score_length_matched"}:
        parser.error("--balanced-natural is available for masked and score_length_matched training")
    if min(args.batch, args.steps, args.eval_every) <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("training budget, batch size, and learning rate must be positive")
    fit(args)


if __name__ == "__main__":
    main()
