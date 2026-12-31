"""Train and test one-move forecasts on exact move forks."""

import argparse
import copy
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_bottom_up import (
    ARM, ECO_UNITS, FIELDS, Readout, batches, decode_loss, labels, load_checkpoint, load_part,
    record, sampler, split_seeds, weighted_mean,
)
from world_pilot_city_head import CITY_FIELD, corrected_fields, load_city_refinement
from world_pilot_common import mlp
from world_pilot_graph import BOARD, OBS, TECH_BEGIN, VISIBILITY
from world_pilot_graph_data import stack
from world_pilot_graph_input import make_model
from world_pilot_graph_train import binary_mask, board, checked_loss_value
from world_pilot_settlements import encode_settlements
from world_pilot_star_head import STAR_SCALE, load_star_readout

FAST_MODULES = ("move_type", "move_source", "move_dest", "move_option",
                "move_fc", "fast", "move_map", "fast_map")
LATE_SPATIAL_PREFIX = "model.blocks.1."
RECONSTRUCTION_WEIGHT = .25
FLAGS = (10, 28, 29, VISIBILITY)  # Road, moved, attacked, visible.
# Action codes follow DecomposedMapper::move_type_to_idx, not the MoveType enum.
ACTIONS = ("none", "attack", "step", "capture", "ability", "summon", "harvest",
           "build", "research", "reward")
STEP = ACTIONS.index("step")
CAPTURE = ACTIONS.index("capture")
RESEARCH = ACTIONS.index("research")
RESOURCE_PLANES = slice(16 * BOARD, 25 * BOARD)
RESOURCE_FIELD = next(i for i, (name, _, _) in enumerate(FIELDS) if name == "resource")
STRUCTURE_FIELD = next(i for i, (name, _, _) in enumerate(FIELDS) if name == "structure")
VILLAGE_STRUCTURE = 2  # StructureType::Village in the categorical feature encoding.
RUIN_PLANE = 44  # Existing observed ruin flag in the Rust pilot frame.
CONTROLS = ("forecast", "no_change", "shuffled", "exact_readout")


class SpatialRoutes(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = mlp(128, 96, 64)
        self.refine = nn.Conv2d(32, 32, 3, padding=1, bias=False)
        nn.init.zeros_(self.message[-1].weight)
        nn.init.zeros_(self.message[-1].bias)
        nn.init.zeros_(self.refine.weight)

    def forward(self, model, h, moves):
        src, dst = moves[:, 1], moves[:, 2]
        context = torch.cat((model.move_embedding(moves), model.local(h, src), model.local(h, dst)), 1)
        left, right = self.message(context).reshape(-1, 64, 1, 1).chunk(2, 1)
        routed = left * model.tile_plane(src) + right * model.tile_plane(dst)
        return routed + self.refine(routed)


def predict(model, routes, h, z, moves):
    next_h, next_z = model.fast_state(h, z, moves)
    if routes is not None:
        next_h = next_h + routes(model, h, moves)
    return next_h, next_z


@dataclass
class Observed:
    categories: tuple
    flags: torch.Tensor
    hp: torch.Tensor
    economy: torch.Tensor
    tech: torch.Tensor

    def at(self, index):
        return Observed(tuple(t[index] for t in self.categories), self.flags[index], self.hp[index],
                        self.economy[index], self.tech[index])

    def replace(self, index, other):
        for current, updated in zip((*self.categories, self.flags, self.hp, self.economy, self.tech),
                                    (*other.categories, other.flags, other.hp, other.economy, other.tech)):
            current[index] = updated.to(current.dtype)


def join_observed(states):
    cats, *rest = zip(*(tuple(vars(row).values()) for row in states))
    return Observed(tuple(torch.cat(x) for x in zip(*cats)), *(torch.cat(x) for x in rest))


@torch.no_grad()
def prepare(model, frames, device):
    observed, encoded = [], []
    for chunk in batches(frames, 64):
        obs, economy, _ = stack(chunk, device)
        spatial = board(obs)
        observed.append(Observed(labels(spatial), spatial[:, FLAGS], spatial[:, 26].contiguous(),
                                 economy, obs[:, TECH_BEGIN:OBS - 1].contiguous()))
        encoded.append(model.encode_packed(obs)[:2])
    return join_observed(observed), tuple(torch.cat(parts) for parts in zip(*encoded))


def ruin_capture_tile(frame, move):
    tile = move[1]
    if move[0] == CAPTURE and 0 <= tile < BOARD and frame[0][RUIN_PLANE * BOARD + tile] > .5:
        return tile
    return None


def consumed_ruin_frame(frame, tile):
    packed, economy, enemy = frame
    packed = packed.copy()
    packed[RUIN_PLANE * BOARD + tile] = 0
    # The same structure identity is also present in the six categorical planes.
    packed[58 * BOARD + tile:64 * BOARD + tile:BOARD] = 0
    return packed, economy, enemy


def deferred_research_frame(before, after):
    if np.array_equal(before[0][RESOURCE_PLANES], after[0][RESOURCE_PLANES]):
        return after
    packed, economy, enemy = after
    packed = packed.copy()
    packed[RESOURCE_PLANES] = before[0][RESOURCE_PLANES]
    return packed, economy, enemy


class Panel:
    def __init__(self, model, roots, device, *, paired, cache_ruins=False, cache_research=False, keep_frames=False):
        if paired:
            roots = [root for root in roots if len(root.codes) >= 2]
        else:
            roots = [root for root in roots if root.codes]
        if not roots:
            raise ValueError("no eligible move forks")
        self.seeds = np.asarray([root.seed for root in roots])
        self.groups = np.asarray([i for i, root in enumerate(roots) for _ in root.codes])
        codes = np.asarray([code for root in roots for code in root.codes])
        self.codes = torch.as_tensor(codes, device=device)
        self.owners = torch.as_tensor(self.groups, device=device)
        starts = [root.before for root in roots]
        ends = [frame for root in roots for frame in root.after]
        self.before, self.start = prepare(model, starts, device)
        self.after, self.end = prepare(model, ends, device)
        if keep_frames:
            self.start_frames, self.end_frames = starts, ends
        self.ruin_mask = np.zeros(len(self.codes), dtype=bool)
        self.ruin_targets = None
        self.consumption_targets = False
        self.research_mask = codes[:, 0] == RESEARCH
        self.research_targets = None
        self.research_resources_deferred = False
        rows = ((root, code) for root in roots for code in root.codes)
        ruins = [(i, root.before, tile) for i, (root, code) in enumerate(rows)
                 if (tile := ruin_capture_tile(root.before, code)) is not None]
        if ruins:
            self.ruin_mask[[i for i, _, _ in ruins]] = True
            if cache_ruins:
                self.ruin_targets = prepare(model, [consumed_ruin_frame(frame, tile) for _, frame, tile in ruins], device)
        if cache_research:
            moves = ((root.before, after) for root in roots for after in root.after)
            cases = []
            for i, (before, after) in enumerate(moves):
                if self.research_mask[i] and (frame := deferred_research_frame(before, after)) is not after:
                    cases.append((i, frame))
            if cases:
                indices, frames = zip(*cases)
                self.research_targets = (indices, prepare(model, frames, device))

        if paired:
            blocks = np.split(np.arange(len(self.codes)), np.flatnonzero(np.diff(self.groups)) + 1)
            pairs = [(a, b) for block in blocks for a in block for b in block if a != b]
            self.same, self.wrong = np.asarray(pairs).T
            self.other_count = np.bincount(self.same)

    def count(self):
        return {"boards": len(self.seeds), "moves": len(self.codes), "maps": len(set(self.seeds))}

    def consume_ruins(self):
        self.consumption_targets = True
        if self.ruin_targets is not None:
            self.replace_targets(np.flatnonzero(self.ruin_mask), self.ruin_targets)

    def defer_research_resources(self):
        self.research_resources_deferred = True
        if self.research_targets is not None:
            self.replace_targets(*self.research_targets)

    def replace_targets(self, indices, target):
        rows = torch.as_tensor(indices, device=self.codes.device)
        observed, encoded = target
        self.after.replace(rows, observed)
        for current, replacement in zip(self.end, encoded):
            current[rows] = replacement


def decoded(model, readout, h, z, star_readout=None, *, city_refinement=None, settlements=None, units=None):
    raw, economy, tech = model.decode(h, z)
    if star_readout is not None:
        balance = star_readout(z) / STAR_SCALE
        economy = torch.cat((balance[:, None], economy[:, 1:]), dim=1)
    fields = corrected_fields(readout, h, city_refinement if settlements is None else None)
    categories = tuple(settlements.decode() if index == CITY_FIELD and settlements is not None else logits.argmax(1)
                       for index, logits in enumerate(fields))
    hp = raw[:, 26].clamp(0, 1)
    if units is not None:
        kind, owner, hp = units.decode(categories[2], categories[3], hp)
        categories = (*categories[:2], kind, owner, *categories[4:])
    return Observed(categories, raw[:, FLAGS] > 0, hp, economy, tech > 0)


def focus(loss, changed, eligible=None, preserve=0.0):
    if eligible is None and not preserve:
        return weighted_mean(loss, changed) + .35 * loss.mean()
    if eligible is None:
        eligible = torch.ones_like(changed)
    value = weighted_mean(loss, changed & eligible) + .35 * weighted_mean(loss, eligible)
    if preserve:
        value = value + preserve * weighted_mean(loss, ~changed & eligible)
    return value


def preserve_unchanged_loss(error, before, after, known, *, include_changed_moves=False):
    changed = (before != after) & known
    eligible = known & ~changed if include_changed_moves else known
    active = eligible.flatten(1).any(1)
    if not include_changed_moves:
        active = active & ~changed.flatten(1).any(1)
    hardest = error.masked_fill(~eligible, 0).flatten(1).amax(1)
    return weighted_mean(hardest, active)


def training_loss(model, readout, routes, data, picks, preserve, known_tiles_only=False,
                  structure_preserve=0.0, *, star_readout=None, star_weight=0.0,
                  field_preserve=0.0, include_changed_moves=False, resource_recall_weight=0.0,
                  city_refinement=None, city_preserve=0.0, city_margin=None, reconstruction=None,
                  city_site_weight=0.0, city_capture_weight=0.0, rolled=None):
    owners = data.owners[picks]
    start = data.before.at(owners)
    target = data.after.at(picks)
    reconstruction_loss = 0.
    if reconstruction is None:
        starting_h, starting_z = data.start[0][owners], data.start[1][owners]
    else:
        frames, binary = reconstruction
        real_h, real_z, _ = model.encode_packed(frames[0])
        starting_h, starting_z = real_h[:len(picks)], real_z[:len(picks)]
        reconstruction_loss = RECONSTRUCTION_WEIGHT * decode_loss(
            model, lambda h: corrected_fields(readout, h, city_refinement), real_h, real_z, frames, binary)
    moves = data.codes[picks]
    h, z = predict(model, routes, starting_h, starting_z, moves) if rolled is None else rolled
    raw, economy, tech = model.decode(h, z)
    visible = (start.flags[:, 3] > .5) & (target.flags[:, 3] > .5)
    known = visible if known_tiles_only else None
    spatial_loss = 0
    fields = corrected_fields(readout, h, city_refinement)
    for logits, before, after, (name, _, _) in zip(fields, start.categories, target.categories, FIELDS):
        ce = F.cross_entropy(logits, after, reduction="none")
        weight = 1.0 if name in ("unit", "owner") else .35
        spatial_loss = spatial_loss + weight * focus(ce, before != after, known, preserve)
        if name == "structure" and structure_preserve:
            spatial_loss = spatial_loss + structure_preserve * preserve_unchanged_loss(ce, before, after, visible)
        if name == "city" and city_preserve:
            city_error = ce
            if city_margin is not None:
                # Demand a logit margin for preserved owners, including the unowned class.
                truth = F.one_hot(after, logits.size(1)).movedim(-1, 1)
                city_error = F.cross_entropy(logits - city_margin * truth, after, reduction="none")
            spatial_loss = spatial_loss + city_preserve * preserve_unchanged_loss(
                city_error, before, after, visible, include_changed_moves=city_margin is not None)
        if name == "city" and city_site_weight:
            settlement = (target.categories[STRUCTURE_FIELD] == VILLAGE_STRUCTURE) | (after != 0)
            truth = F.one_hot(after, logits.size(1)).movedim(-1, 1)
            error = F.cross_entropy(logits - 2. * truth, after, reduction="none")
            off_site = preserve_unchanged_loss(error, before, after, visible & ~settlement,
                                               include_changed_moves=True)
            on_site = preserve_unchanged_loss(error, before, after, visible & settlement,
                                              include_changed_moves=True)
            spatial_loss = spatial_loss + city_site_weight * (off_site + on_site)
        if name == "city" and city_capture_weight:
            tiles = torch.arange(BOARD, device=moves.device).reshape(1, 11, 11)
            action_site = (moves[:, 0, None, None] == CAPTURE) & (moves[:, 1, None, None] == tiles)
            changed = before != after
            eligible = visible & action_site
            truth = F.one_hot(after, logits.size(1)).movedim(-1, 1)
            error = F.cross_entropy(logits - 2. * truth, after, reduction="none")
            # Balance real city transfers and non-city captures independently.
            spatial_loss = spatial_loss + city_capture_weight * (
                weighted_mean(error, eligible & changed) + weighted_mean(error, eligible & ~changed))
        if name == "resource" and field_preserve:
            spatial_loss = spatial_loss + field_preserve * preserve_unchanged_loss(
                ce, before, after, visible, include_changed_moves=include_changed_moves)
        if name == "resource" and resource_recall_weight:
            spatial_loss = spatial_loss + resource_recall_weight * weighted_mean(ce, (before != after) & visible)
    flag_loss = F.binary_cross_entropy_with_logits(raw[:, FLAGS], target.flags, reduction="none")
    unit = target.categories[2] != 0
    flag_eligible = None
    if known is not None:
        unit = unit & known
        # Keep road and unit-status labels on known tiles and drop the visibility target.
        flag_eligible = torch.stack((known, known, known, torch.zeros_like(known)), dim=1)
    hp_loss = focus(F.smooth_l1_loss(raw[:, 26], target.hp, beta=.05, reduction="none"),
                    (start.hp - target.hp).abs() > .002, unit)
    economy_loss = focus(F.smooth_l1_loss(economy, target.economy, beta=.03, reduction="none"),
                         (start.economy - target.economy).abs() > .001)
    tech_error = F.binary_cross_entropy_with_logits(tech, target.tech, reduction="none")
    tech_loss = focus(tech_error, start.tech != target.tech)
    field_loss = z.new_zeros(())
    if field_preserve:
        field_loss = field_preserve * preserve_unchanged_loss(
            tech_error, start.tech, target.tech, torch.ones_like(target.tech, dtype=torch.bool),
            include_changed_moves=include_changed_moves)
    spatial_target = data.end[0][picks]
    # These cached targets stay fixed if the starting encoder is fine-tuned.
    spatial_latent = (F.mse_loss(h, spatial_target) if known is None
                      else weighted_mean((h - spatial_target).square(), known[:, None]))
    latent = .15 * F.mse_loss(z, data.end[1][picks]) + .05 * spatial_latent if rolled is None else 0.
    star_loss = z.new_zeros(())
    if star_weight:
        bank = (target.economy[:, 0] * STAR_SCALE).round()
        center = star_readout.center(z)
        decoded_bank = star_readout.expected_balance(center)
        changed_bank = (start.economy[:, 0] - target.economy[:, 0]).abs() > .001
        # The smooth center guides large errors when the integer distribution is saturated.
        error = .75 * F.smooth_l1_loss(center, bank, beta=.3, reduction="none") + .25 * (decoded_bank - bank).abs()
        star_loss = star_weight * focus(error, changed_bank)
    return (spatial_loss + .6 * focus(flag_loss, start.flags != target.flags, flag_eligible, preserve)
            + hp_loss + 3 * economy_loss + .4 * tech_loss + latent + star_loss + field_loss + reconstruction_loss)


def counts(start, target, guess, moves):
    result = {}

    def add(key, value):
        result[key] = value.flatten(1).sum(1) if value.ndim > 1 else value

    before = [t.flatten(1) for t in start.categories]
    truth = [t.flatten(1) for t in target.categories]
    predicted = [t.flatten(1) for t in guess.categories]
    known = (start.flags[:, 3] > .5) & (target.flags[:, 3] > .5)
    common = known.flatten(1)

    def compare(name, b, a, p, mask):
        changed = (b != a) & mask
        guessed = (b != p) & mask
        correct = (a == p) & changed
        add(name + "_changed", changed)
        add(name + "_guessed", guessed)
        add(name + "_correct", correct)
        add(name + "_false_edits", guessed & ~changed)

    for i, (name, _, _) in enumerate(FIELDS):
        if name in ("unit", "owner"):
            continue
        compare(name, before[i], truth[i], predicted[i], common)
    same_unowned = (before[CITY_FIELD] == 0) & (truth[CITY_FIELD] == 0)
    false_addition = same_unowned & (predicted[CITY_FIELD] != 0) & common
    village = truth[STRUCTURE_FIELD] == VILLAGE_STRUCTURE
    add("city_phantom_edits", false_addition & ~village)
    add("city_premature_captures", false_addition & village)
    structure_noop = result["structure_changed"] == 0
    add("structure_noop_count", structure_noop)
    add("structure_noop_false_edits", result["structure_false_edits"] * structure_noop)
    unit_before = before[2] * 3 + before[3]
    unit_truth = truth[2] * 3 + truth[3]
    unit_guess = predicted[2] * 3 + predicted[3]
    compare("unit", unit_before, unit_truth, unit_guess, common)

    # Success requires the exact new unit state at both endpoints of a step.
    endpoints = moves[:, 1:3].clamp_max(BOARD - 1)
    step = (moves[:, 0] == STEP) & (moves[:, 1:3] < BOARD).all(1) & common.gather(1, endpoints).all(1)
    add("step_count", step)
    add("step_exact", step & (unit_truth == unit_guess).gather(1, endpoints).all(1))

    for i, name in enumerate(("road", "moved", "attacked", "visible")):
        mask = known if i != 3 else torch.ones_like(known)
        if name in ("moved", "attacked"):
            mask = mask & (target.categories[2] != 0)
        compare(name, start.flags[:, i] > .5, target.flags[:, i] > .5, guess.flags[:, i] > .5, mask)
    compare("tech", start.tech > .5, target.tech > .5, guess.tech > .5, torch.ones_like(target.tech).bool())

    health_changed = known & (start.categories[2] == target.categories[2]) & (target.categories[2] > 0)
    health_changed = health_changed & ((start.hp - target.hp).abs() > .002)
    add("hp_count", health_changed)
    add("hp_error", (guess.hp - target.hp).abs() * health_changed)
    for i, name in enumerate(("stars", "income", "cities", "units")):
        changed = (start.economy[:, i] - target.economy[:, i]).abs() > .001
        error = (guess.economy[:, i] - target.economy[:, i]).abs() * ECO_UNITS[i]
        add(name + "_changed_count", changed)
        add(name + "_changed_error", error * changed)
        add(name + "_error", error)
    true_bank = (target.economy[:, 0] * STAR_SCALE).round()
    forecast_bank = (guess.economy[:, 0] * STAR_SCALE).round().clamp_min(0)
    add("stars_integer_correct", true_bank == forecast_bank)
    add("stars_integer_error", (true_bank - forecast_bank).abs())
    return result


def collect_rows(start, target, guess, codes):
    stats = counts(start, target, guess, codes)
    return list(stats), torch.stack(list(stats.values()), dim=1).cpu().numpy().astype(np.float64)


@torch.no_grad()
def evaluate(model, readout, routes, panel, star_readout=None, *,
             deterministic_ruins=False, city_refinement=None, reencode=False, settlement_transition=None):
    starting, ending = panel.start, panel.end
    if reencode:
        device = panel.codes.device
        _, starting = prepare(model, panel.start_frames, device)
        _, ending = prepare(model, panel.end_frames, device)
    predicted = []
    exact = []
    for ids in batches(torch.arange(len(panel.codes), device=panel.codes.device), 64):
        owners = panel.owners[ids]
        start_h = starting[0][owners]
        moves = panel.codes[ids]
        h, z = predict(model, routes, start_h, starting[1][owners], moves)
        forecast_sites = real_sites = None
        if settlement_transition is not None:
            forecast_sites = settlement_transition(encode_settlements(panel.before.at(owners)), start_h, h, moves)
            real_sites = encode_settlements(panel.after.at(ids))
        predicted.append(decoded(model, readout, h, z, star_readout, city_refinement=city_refinement,
                                 settlements=forecast_sites))
        exact.append(decoded(model, readout, ending[0][ids], ending[1][ids], star_readout,
                             city_refinement=city_refinement, settlements=real_sites))

    forecast = join_observed(predicted)
    oracle = join_observed(exact)
    start = panel.before.at(panel.owners)
    if deterministic_ruins and panel.ruin_targets is not None:
        rows = torch.as_tensor(np.flatnonzero(panel.ruin_mask), device=panel.codes.device)
        # This cache is built from the starting observation and action alone.
        forecast.replace(rows, panel.ruin_targets[0])
    if panel.research_resources_deferred:
        rows = torch.as_tensor(np.flatnonzero(panel.research_mask), device=panel.codes.device)
        forecast.categories[RESOURCE_FIELD][rows] = start.categories[RESOURCE_FIELD][rows]
    keys, actual = collect_rows(start, panel.after, forecast, panel.codes)
    _, no_change = collect_rows(start, panel.after, start, panel.codes)
    rich = np.zeros_like(actual)
    for pairs in batches(np.arange(len(panel.same)), 64):
        same = panel.same[pairs]
        ids = torch.as_tensor(same, device=panel.codes.device)
        wrong = torch.as_tensor(panel.wrong[pairs], device=panel.codes.device)
        _, rows = collect_rows(start.at(ids), panel.after.at(ids), forecast.at(wrong), panel.codes[ids])
        np.add.at(rich, same, rows / panel.other_count[same, None])
    _, max_readout = collect_rows(start, panel.after, oracle, panel.codes)
    return keys, np.stack((actual, no_change, rich, max_readout))


def metrics(keys, totals, moves):
    x = dict(zip(keys, totals, strict=True))

    def ratio(a, b):
        return float(a / b) if b else None

    report = {"moves": moves}
    for field in ("unit", "city", "structure", "terrain", "resource", "road", "moved", "attacked", "visible", "tech"):
        tp, actual, guessed = (x[field + suffix] for suffix in ("_correct", "_changed", "_guessed"))
        report[field + "_changed"] = int(actual)
        report[field + "_changed_accuracy"] = ratio(tp, actual)
        report[field + "_change_f1"] = ratio(2 * tp, actual + guessed)
        report[field + "_false_edits_per_move"] = ratio(x[field + "_false_edits"], moves)
        report[field + "_correct"] = float(tp)
        report[field + "_false_edits"] = float(x[field + "_false_edits"])
    for name in ("structure_noop_count", "structure_noop_false_edits",
                 "city_phantom_edits", "city_premature_captures"):
        report[name] = float(x[name])
    report["step_count"] = int(x["step_count"])
    report["step_exact"] = ratio(x["step_exact"], x["step_count"])
    report["hp_changed_count"] = int(x["hp_count"])
    report["hp_changed_mae"] = ratio(x["hp_error"], x["hp_count"])
    report["stars_integer_accuracy"] = ratio(x["stars_integer_correct"], moves)
    report["stars_integer_mae"] = ratio(x["stars_integer_error"], moves)
    for name in ("stars", "income", "cities", "units"):
        changed = x[name + "_changed_count"]
        report[name + "_changed_count"] = int(changed)
        report[name + "_changed_mae"] = ratio(x[name + "_changed_error"], changed)
        report[name + "_mae"] = ratio(x[name + "_error"], moves)
    return report


def summarize(keys, rows, mask):
    selected = rows[:, mask]
    return {name: metrics(keys, arm.sum(0), len(arm)) for name, arm in zip(CONTROLS, selected)}


def selection(report):
    model, no_change = report["forecast"], report["no_change"]
    score = model["unit_change_f1"] or 0.0
    for metric, weight in (("stars_mae", .25), ("hp_changed_mae", .15)):
        if no_change[metric]:
            score += weight * (1 - model[metric] / no_change[metric])
    return score


def map_intervals(keys, rows, panel, reference=None, reference_name="structure_reference", mask=slice(None)):
    # Resample maps, retaining all mutually dependent moves from each sampled map.
    comparisons = {1: "no_change", 2: "shuffled"}
    if reference is not None:
        comparisons[len(rows)] = reference_name
        rows = np.concatenate((rows, reference[:1]))
    rows = rows[:, mask]
    row_seeds = panel.seeds[panel.groups][mask]
    seeds = np.unique(row_seeds)
    grouped = np.stack([rows[:, row_seeds == seed].sum(1) for seed in seeds])
    n = np.asarray([(row_seeds == seed).sum() for seed in seeds])
    rng = np.random.default_rng(14231)
    samples = rng.integers(0, len(seeds), size=(2000, len(seeds)))
    stats = grouped[samples].sum(1)
    moves = n[samples].sum(1)[:, None]
    index = {name: i for i, name in enumerate(keys)}

    def field(name):
        return stats[:, :, index[name]]

    def ratio(numerator, denominator):
        return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)

    tp, actual, predicted = (field("unit" + suffix) for suffix in ("_correct", "_changed", "_guessed"))
    structure_tp, structure_actual, structure_predicted = (
        field("structure" + suffix) for suffix in ("_correct", "_changed", "_guessed"))
    values = {"unit_change_f1": ratio(2 * tp, actual + predicted),
              "step_exact": ratio(field("step_exact"), field("step_count")),
              "stars_mae": field("stars_error") / moves,
              "hp_changed_mae": ratio(field("hp_error"), field("hp_count")),
              "structure_change_f1": ratio(2 * structure_tp, structure_actual + structure_predicted),
              "structure_changed_accuracy": ratio(structure_tp, structure_actual),
              "structure_false_edits_per_move": field("structure_false_edits") / moves,
              "structure_noop_false_edits_per_move": ratio(field("structure_noop_false_edits"),
                                                          field("structure_noop_count"))}
    for name in ("resource", "tech", "city"):
        tp, actual, guessed = (field(name + suffix) for suffix in ("_correct", "_changed", "_guessed"))
        values[f"{name}_change_f1"] = ratio(2 * tp, actual + guessed)
        values[f"{name}_false_edits_per_move"] = field(f"{name}_false_edits") / moves
        values[f"{name}_changed_accuracy"] = ratio(tp, actual)
    report = {}
    for metric, value in values.items():
        report[metric] = {}
        for j, control in comparisons.items():
            diff = value[:, 0] - value[:, j]
            finite = diff[np.isfinite(diff)]
            report[metric][control] = np.quantile(finite, [.025, .975]).tolist() if len(finite) else None
    return report


def frozen_parameters(model, readout, *, allow_late_spatial=False, fast_modules=FAST_MODULES):
    return {name: tensor.detach().cpu().clone()
            for prefix, module in (("model", model), ("readout", readout))
            for name, tensor in ((f"{prefix}.{key}", param) for key, param in module.state_dict().items())
            if (prefix == "readout" or name.split(".")[1] not in fast_modules)
            and not (allow_late_spatial and name.startswith(LATE_SPATIAL_PREFIX))}


def fit(args, model, readout, routes, train, validation, *, star_readout=None, star_weight=0.0,
        minibatches=None, selection_mask=slice(None), field_preserve=0.0, include_changed_moves=False,
        rank_validation=None, resource_recall_weight=0.0, city_refinement=None, city_preserve=0.0,
        city_margin=None, learning_rate=.001, encoder_learning_rate=None,
        city_site_weight=0., city_capture_weight=0., fast_modules=FAST_MODULES):
    if star_weight and star_readout is None:
        raise ValueError("star loss needs the frozen star readout")
    if star_readout is not None:
        star_readout.eval().requires_grad_(False)
    if city_refinement is not None:
        city_refinement.eval().requires_grad_(False)
    reference_hits = None
    if args.structure_reference:
        keys, rows = reference_rows(args, model, readout, routes, validation)
        reference = summarize(keys, rows, slice(None))["forecast"]
        reference_hits = reference["structure_correct"]
        print(json.dumps({"validation_reference": reference}), flush=True)
    model.requires_grad_(False)
    readout.requires_grad_(False)
    for name in fast_modules:
        getattr(model, name).requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if routes is not None:
        parameters.extend(routes.parameters())
    groups = [{"params": parameters}]
    unfreeze = encoder_learning_rate is not None
    if unfreeze:
        late_spatial = model.blocks[1].requires_grad_(True)
        groups.append({"params": late_spatial.parameters(), "lr": encoder_learning_rate})
        binary = binary_mask(args.device)
    optimum = torch.optim.AdamW(groups, lr=learning_rate)
    shuffle = (sampler(range(len(train.codes)), args.batch, random.Random(32849))
               if minibatches is None else minibatches)
    history = args.output / "fast.jsonl"
    if history.exists():
        raise FileExistsError(history)
    baseline = frozen_parameters(model, readout, allow_late_spatial=unfreeze, fast_modules=fast_modules)
    started, best, window = time.monotonic(), None, []
    for step in range(1, args.updates + 1):
        indices = next(shuffle)
        picks = torch.tensor(indices, device=args.device)
        reconstruction = None
        if unfreeze:
            starts = [train.start_frames[i] for i in train.groups[indices]]
            ends = [train.end_frames[i] for i in indices]
            reconstruction = (stack(starts + ends, args.device), binary)
        loss = training_loss(model, readout, routes, train, picks,
                             args.preservation_weight, args.known_tiles_only,
                             args.structure_preservation_weight, star_readout=star_readout, star_weight=star_weight,
                             field_preserve=field_preserve, include_changed_moves=include_changed_moves,
                             resource_recall_weight=resource_recall_weight, city_refinement=city_refinement,
                             city_preserve=city_preserve, city_margin=city_margin,
                             reconstruction=reconstruction, city_site_weight=city_site_weight,
                             city_capture_weight=city_capture_weight)
        window.append(checked_loss_value(loss, step))
        optimum.zero_grad(set_to_none=True)
        loss.backward()
        optimum.step()
        if step % args.eval_every and step != args.updates:
            continue
        keys, rows = evaluate(model, readout, routes, validation, star_readout,
                              deterministic_ruins=rank_validation is not None and validation.consumption_targets,
                              city_refinement=city_refinement, reencode=unfreeze)
        report = summarize(keys, rows, slice(None))
        rank = selection(report)
        if star_readout is not None:
            rank = -summarize(keys, rows, selection_mask)["forecast"]["stars_mae"]
        if reference_hits is not None:
            f = report["forecast"]
            rank = (-max(0, reference_hits - f["structure_correct"]), -f["structure_false_edits"], rank)
        if rank_validation is not None:
            rank = rank_validation(report["forecast"])
        compact = {name: {k: value[k] for k in ("unit_change_f1", "unit_changed_accuracy",
                                               "step_exact", "hp_changed_mae", "stars_mae", "structure_changed",
                                               "structure_correct", "structure_false_edits",
                                               "structure_noop_false_edits", "structure_change_f1", "stars_integer_accuracy",
                                               "resource_correct", "resource_false_edits", "resource_change_f1",
                                               "tech_correct", "tech_false_edits", "tech_change_f1",
                                               "city_correct", "city_false_edits", "city_change_f1",
                                               "city_phantom_edits", "city_premature_captures")}
                   for name, value in report.items()}
        record(args, history, {"validation": compact}, step, window, started, rank)
        window.clear()
        if best is None or rank > best:
            best = rank
            path = args.output / "fast.pt"
            temp = path.with_suffix(".tmp")
            torch.save({"state": model.state_dict(), "routes": None if routes is None else routes.state_dict(),
                        "updates": step, "arm": args.arm, "preservation_weight": args.preservation_weight,
                        "known_tiles_only": args.known_tiles_only,
                        "structure_preservation_weight": args.structure_preservation_weight,
                        "ruin_consumption_only": train.consumption_targets,
                        "research_resources_deferred": train.research_resources_deferred,
                        "resource_tech_preservation_weight": field_preserve,
                        "preserve_on_changed_moves": include_changed_moves,
                        "resource_recall_weight": resource_recall_weight,
                        "city_refinement": city_refinement is not None,
                        "city_preservation_weight": city_preserve,
                        "city_preservation_margin": city_margin,
                        "city_site_weight": city_site_weight,
                        "city_capture_weight": city_capture_weight,
                        "learning_rate": learning_rate,
                        "encoder_learning_rate": encoder_learning_rate,
                        "star_loss_weight": star_weight}, temp)
            temp.replace(path)
    assert_frozen(baseline, model, readout, allow_late_spatial=unfreeze, fast_modules=fast_modules)


def assert_frozen(before, model, readout, *, allow_late_spatial=False, fast_modules=FAST_MODULES):
    after = frozen_parameters(model, readout, allow_late_spatial=allow_late_spatial, fast_modules=fast_modules)
    if any(not torch.equal(tensor, after[name]) for name, tensor in before.items()):
        raise ValueError("a frozen encoder, decoder, or unrelated parameter changed")


def load_fast(path, model, readout, routes, device, *, allow_late_spatial=False):
    fast = torch.load(path, map_location=device, weights_only=True)
    if (fast["routes"] is None) != (routes is None):
        raise ValueError("checkpoint routing mismatch")
    before = frozen_parameters(model, readout, allow_late_spatial=allow_late_spatial)
    model.load_state_dict(fast["state"])
    assert_frozen(before, model, readout, allow_late_spatial=allow_late_spatial)
    if routes is not None:
        routes.load_state_dict(fast["routes"])
    return fast


def reference_rows(args, model, readout, routes, panel, star_readout=None):
    ref_model, ref_routes = copy.deepcopy(model), copy.deepcopy(routes)
    fast = load_fast(args.structure_reference, ref_model, readout, ref_routes, args.device)
    if not fast.get("known_tiles_only"):
        raise ValueError("use a reference checkpoint trained with the fog mask")
    return evaluate(ref_model, readout, ref_routes, panel, star_readout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("train", "test"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--representation", type=Path, required=True)
    p.add_argument("--star-readout", type=Path, help="optional frozen star readout for evaluation")
    p.add_argument("--city-refinement", type=Path, help="optional frozen city correction for evaluation")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", choices=("stock", "routed"), required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--updates", type=int, default=1200)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--preservation-weight", type=float, default=0.0)
    p.add_argument("--structure-preservation-weight", type=float, default=0.0)
    p.add_argument("--structure-reference", type=Path,
                   help="compare against this checkpoint and prioritize its structure recall on validation")
    p.add_argument("--known-tiles-only", action="store_true",
                   help="supervise only previously known map tiles and skip the visibility target")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    if min(args.batch, args.updates, args.eval_every) < 1:
        p.error("batch, updates, and evaluation interval must be positive")
    if not math.isfinite(args.preservation_weight) or args.preservation_weight < 0:
        p.error("preservation weight must be finite and nonnegative")
    if not math.isfinite(args.structure_preservation_weight) or args.structure_preservation_weight < 0:
        p.error("structure preservation weight must be finite and nonnegative")
    if args.phase == "train" and (args.star_readout or args.city_refinement):
        p.error("use world_pilot_fast_star.py to train through frozen corrections")
    seeds = split_seeds(args.split)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(87214)
    model, readout = make_model(ARM, "own").to(args.device).eval(), Readout().to(args.device).eval()
    load_checkpoint(args.representation, model, readout, args.device)
    routes = SpatialRoutes().to(args.device) if args.arm == "routed" else None
    started = time.monotonic()

    if args.phase == "train":
        train, validation = [Panel(model, load_part(args.data, seeds[key]), args.device, paired=key != "train")
                             for key in ("train", "validation")]
        print(json.dumps({"device": args.device, "arm": args.arm, "train": train.count(),
                          "validation": validation.count(), "preservation_weight": args.preservation_weight,
                          "known_tiles_only": args.known_tiles_only,
                          "structure_preservation_weight": args.structure_preservation_weight,
                          "cache_seconds": time.monotonic() - started}), flush=True)
        fit(args, model, readout, routes, train, validation)
        return

    fast = load_fast(args.output / "fast.pt", model, readout, routes, args.device)
    if fast.get("star_loss_weight", 0) and not args.star_readout:
        p.error("provide the star readout used by this checkpoint")
    if fast.get("city_refinement") and not args.city_refinement:
        p.error("provide the city correction used by this checkpoint")
    star_readout = (load_star_readout(args.star_readout, model.economy_decoder, args.device)
                    if args.star_readout else None)
    city_refinement = load_city_refinement(args.city_refinement, args.device) if args.city_refinement else None
    consume = fast.get("ruin_consumption_only", False)
    defer = fast.get("research_resources_deferred", False)
    test = Panel(model, load_part(args.data, seeds["test"]), args.device,
                 paired=True, cache_ruins=consume, cache_research=defer)
    if consume:
        test.consume_ruins()
    if defer:
        test.defer_research_resources()
    keys, rows = evaluate(model, readout, routes, test, star_readout, deterministic_ruins=consume,
                          city_refinement=city_refinement)
    codes = test.codes.cpu().numpy()
    families = {label: summarize(keys, rows, codes[:, 0] == i) for i, label in enumerate(ACTIONS)
                if (codes[:, 0] == i).any()}
    y, x = np.divmod(codes[:, 1:3], 11)
    distance = np.maximum(np.abs(np.diff(y, axis=1)), np.abs(np.diff(x, axis=1))).ravel()
    steps = {str(d): summarize(keys, rows, (codes[:, 0] == STEP) & (distance == d))
             for d in np.unique(distance[codes[:, 0] == STEP])}
    report = {"arm": args.arm, **test.count(), "updates": fast["updates"],
              "preservation_weight": fast.get("preservation_weight", 0.0), "frozen_parameters_verified": True,
              "known_tiles_only": fast.get("known_tiles_only", False),
              "structure_preservation_weight": fast.get("structure_preservation_weight", 0.0),
              "resource_tech_preservation_weight": fast.get("resource_tech_preservation_weight", 0.0),
              "preserve_on_changed_moves": fast.get("preserve_on_changed_moves", False),
              "resource_recall_weight": fast.get("resource_recall_weight", 0.0),
              "ruin_consumption_only": consume, "ruin_captures": int(test.ruin_mask.sum()),
              "research_resources_deferred": defer, "research_moves": int(test.research_mask.sum()),
              "star_readout": str(args.star_readout) if args.star_readout else None,
              "star_loss_weight": fast.get("star_loss_weight", 0.0),
              "city_refinement": str(args.city_refinement) if args.city_refinement else None,
              "city_preservation_weight": fast.get("city_preservation_weight", 0.0),
              "summary": summarize(keys, rows, slice(None)), "by_action": families, "step_distance": steps}
    if consume:
        report["ruins"] = summarize(keys, rows, test.ruin_mask)
        report["non_ruin"] = summarize(keys, rows, ~test.ruin_mask)
    if defer:
        report["non_research"] = summarize(keys, rows, ~test.research_mask)
    ref_rows = None
    if args.structure_reference:
        ref_keys, ref_rows = reference_rows(args, model, readout, routes, test, star_readout)
        if ref_keys != keys:
            raise ValueError("reference metric schema differs")
        report["structure_reference"] = {"path": str(args.structure_reference),
                                         **summarize(keys, ref_rows, slice(None))["forecast"]}
    report["map_bootstrap_95_forecast_minus_control"] = map_intervals(keys, rows, test, ref_rows)
    report["seconds"] = time.monotonic() - started
    (args.output / "test.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"arm": args.arm, **test.count(), "updates": fast["updates"],
                      "summary": report["summary"]}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
