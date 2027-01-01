"""Visible state readouts, routed dynamics and their training losses."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .corpus import board, stack
from .graph import BOARD, OBS, TECH_BEGIN, VISIBILITY, mlp

ARM = "units256"

FIELDS = (
    ("terrain", 9, 0.25),
    ("structure", 64, 0.08),
    ("unit", 64, 0.10),
    ("owner", 3, 0.10),
    ("city", 3, 0.04),
    ("resource", 10, 0.14),
)

ECO_UNITS = (30, 20, 10, 20)


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


class Readout(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, sum(width for _, width, _ in FIELDS), 1)
        )

    def forward(self, h):
        return super().forward(h).split([width for _, width, _ in FIELDS], dim=1)


def category(tiles):
    return (tiles.argmax(1) + 1) * (tiles.amax(1) > 0.5)


def identity(planes):
    weights = torch.tensor([1, 2, 4, 8, 16, 32], device=planes.device)
    return (planes * weights[None, :, None, None]).sum(1).long()


def labels(tiles):
    # Categorical owners use empty, friendly, enemy.
    return (
        category(tiles[:, :8]),
        identity(tiles[:, 58:64]),
        identity(tiles[:, 64:70]),
        tiles[:, 25].long().remainder(3),
        tiles[:, 31].long().remainder(3),
        category(tiles[:, 16:25]),
    )


def weighted_mean(loss, weights):
    return (loss * weights).sum() / weights.expand_as(loss).sum().clamp_min(1)


def decode_loss(model, readout, h, z, target, binary):
    raw, economy, tech = model.decode(h, z)
    x, actual_eco, _ = target
    tiles = board(x)
    tile_loss = 0
    for logits, truth, (_, _, empty_weight) in zip(readout(h), labels(tiles), FIELDS):
        active = torch.where(truth == 0, empty_weight, 1.0)
        tile_loss = tile_loss + weighted_mean(F.cross_entropy(logits, truth, reduction="none"), active)
    probabilities = F.binary_cross_entropy_with_logits(raw, tiles.clamp(0, 1), reduction="none")
    use_binary = binary & (tiles >= 0) & (tiles <= 1)
    main = torch.where(use_binary, probabilities, F.smooth_l1_loss(raw, tiles, reduction="none"))
    unit = tiles[:, 25].abs() > 0.5
    focus = torch.cat((main[:, 28:30], main[:, 45:55], main[:, 64:70]), 1)
    unit_bits = weighted_mean(focus, unit[:, None])
    city_bits = weighted_mean(main[:, 30:38], (tiles[:, 30] > 0.5)[:, None])
    owner_loss = 0.5 * (weighted_mean(main[:, 25], unit) + weighted_mean(main[:, 25], ~unit))
    hp_loss = weighted_mean(F.smooth_l1_loss(raw[:, 26], tiles[:, 26], reduction="none", beta=0.05), unit)
    road = tiles[:, 10] > 0.5
    road_loss = 0.5 * (weighted_mean(main[:, 10], road) + weighted_mean(main[:, 10], ~road))
    eco_loss = F.smooth_l1_loss(economy, actual_eco, beta=0.1)
    tech_truth = x[:, TECH_BEGIN : OBS - 1]
    tech_loss = F.binary_cross_entropy_with_logits(tech, tech_truth, reduction="none")
    return (
        tile_loss
        + main.mean()
        + unit_bits
        + 0.5 * city_bits
        + owner_loss
        + hp_loss
        + road_loss
        + 3 * eco_loss
        + weighted_mean(tech_loss, 1 + tech_truth)
    )


CITY_FIELD = next(i for i, (name, _, _) in enumerate(FIELDS) if name == "city")


def city_logits(readout, adapter, h):
    return readout(adapter(h) if adapter is not None else h)[CITY_FIELD]


def corrected_fields(readout, h, adapter):
    fields = readout(h)
    if adapter is None:
        return fields
    owners = city_logits(readout, adapter, h)
    return (*fields[:CITY_FIELD], owners, *fields[CITY_FIELD + 1 :])


STAR_SCALE = 30
DISCRETE_WIDTH = 0.24


class StarReadout(nn.Module):
    def __init__(self, economy_decoder, max_stars, kind):
        super().__init__()
        hidden = economy_decoder[0]
        self.kind = kind
        self.readout = nn.Sequential(
            nn.Linear(hidden.in_features, hidden.out_features), nn.ReLU(), nn.Linear(hidden.out_features, 1)
        )
        last = economy_decoder[-1]
        self.readout[0].load_state_dict(hidden.state_dict())
        self.readout[-1].load_state_dict(
            {"weight": last.weight[:1] * STAR_SCALE, "bias": last.bias[:1] * STAR_SCALE}
        )
        self.residual = nn.Sequential(
            nn.Linear(hidden.in_features, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 1)
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.register_buffer("balances", torch.arange(max_stars + 1, dtype=torch.float32))

    def center(self, z):
        return (self.readout(z) + self.residual(z)).squeeze(1)

    def balance_logits(self, center):
        return -0.5 * ((center[:, None] - self.balances) / DISCRETE_WIDTH).square()

    def expected_balance(self, center):
        return self.balance_logits(center).softmax(1) @ self.balances

    def forward(self, z):
        center = self.center(z)
        if self.kind == "regression":
            return center
        return self.expected_balance(center)

    def loss(self, z, balance):
        center = self.center(z)
        if self.kind == "regression":
            return F.smooth_l1_loss(center, balance, beta=0.04)
        logits = self.balance_logits(center)
        reading = logits.softmax(1) @ self.balances
        return F.cross_entropy(logits, balance.long()) + 0.1 * F.l1_loss(reading, balance)


FAST_MODULES = (
    "move_type",
    "move_source",
    "move_dest",
    "move_option",
    "move_fc",
    "fast",
    "move_map",
    "fast_map",
)
LATE_SPATIAL_PREFIX = "model.blocks.1."
RECONSTRUCTION_WEIGHT = 0.25
FLAGS = (10, 28, 29, VISIBILITY)  # Road, moved, attacked, visible.
# Action codes follow DecomposedMapper::move_type_to_idx, not the MoveType enum.
ACTIONS = ("none", "attack", "step", "capture", "ability", "summon", "harvest", "build", "research", "reward")
STEP = ACTIONS.index("step")
CAPTURE = ACTIONS.index("capture")
RESEARCH = ACTIONS.index("research")
RESOURCE_PLANES = slice(16 * BOARD, 25 * BOARD)
RESOURCE_FIELD = next(i for i, (name, _, _) in enumerate(FIELDS) if name == "resource")
STRUCTURE_FIELD = next(i for i, (name, _, _) in enumerate(FIELDS) if name == "structure")
VILLAGE_STRUCTURE = 2  # StructureType::Village in the categorical feature encoding.
RUIN_PLANE = 44  # Existing observed ruin flag in the Rust pilot frame.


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
        return Observed(
            tuple(t[index] for t in self.categories),
            self.flags[index],
            self.hp[index],
            self.economy[index],
            self.tech[index],
        )

    def replace(self, index, other):
        for current, updated in zip(
            (*self.categories, self.flags, self.hp, self.economy, self.tech),
            (*other.categories, other.flags, other.hp, other.economy, other.tech),
        ):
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
        observed.append(
            Observed(
                labels(spatial),
                spatial[:, FLAGS],
                spatial[:, 26].contiguous(),
                economy,
                obs[:, TECH_BEGIN : OBS - 1].contiguous(),
            )
        )
        encoded.append(model.encode_packed(obs)[:2])
    return join_observed(observed), tuple(torch.cat(parts) for parts in zip(*encoded))


def ruin_capture_tile(frame, move):
    tile = move[1]
    if move[0] == CAPTURE and 0 <= tile < BOARD and frame[0][RUIN_PLANE * BOARD + tile] > 0.5:
        return tile
    return None


def decoded(model, readout, h, z, star_readout=None, *, city_refinement=None, settlements=None, units=None):
    raw, economy, tech = model.decode(h, z)
    if star_readout is not None:
        balance = star_readout(z) / STAR_SCALE
        economy = torch.cat((balance[:, None], economy[:, 1:]), dim=1)
    fields = corrected_fields(readout, h, city_refinement if settlements is None else None)
    categories = tuple(
        settlements.decode() if index == CITY_FIELD and settlements is not None else logits.argmax(1)
        for index, logits in enumerate(fields)
    )
    hp = raw[:, 26].clamp(0, 1)
    if units is not None:
        kind, owner, hp = units.decode(categories[2], categories[3], hp)
        categories = (*categories[:2], kind, owner, *categories[4:])
    return Observed(categories, raw[:, FLAGS] > 0, hp, economy, tech > 0)


def focus(loss, changed, eligible=None, preserve=0.0):
    if eligible is None and not preserve:
        return weighted_mean(loss, changed) + 0.35 * loss.mean()
    if eligible is None:
        eligible = torch.ones_like(changed)
    value = weighted_mean(loss, changed & eligible) + 0.35 * weighted_mean(loss, eligible)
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


def training_loss(
    model,
    readout,
    routes,
    data,
    picks,
    preserve,
    known_tiles_only=False,
    structure_preserve=0.0,
    *,
    star_readout=None,
    star_weight=0.0,
    field_preserve=0.0,
    include_changed_moves=False,
    resource_recall_weight=0.0,
    city_refinement=None,
    city_preserve=0.0,
    city_margin=None,
    reconstruction=None,
    city_site_weight=0.0,
    city_capture_weight=0.0,
    rolled=None,
):
    owners = data.owners[picks]
    start = data.before.at(owners)
    target = data.after.at(picks)
    reconstruction_loss = 0.0
    if reconstruction is None:
        starting_h, starting_z = data.start[0][owners], data.start[1][owners]
    else:
        frames, binary = reconstruction
        real_h, real_z, _ = model.encode_packed(frames[0])
        starting_h, starting_z = real_h[: len(picks)], real_z[: len(picks)]
        reconstruction_loss = RECONSTRUCTION_WEIGHT * decode_loss(
            model, lambda h: corrected_fields(readout, h, city_refinement), real_h, real_z, frames, binary
        )
    moves = data.codes[picks]
    h, z = predict(model, routes, starting_h, starting_z, moves) if rolled is None else rolled
    raw, economy, tech = model.decode(h, z)
    visible = (start.flags[:, 3] > 0.5) & (target.flags[:, 3] > 0.5)
    known = visible if known_tiles_only else None
    spatial_loss = 0
    fields = corrected_fields(readout, h, city_refinement)
    for logits, before, after, (name, _, _) in zip(fields, start.categories, target.categories, FIELDS):
        ce = F.cross_entropy(logits, after, reduction="none")
        weight = 1.0 if name in ("unit", "owner") else 0.35
        spatial_loss = spatial_loss + weight * focus(ce, before != after, known, preserve)
        if name == "structure" and structure_preserve:
            spatial_loss = spatial_loss + structure_preserve * preserve_unchanged_loss(
                ce, before, after, visible
            )
        if name == "city" and city_preserve:
            city_error = ce
            if city_margin is not None:
                # Demand a logit margin for preserved owners, including the unowned class.
                truth = F.one_hot(after, logits.size(1)).movedim(-1, 1)
                city_error = F.cross_entropy(logits - city_margin * truth, after, reduction="none")
            spatial_loss = spatial_loss + city_preserve * preserve_unchanged_loss(
                city_error, before, after, visible, include_changed_moves=city_margin is not None
            )
        if name == "city" and city_site_weight:
            settlement = (target.categories[STRUCTURE_FIELD] == VILLAGE_STRUCTURE) | (after != 0)
            truth = F.one_hot(after, logits.size(1)).movedim(-1, 1)
            error = F.cross_entropy(logits - 2.0 * truth, after, reduction="none")
            off_site = preserve_unchanged_loss(
                error, before, after, visible & ~settlement, include_changed_moves=True
            )
            on_site = preserve_unchanged_loss(
                error, before, after, visible & settlement, include_changed_moves=True
            )
            spatial_loss = spatial_loss + city_site_weight * (off_site + on_site)
        if name == "city" and city_capture_weight:
            tiles = torch.arange(BOARD, device=moves.device).reshape(1, 11, 11)
            action_site = (moves[:, 0, None, None] == CAPTURE) & (moves[:, 1, None, None] == tiles)
            changed = before != after
            eligible = visible & action_site
            truth = F.one_hot(after, logits.size(1)).movedim(-1, 1)
            error = F.cross_entropy(logits - 2.0 * truth, after, reduction="none")
            # Balance real city transfers and non-city captures independently.
            spatial_loss = spatial_loss + city_capture_weight * (
                weighted_mean(error, eligible & changed) + weighted_mean(error, eligible & ~changed)
            )
        if name == "resource" and field_preserve:
            spatial_loss = spatial_loss + field_preserve * preserve_unchanged_loss(
                ce, before, after, visible, include_changed_moves=include_changed_moves
            )
        if name == "resource" and resource_recall_weight:
            spatial_loss = spatial_loss + resource_recall_weight * weighted_mean(
                ce, (before != after) & visible
            )
    flag_loss = F.binary_cross_entropy_with_logits(raw[:, FLAGS], target.flags, reduction="none")
    unit = target.categories[2] != 0
    flag_eligible = None
    if known is not None:
        unit = unit & known
        # Keep road and unit-status labels on known tiles and drop the visibility target.
        flag_eligible = torch.stack((known, known, known, torch.zeros_like(known)), dim=1)
    hp_loss = focus(
        F.smooth_l1_loss(raw[:, 26], target.hp, beta=0.05, reduction="none"),
        (start.hp - target.hp).abs() > 0.002,
        unit,
    )
    economy_loss = focus(
        F.smooth_l1_loss(economy, target.economy, beta=0.03, reduction="none"),
        (start.economy - target.economy).abs() > 0.001,
    )
    tech_error = F.binary_cross_entropy_with_logits(tech, target.tech, reduction="none")
    tech_loss = focus(tech_error, start.tech != target.tech)
    field_loss = z.new_zeros(())
    if field_preserve:
        field_loss = field_preserve * preserve_unchanged_loss(
            tech_error,
            start.tech,
            target.tech,
            torch.ones_like(target.tech, dtype=torch.bool),
            include_changed_moves=include_changed_moves,
        )
    spatial_target = data.end[0][picks]
    # These cached targets stay fixed if the starting encoder is fine-tuned.
    spatial_latent = (
        F.mse_loss(h, spatial_target)
        if known is None
        else weighted_mean((h - spatial_target).square(), known[:, None])
    )
    latent = 0.15 * F.mse_loss(z, data.end[1][picks]) + 0.05 * spatial_latent if rolled is None else 0.0
    star_loss = z.new_zeros(())
    if star_weight:
        bank = (target.economy[:, 0] * STAR_SCALE).round()
        center = star_readout.center(z)
        decoded_bank = star_readout.expected_balance(center)
        changed_bank = (start.economy[:, 0] - target.economy[:, 0]).abs() > 0.001
        # The smooth center guides large errors when the integer distribution is saturated.
        error = (
            0.75 * F.smooth_l1_loss(center, bank, beta=0.3, reduction="none")
            + 0.25 * (decoded_bank - bank).abs()
        )
        star_loss = star_weight * focus(error, changed_bank)
    return (
        spatial_loss
        + 0.6 * focus(flag_loss, start.flags != target.flags, flag_eligible, preserve)
        + hp_loss
        + 3 * economy_loss
        + 0.4 * tech_loss
        + latent
        + star_loss
        + field_loss
        + reconstruction_loss
    )
