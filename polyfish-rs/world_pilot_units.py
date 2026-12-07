"""Learned unit-token dynamics for visible two-unit attacks."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_graph import BOARD, MAP

UNIT_FIELD = 2
OWNER_FIELD = 3
ATTACK = 1  # DecomposedMapper attack action code.
STAY, ATTACKER_LOST, DEFENDER_LOST, ADVANCE = range(4)
# Observed tile ownership, city/walls, and unit statuses from world_pilot/features.rs.
CONTEXT_PLANES = (8, 9, 12, 30, 31, 35, 45, 46, 47, 48, 50, 51, 52)


@dataclass(frozen=True)
class UnitTokens:
    tile: torch.Tensor
    kind: torch.Tensor
    owner: torch.Tensor
    hp: torch.Tensor

    def decode(self):
        boards = []
        for field in (self.kind, self.owner, self.hp):
            board = field.new_zeros((len(field), BOARD + 1))
            board.scatter_(1, self.tile, field)
            boards.append(board[:, :BOARD].reshape(-1, 11, 11))
        return tuple(boards)


def encode_units(observed):
    kind = observed.categories[UNIT_FIELD].flatten(1)
    owner = observed.categories[OWNER_FIELD].flatten(1)
    present = (kind != 0) & (owner != 0) & (observed.flags[:, 3].flatten(1) > .5)
    tiles = torch.arange(BOARD, device=kind.device).expand_as(kind)
    return UnitTokens(torch.where(present, tiles, BOARD), kind, owner, observed.hp.flatten(1))


def unit_context(frames, device):
    features = np.stack([frame[0][:MAP].reshape(-1, BOARD)[CONTEXT_PLANES, :].T for frame in frames])
    return torch.as_tensor(features, device=device, dtype=torch.float32)


def eligible_attacks(observed, moves):
    sites = moves[:, 1:3]
    endpoints = sites.clamp(0, BOARD - 1)
    kind = observed.categories[UNIT_FIELD].flatten(1).gather(1, endpoints)
    owner = observed.categories[OWNER_FIELD].flatten(1).gather(1, endpoints)
    known = observed.flags[:, 3].flatten(1).gather(1, endpoints) > .5
    return ((moves[:, 0] == ATTACK) & ((sites >= 0) & (sites < BOARD)).all(1)
            & (known & (kind != 0)).all(1) & (owner[:, 0] == 1) & (owner[:, 1] == 2))


def at_pair(values, endpoints):
    return values[torch.arange(len(values), device=values.device)[:, None], endpoints]


def attack_targets(before, after, endpoints):
    start_kind, start_owner = (at_pair(before.categories[i].flatten(1), endpoints)
                               for i in (UNIT_FIELD, OWNER_FIELD))
    end_kind, end_owner = (at_pair(after.categories[i].flatten(1), endpoints)
                           for i in (UNIT_FIELD, OWNER_FIELD))
    match = (start_kind == end_kind) & (start_owner == end_owner)
    empty = (end_kind == 0) & (end_owner == 0)
    advances = (empty[:, 0] & (end_kind[:, 1] == start_kind[:, 0])
                & (end_owner[:, 1] == start_owner[:, 0]))
    valid_outcomes = torch.stack((match.all(1), empty[:, 0] & match[:, 1],
                                  match[:, 0] & empty[:, 1], advances), 1)
    known = at_pair(after.flags[:, 3].flatten(1), endpoints) > .5
    valid = valid_outcomes.any(1) & known.all(1)
    outcome = valid_outcomes.long().argmax(1)
    end_hp = at_pair(after.hp.flatten(1), endpoints)
    hp = torch.stack((torch.where(advances, end_hp[:, 1], end_hp[:, 0]),
                      torch.where(match[:, 1], end_hp[:, 1], 0.)), 1)
    return outcome, hp, valid


class UnitTransition(nn.Module):
    """Predict a joint attack outcome and the two participants' remaining HP."""

    def __init__(self):
        super().__init__()
        self.unit_kind = nn.Embedding(64, 16, padding_idx=0)
        side_width = 16 + 9 + 1 + len(CONTEXT_PLANES) + 32 + 32
        self.resolve = nn.Sequential(nn.Linear(2 * side_width + 1, 128), nn.GELU(),
                                     nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 6))

    def forward(self, tokens, terrain, context, start_h, next_h, endpoints):
        kinds = self.unit_kind(at_pair(tokens.kind, endpoints))
        local_terrain = F.one_hot(at_pair(terrain.flatten(1), endpoints), 9)
        hp = at_pair(tokens.hp, endpoints)
        start = at_pair(start_h.flatten(2).transpose(1, 2), endpoints)
        delta = at_pair((next_h - start_h).flatten(2).transpose(1, 2), endpoints)
        features = torch.cat((kinds, local_terrain, hp.unsqueeze(-1), at_pair(context, endpoints),
                              start, delta), dim=2).flatten(1)
        distance = torch.maximum((endpoints[:, 0] % 11 - endpoints[:, 1] % 11).abs(),
                                 (endpoints[:, 0] // 11 - endpoints[:, 1] // 11).abs())
        prediction = self.resolve(torch.cat((features, distance[:, None] / 3), dim=1))
        return prediction[:, :4], hp + prediction[:, 4:]


def resolve_units(tokens, endpoints, outcome, hp):
    src, dst = endpoints.unbind(1)
    advances = outcome == ADVANCE
    attacker_tile = torch.where(advances, dst, torch.where(outcome == ATTACKER_LOST, BOARD, src))
    defender_tile = torch.where((outcome == DEFENDER_LOST) | advances, BOARD, dst)
    surviving_tiles = torch.stack((attacker_tile, defender_tile), 1)
    positions = tokens.tile.scatter(1, endpoints, surviving_tiles)
    remaining = torch.where(surviving_tiles == BOARD, 0., hp.clamp(torch.finfo(hp.dtype).eps, 1))
    return UnitTokens(positions, tokens.kind, tokens.owner, tokens.hp.scatter(1, endpoints, remaining))


@dataclass(frozen=True)
class UnitForecast:
    rows: torch.Tensor
    tokens: UnitTokens

    def decode(self, kind, owner, hp):
        return tuple(original.index_copy(0, self.rows, update)
                     for original, update in zip((kind, owner, hp), self.tokens.decode(), strict=True))


def forecast_attack_units(transition, before, context, start_h, next_h, moves):
    rows = eligible_attacks(before, moves).nonzero().flatten()
    if not len(rows):
        return None
    observed = before.at(rows)
    tokens = encode_units(observed)
    endpoints = moves[rows, 1:3]
    outcome, hp = transition(tokens, observed.categories[0], context[rows], start_h[rows], next_h[rows], endpoints)
    return UnitForecast(rows, resolve_units(tokens, endpoints, outcome.argmax(1), hp))
