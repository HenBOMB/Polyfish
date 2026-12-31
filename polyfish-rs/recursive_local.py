"""Fit and apply sparse visible state edits, from root observation and supplied actions only."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from recursive_data import load
from recursive_hour import paths_for
from recursive_hour_data import RUN
from world_pilot_bottom_up import labels
from world_pilot_fast_experiment import Observed
from world_pilot_graph import BOARD, MAP
from world_pilot_graph_train import board
from world_pilot_units import ADVANCE, ATTACKER_LOST, DEFENDER_LOST, STAY

CHANNELS = (10, 26, 45, 46, 47, 48, 50, 30, 35, 28, 29, 12, 8, 9, 34, 36)
FIELDS = len(CHANNELS) + 6
HERE, SOURCE, TARGET, CONSTANT = range(4)


def view(frames):
    x = torch.from_numpy(np.stack([frame[0][:MAP] for frame in frames])).float()
    spatial = board(x)
    return torch.stack([*labels(spatial), *spatial[:, CHANNELS].unbind(1),
                        spatial[:, 32]], 3).reshape(len(x), BOARD, -1)


def lookup(state, moves):
    sites = moves[:, 1:3]
    rows = torch.arange(len(state))[:, None]
    return state[rows, sites.clamp(0, BOARD - 1)] * ((sites >= 0) & (sites < BOARD)).unsqueeze(-1)


def edits(name):
    file = RUN / f"edits_{name}.pt"
    if file.exists():
        return torch.load(file, map_location="cpu", weights_only=True)
    paths = load("validation") if name == "validation" else paths_for(name)
    records = [(p[4][t], p[4][t + 1], a) for p in paths for t, a in enumerate(p[5])]
    cache = []
    for start in range(0, len(records), 512):
        a,b,c = zip(*records[start:start + 512])
        code = torch.tensor(c)
        before, after = view(a + b)[:, :, :FIELDS].chunk(2)
        cache.append((code, lookup(before, code), lookup(after, code)))
    arrays = [torch.cat(a) for a in zip(*cache)]
    torch.save(arrays, file)
    return arrays


def fit_rules(arrays):
    code, old, target = arrays
    keys = code[:, 0] * 193 + code[:, 3]
    table = torch.zeros(12 * 193, 2, FIELDS, 2)
    for k in keys.unique().tolist():
        mask = keys == k
        a, b = old[mask], target[mask]
        common = b.mode(0).values
        options = [a, a[:, :1].expand_as(b), a[:, 1:].expand_as(b), common.expand_as(b)]
        counts = torch.stack([(guess == b).sum(0) for guess in options])
        table[k, :, :, 0] = counts.argmax(0)
        table[k, :, :, 1] = common
    return table


def apply_table(table, code, before):
    rule = table[code[:, 0] * 193 + code[:, 3]]
    op, value = rule.unbind(-1)
    result = torch.where(op == SOURCE, before[:, :1], before)
    result = torch.where(op == TARGET, before[:, 1:], result)
    return torch.where(op == CONSTANT, value, result)


def distances(code):
    a, b = code[:, 1:3].unbind(1)
    return torch.maximum((a % 11 - b % 11).abs(), (a // 11 - b // 11).abs()).clamp_max(4)


def features(pair, distance):
    kind = F.one_hot(pair[:, :, 2].long(), 64)
    terrain = F.one_hot(pair[:, :, 0].long(), 9)
    city = F.one_hot(pair[:, :, 4].long(), 3)
    hp = pair[:, :, 7:8]
    stats = pair[:, :, [8, 10, 11, 12, 13, 14, 17, 18, 19, 20]]
    pairwise = torch.cat((kind, terrain, city, stats, hp * 3, hp.square(), hp * stats[:, :, :1]), 2)
    return torch.cat((pairwise.flatten(1), F.one_hot(distance, 5)), 1).float()


def attacks(arrays):
    code, a, b = arrays
    hit = (code[:, 0] == 1) & (a[:, 0, 3] == 1) & (a[:, 1, 3] == 2)
    code, a, b = code[hit], a[hit], b[hit]
    same = (a[:, :, 2:4] == b[:, :, 2:4]).all(2)
    gone = (b[:, :, 2:4] == 0).all(2)
    moved = (b[:, 1, 2:4] == a[:, 0, 2:4]).all(1)
    allowed = torch.stack((same.all(1), gone[:, 0] & same[:, 1], same[:, 0] & gone[:, 1],
                           gone[:, 0] & moved), 1)
    ok = allowed.sum(1) == 1
    outcome = allowed.long().argmax(1)
    target = torch.stack((torch.where(moved, b[:, 1, 7], b[:, 0, 7]),
                          torch.where(moved, 0., b[:, 1, 7])), 1)
    inputs = features(a, distances(code))
    return [v[ok] for v in (inputs, a[:, :, 7], outcome, target)]


class Battle(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(183, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU(),
                                    nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 6))

    def forward(self, x, hp):
        y = self.layers(x)
        return y[:, :4], hp + y[:, 4:]


def battle_loss(model, batch):
    x, hp, outcome, remaining = batch
    logits, guess = model(x, hp)
    survives = (remaining > 0).float()
    error = F.smooth_l1_loss(guess, remaining, reduction="none", beta=.04)
    return F.cross_entropy(logits, outcome) + 5. * (error * (survives + .1)).mean()


def battle_edits(net, pairs, moves, result):
    ids = torch.where((moves[:, 0] == 1) & (pairs[:, 0, 3] == 1) & (pairs[:, 1, 3] == 2))[0]
    if not len(ids):
        return
    old = pairs[ids]
    x = features(old, distances(moves[ids]))
    logits, health = net(x, old[:, :, 7])
    outcome = logits.argmax(1)
    index = torch.arange(len(ids))
    same = outcome == STAY
    advance = outcome == ADVANCE
    survives = torch.stack((same | (outcome == DEFENDER_LOST),
                            same | (outcome == ATTACKER_LOST) | advance), 1)
    hp = health.clamp(.001, 1)
    moved = torch.where(advance, 0, 1)
    fields = [2, 3, 7, 8, 9, 10, 11, 12]
    tokens = old[:, :, fields].clone()
    tokens[:, :, 2] = hp
    tokens[:, 1] = tokens[index, moved]
    tokens[~survives] = 0
    for i, field in enumerate(fields):
        result[ids, :, field] = tokens[:, :, i]


class Local(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table)
        self.net = Battle()

    def forward(self, state, code):
        return self._advance_private(state.clone(), code)

    def _advance_private(self, state, code):
        old = lookup(state[:, :, :FIELDS], code)
        next_pair = apply_table(self.table, code, old)
        battle_edits(self.net, old, code, next_pair)
        result = state
        for i in range(2):
            tile = code[:, 1+i]
            rows = torch.where((tile >= 0) & (tile < BOARD))[0]
            result[rows, tile[rows], :FIELDS] = next_pair[rows, i]
        return result

    @classmethod
    def restore(cls, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        s = cls(weights["table"])
        s.load_state_dict(weights)
        return s.eval().requires_grad_(False)


def decode(memory, previous):
    n = len(memory)
    tiles = memory[:, :, :FIELDS].reshape(n, 11, 11, FIELDS)
    cats = tuple(tiles[:, :, :, i].long() for i in range(6))
    flags = torch.stack([tiles[:, :, :, j] > .5 for j in (6, 15, 16)] + [previous.flags[:, 3] > .5], 1)
    return Observed(cats, flags, tiles[:, :, :, 7], previous.economy, previous.tech)
