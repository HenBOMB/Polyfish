"""Recurrent spatial and economic memory for visible legal actions."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .corpus import board
from .graph import BOARD, MAP, OBS, TECH_BEGIN, TECHS
from .observations import Observed, decoded, labels, predict

STAY, ATTACKER_LOST, DEFENDER_LOST, ADVANCE = range(4)

CHANNELS = (10, 26, 45, 46, 47, 48, 50, 30, 35, 28, 29, 12, 8, 9, 34, 36)
FIELDS = len(CHANNELS) + 6
HERE, SOURCE, TARGET, CONSTANT = range(4)


def view(frames):
    x = torch.from_numpy(np.stack([frame[0][:MAP] for frame in frames])).float()
    spatial = board(x)
    return torch.stack([*labels(spatial), *spatial[:, CHANNELS].unbind(1), spatial[:, 32]], 3).reshape(
        len(x), BOARD, -1
    )


def lookup(state, moves):
    sites = moves[:, 1:3]
    rows = torch.arange(len(state))[:, None]
    return state[rows, sites.clamp(0, BOARD - 1)] * ((sites >= 0) & (sites < BOARD)).unsqueeze(-1)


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


class Battle(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(183, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )

    def forward(self, x, hp):
        y = self.layers(x)
        return y[:, :4], hp + y[:, 4:]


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
    survives = torch.stack(
        (same | (outcome == DEFENDER_LOST), same | (outcome == ATTACKER_LOST) | advance), 1
    )
    hp = health.clamp(0.001, 1)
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
            tile = code[:, 1 + i]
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
    flags = torch.stack([tiles[:, :, :, j] > 0.5 for j in (6, 15, 16)] + [previous.flags[:, 3] > 0.5], 1)
    return Observed(cats, flags, tiles[:, :, :, 7], previous.economy, previous.tech)


class Balances:
    def __init__(self, params):
        self.lookup = torch.zeros(12, 193, 122, 2)
        self.toggle = torch.zeros(12, 193, OBS - TECH_BEGIN - 1, dtype=torch.bool)
        for row in sorted(params["balances"], key=len):
            action, option, *rest = row
            if len(rest) == 2:
                self.lookup[action, option, :] = torch.tensor(rest)
            else:
                self.lookup[action, option, rest[0]] = torch.tensor(rest[1:])
        for action, option, *changed in params["toggle"]:
            self.toggle[action, option, changed] = True
        self.production = {tuple(key): value for *key, value in params.get("income", [])}
        self.research = {(arg, n): (bit, lo, hi) for arg, n, bit, lo, hi in params.get("research", [])}

    def refine(self, delta, tech, code, board, count):
        rows = torch.arange(len(board))

        def site(tile):
            x = board[rows, tile.clamp(0, 120)]
            level = (10 * x[:, 22]).round().long()
            key = ((level * 2 + x[:, 20].long()) * 3 + x[:, 4].long()) * 3 + x[:, 3].long()
            return torch.where((level > 0) & (tile < 121), key, 0)

        src, dst = (site(tile).tolist() for tile in code[:, 1:3].unbind(1))
        for i, (a, _, _, opt) in enumerate(code.tolist()):
            key = (a, opt, src[i], dst[i])
            if key in self.production:
                delta[i, 1] = self.production[key]
            if a == 8:
                split = self.research.get((opt, int(count[i])))
                if split:
                    bit, lo, hi = split
                    delta[i, 0] = hi if tech[i, bit] else lo

    def advance(self, economy, tech, code, board):
        action, option = code[:, 0], code[:, 3]
        count = (economy[:, 2] * 10).round().long().clamp(0, 121)
        delta = self.lookup[action, option, count]
        if self.production:
            self.refine(delta, tech, code, board, count)
        new = economy.clone()
        new[:, :2] = (economy[:, :2] + delta / torch.tensor([30.0, 20.0])).clamp_min(0.0)
        new[:, 2] = (board[:, :, 4] == 1).sum(1) / 10
        new[:, 3] = (board[:, :, 3] == 1).sum(1) / 20
        return new, tech.bool() ^ self.toggle[action, option]


def encode(mem):
    def bits(i, n):
        value = mem[:, :, i].long()
        return (value.unsqueeze(2) >> torch.arange(n)) & 1

    def category(i, n):
        return F.one_hot(mem[:, :, i].long(), n).float()

    planes = torch.cat(
        (
            category(0, 9),
            bits(1, 6),
            bits(2, 6),
            category(3, 3),
            category(4, 3),
            category(5, 10),
            mem[:, :, 6:FIELDS],
        ),
        2,
    )
    return planes.transpose(1, 2).reshape(len(mem), -1, 11, 11).contiguous()


class Feedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.before = nn.Conv2d(64 + 53 * 2 + 2, 64, 1)
        self.diffuse = nn.Sequential(
            nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1)
        )
        self.output = nn.Sequential(nn.SiLU(), nn.Conv2d(64, 32, 3, padding=1))
        self.pool = nn.Sequential(nn.Linear(64 + 256 * 2, 192), nn.SiLU(), nn.Linear(192, 256))
        for layer in (self.output[-1], self.pool[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, s, h, z, action, previous, current):
        proposal, summary = predict(s.model, s.routes, h, z, action)
        source = s.model.tile_plane(action[:, 1])
        target = s.model.tile_plane(action[:, 2])
        inputs = torch.cat((h, proposal - h, current, current - previous, source, target), dim=1)
        x = self.before(inputs)
        y = x + self.diffuse(x)
        delta = self.output(y)
        context = torch.cat((y.mean((2, 3)), z, summary - z), dim=1)
        return proposal + delta, summary + 0.1 * self.pool(context)


class GlobalCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(512 + 2 * (TECHS + 4), 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, new, previous, current):
        return new + 0.1 * self.net(torch.cat((z, new - z, current, current - previous), 1))


def roll(s, h, z, code, mem):
    new = s.local(mem, code)
    h, z = s.feedback(s, h, z, code, encode(mem), encode(new))
    return h, z, new


def observe(s, h, z, mem, root):
    raw = decoded(s.model, s.read, h, z, s.stars)
    raw.flags[:, 3] = root.flags[:, 3]
    return raw, decode(mem, raw)


def advance_all(s, h, z, code, mem, root, amounts):
    h, new_z, mem = roll(s, h, z, code, mem)
    if hasattr(s, "finance"):
        previous = torch.cat(amounts, 1)
        amounts = s.balances.advance(*amounts, code, mem)
        new_z = s.finance(z, new_z, previous, torch.cat(amounts, 1))
    raw, local = observe(s, h, new_z, mem, root)
    if hasattr(s, "finance"):
        local.economy, local.tech = amounts
    return h, new_z, mem, amounts, raw, local
