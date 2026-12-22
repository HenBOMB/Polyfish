"""Observation-only settlement descriptors and a shared two-sided value encoder."""

import torch
from torch import nn
from torch.nn import functional as F

from strategic_portfolio_targets import BOARD, MAP, NODE, NODES, OBS
from strategic_site_features import DIST, RISK, estimate, regions
from train_strategic_portfolio_forecast import WIDTH
from world_pilot_common import mlp


TRIBES = ("None", "Nature", "AiMo", "Aquarion", "Bardur", "Elyrion", "Hoodrick",
          "Imperius", "Kickoo", "Luxidoor", "Oumaji", "Quetzali", "Vengir",
          "XinXi", "Yadakk", "Zebasi")
# Graph tech nodes carry Rust's discriminants. Map structure bits use enum order + 1.
TECH = (6, 8, 10, 15, 16, 17, 20, 23, 24)
STARTING = {6: "Imperius", 8: "Zebasi", 10: "Kickoo", 15: "Bardur",
            20: "XinXi", 24: "Vengir"}
BUILDINGS = {8: 5, 16: 8, 17: 9, 23: 13, 24: 14}
FIELDS = (
    "level", "walls", "center", "known_ring", "open_land", "roads",
    "forest", "mountains", "metal", "food", "crops", "development", "giant_gap",
    "capital", "capital_known", "capital_access", "rival_capital_known", "rival_capital_access",
    "new_coverage", "nearby_control", "friendly_access", "enemy_access",
    "ready_food", "ready_forest", "ready_crops", "ready_metal", "mill_access",
    "forge_access", "mineral_prospect", "early_capital_access",
)
META = ("ours", "theirs", "neutral", "city_loss_risk", "our_access", "their_access")
POOLS = ("held_us", "held_them", "value_at_risk", "rival_gain_at_risk", "neutral_us",
         "neutral_them", "denied_to_them", "denied_to_us")
TOKEN = len(META) + 2 * len(FIELDS)


def public_tribes(rows, games, start):
    """Restore public matchup names omitted from the six-slot opponent one-hot."""
    indices = []
    for row in rows:
        game = games[row["seed"]]
        side = row["seat"]
        if side not in (1, 2):
            raise ValueError("invalid seat")
        indices.append([TRIBES.index(game[f"tribe{i}"]) for i in (side, 3 - side)])
    tribes = torch.tensor(indices)
    for side, offset, size in ((0, MAP + 1, 16), (1, MAP + 17, 6)):
        expected = F.one_hot(tribes[:, side], len(TRIBES))[:, :size]
        if not torch.equal(start[:, offset:offset + size], expected.float()):
            raise ValueError("public matchup disagrees with packed observation")
    return tribes


def anchors(start):
    raw, _, city, _ = regions(start)
    flags = city & (raw[:, 34] > 0)
    ours = flags & (raw[:, 31] > 0)
    theirs = flags & (raw[:, 31] < 0)
    if (ours.sum(1) != 1).any() or (theirs.sum(1) > 1).any():
        raise ValueError("ambiguous decision-time capital")
    return torch.stack((ours, theirs), 1)


def technology(packed, opponent, structures, ownership):
    graph = packed[:, OBS:OBS + NODES * NODE].reshape(-1, NODES, NODE)
    own = (graph[..., 0] == 3) & (graph[..., 1] > 0) & (graph[..., 5] > .5)
    own_tech = (own[..., None] & (graph[..., 3:4] == torch.tensor(TECH))).any(1)
    evidence = torch.zeros_like(own_tech)
    for i, key in enumerate(TECH):
        if key in STARTING:
            evidence[:, i] |= opponent == TRIBES.index(STARTING[key])
        if key in BUILDINGS:
            evidence[:, i] |= ((ownership < 0) & (structures == BUILDINGS[key])).any(1)
    return torch.stack((own_tech, evidence), 1).float()


def tokens(packed, capitals, tribes, turn, sites, probe):
    """Emit one row per observed site. Access and growth are geometric proxies."""
    raw, known, city, neutral = regions(packed)
    owner = raw[:, 12] * known
    structure = (raw[:, 58:64] * (1 << torch.arange(6))[:, None]).sum(1).long() * known
    tech = technology(packed, tribes[:, 1], structure, owner)
    # Capture changes the flag. Keep both known anchors and accept new enemy sightings only.
    sighted = city & (raw[:, 31] < 0) & (raw[:, 34] > 0) & ~capitals[:, 0]
    enemy_cap = torch.where(capitals[:, 1].any(1, keepdim=True), capitals[:, 1], sighted)
    caps = torch.stack((capitals[:, 0], enemy_cap), 1)
    batch, tile = (city | neutral).nonzero(as_tuple=True)
    site = sites[batch, tile]
    ours, theirs, free, _, level, walls = site[:, :6].unbind(1)
    risk = estimate(probe, site[:, -len(RISK):]) * ours
    ring = (DIST[tile] == 1) & known[batch]
    # Approximate borders by the adjacent ring. Do not count another owner's tiles.
    eligible = ring & (owner[batch] == (ours - theirs)[:, None]) & ~city[batch] & ~neutral[batch]
    vacant = eligible & (structure[batch] == 0)

    def count(channel):
        return (raw[batch, channel] * vacant).sum(1)

    field, mountain, forest = (count(i) for i in (3, 4, 5))
    game, crop, fish, metal, fruit = (count(i) for i in range(17, 22))
    roads = (raw[batch, 10] * ring).sum(1)
    # Population through level five with the level-four population reward, as in Strategist.
    progress = (raw[batch, 37, tile] * (level + 1)).round() * ours
    needed = (level + 1 + (level < 2) * 3 + (level < 3) * 4
              + (level < 4) * 2 - progress).clamp_min(1)
    food = game + fruit + fish
    development = food + forest + 2 * (crop + metal)
    center = 1 - DIST[60, tile].float() / 5
    shared = (level, walls, center, ring.sum(1), field, roads, forest, mountain, metal,
              food, crop, development, (needed - development).clamp_min(0))
    cap_known = caps[batch].any(-1)
    cap_access = (caps[batch] / (1 + DIST[tile, None])).sum(-1)
    units = raw[batch, 25] * known[batch]
    access = torch.stack([((units * sign > 0) / (1 + DIST[tile])).amax(1)
                          for sign in (1, -1)], 1)
    sides = []
    for s, sign in enumerate((1, -1)):
        org, farm, fishing, hunting, forestry, math, climb, mining, smith = tech[batch, s].unbind(1)
        controlled = (ring & (owner[batch] * sign > 0)).sum(1)
        fields = (*shared, caps[batch, s, tile], cap_known[:, s], cap_access[:, s],
                  cap_known[:, 1-s], cap_access[:, 1-s], site[:, 6+s] - level, controlled,
                  access[:, s], access[:, 1-s], org * fruit + fishing * fish + hunting * game,
                  forestry * forest, farm * crop, mining * metal, math * forest, smith * metal,
                  climb * mountain, cap_access[:, s] / (turn[batch] + 1))
        if len(fields) != len(FIELDS):
            raise ValueError("settlement schema changed")
        sides.append(torch.stack(fields, 1))
    meta = torch.stack((ours, theirs, free, risk, access[:, 0], access[:, 1]), 1)
    return torch.cat((meta, *sides), 1), (city | neutral).sum(1)


def pool(meta, values, denial):
    """Expose separate contributions to the critic, with no fixed bonus for denial."""
    ours, theirs, free, loss, access, rival = meta.unbind(-1)
    own_value, rival_value = values.unbind(-1)
    return torch.stack((
        ours * own_value, theirs * rival_value, loss * own_value,
        denial * loss * rival_value, free * access * own_value, free * rival * rival_value,
        denial * ours * rival * rival_value, denial * theirs * access * own_value,
    ), -1).sum(-2)


class SettlementCritic(nn.Module):
    """One shared site encoder scores the same location from both players' viewpoints."""
    def __init__(self, denial):
        super().__init__()
        self.base = mlp(WIDTH, 32, 1)
        self.denial = denial
        self.site = mlp(len(FIELDS), 12, 1)
        self.extra = nn.Linear(4 + len(POOLS), 32, bias=False)
        nn.init.zeros_(self.extra.weight)

    def values(self, sites):
        pair = sites[..., len(META):].unflatten(-1, (2, len(FIELDS)))
        return F.softplus(self.site(pair).squeeze(-1))

    def forward(self, x):
        base = self.base[0](x[..., :WIDTH])
        sites = x[..., WIDTH+4:].unflatten(-1, (-1, TOKEN))
        pooled = pool(sites[..., :len(META)], self.values(sites), self.denial)
        extra = torch.cat((x[..., WIDTH:WIDTH+4], pooled), -1)
        return self.base[2]((base + self.extra(extra)).relu())
