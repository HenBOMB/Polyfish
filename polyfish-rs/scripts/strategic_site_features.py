"""Observed military and settlement features for the offline five-exchange audit."""

import json
import subprocess
from pathlib import Path

import torch
from torch.nn import functional as F

from strategic_portfolio_targets import BOARD, MAP, OBS, X, Y

DIST = torch.maximum((X[:, None] - X).abs(), (Y[:, None] - Y).abs())
LOCAL = ((DIST > 0) & (DIST <= 3)).float()
RISK = ("enemy_proximity", "siege", "attack_in_reach", "besieger_strength",
        "garrison", "walled_garrison", "relief_in_reach", "relief_during_siege")
PROBES = {"distance": 1, "pressure": 4, "supported": len(RISK)}
SITE = ("ours", "theirs", "neutral", "capital", "level", "walls", "value_us", "value_them",
        "value_neutral", *RISK)
ARMY = ("our_strength", "visible_enemy_strength", "visible_balance")
VALUE = ("our_levels", "visible_enemy_levels", "our_walls", "our_value", "their_value",
         "neutral_value", "best_neutral_us", "best_neutral_them")
EXPOSURE = ("max_city_risk", "expected_cities_lost", "value_at_risk", "opponent_gain_at_risk")


def unit_table():
    root = Path(__file__).resolve().parents[1]
    command = ["cargo", "run", "--quiet", "--locked", "--no-default-features", "--example", "strategic_unit_table"]
    return torch.tensor(json.loads(subprocess.check_output(command, cwd=root)), dtype=torch.float32)


def regions(packed):
    raw = packed[:, :MAP].reshape(-1, 70, BOARD)
    known = raw[:, 38] > 0.5
    city = known & (raw[:, 30] > 0.5)
    neutral = known & (raw[:, 43] > 0.5) & ~city & (raw[:, 12] == 0)
    return raw, known, city, neutral


def owned(packed):
    raw, _, city, _ = regions(packed)
    return city & (raw[:, 31] > 0)


def local_value(level, sites, held):
    # Count other sites newly served if this were our only nearby production base.
    already_served = held.float() @ LOCAL
    other_targets = (sites & ~held).float()
    extra = (other_targets * (already_served == 0)) @ LOCAL
    unique = (other_targets * (already_served == 1)) @ LOCAL
    return level + torch.where(held, unique, extra)


def features(packed, table):
    """Each row is a single fogged observation. Unit details are aggregated here."""
    raw, known, city, neutral = regions(packed)
    ours, theirs = city & (raw[:, 31] > 0), city & (raw[:, 31] < 0)
    sites = city | neutral
    index = (raw[:, 64:70].long() * (1 << torch.arange(6))[:, None]).sum(1).masked_fill(~known, 0)
    cost, attack, defense, hp, reach = table[index].unbind(-1)
    friendly = known & (raw[:, 25] > 0)
    enemy = known & (raw[:, 25] < 0)
    health = raw[:, 26].clamp(0, 1)
    strength = cost.clamp_min(0) * health
    own = (strength * friendly).sum(1)
    visible = (strength * enemy).sum(1)
    army = torch.stack((own, visible, own - visible), dim=1)

    # Dash can extend attack reach. Stationary fire only counts within attack range.
    force = health * attack.clamp_min(0)
    def in_reach(mask):
        return sum((force * mask * (reach == d)) @ ((DIST > 0) & (DIST <= d)).float()
                   for d in range(1, 6))

    nearest = DIST.masked_fill(~enemy[:, None], BOARD).amin(-1)
    proximity = torch.where(nearest == BOARD, 0., 1. / (1. + nearest))
    siege = enemy & ours
    durability = health * defense * hp / 10
    walls = (raw[:, 35] > 0) & city
    garrison = durability * friendly
    relief = in_reach(friendly)
    level = (raw[:, 32] * 10).round() * city + neutral.float()
    values = (local_value(level, sites, ours), local_value(level, sites, theirs), level + sites.float() @ LOCAL)
    risk = (proximity, siege, in_reach(enemy), durability * enemy,
            garrison, garrison * walls, relief, relief * siege)
    tokens = torch.stack((ours, theirs, neutral, city & (raw[:, 34] > 0), level, walls, *values, *risk), dim=-1)
    return army, tokens * sites.unsqueeze(-1)


def fit_probe(inputs, labels, width):
    """Monotone logistic estimate of losing an owned city within two exchanges."""
    # Adding support at fixed pressure can only reduce the estimated danger.
    signs = inputs.new_tensor([1] * 4 + [-1] * 4)[:width]
    scale = inputs[:, :width].std(0).clamp_min(0.1)
    x = inputs[:, :width] * (signs / scale)
    weight = torch.zeros(width, requires_grad=True)
    bias = torch.tensor(-2., requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=0.05)
    history = []
    for step in range(401):
        loss = F.binary_cross_entropy_with_logits(x @ weight + bias, labels)
        if step % 50 == 0:
            history.append(float(loss.detach()))
        if step == 400:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            weight.clamp_(min=0.)
    return {"weight": weight.detach() * signs / scale, "bias": bias.detach(), "train_bce": history}


def estimate(probe, inputs):
    return (inputs[..., :len(probe["weight"])] @ probe["weight"] + probe["bias"]).sigmoid()


def summarize_sites(tokens, probe):
    ours, theirs, neutral, _, level, walls, us, them, general = tokens[..., :9].unbind(-1)
    risk = estimate(probe, tokens[..., -len(RISK):]) * ours
    values = torch.stack(((ours * level).sum(-1), (theirs * level).sum(-1), (ours * walls).sum(-1),
                          (ours * us).sum(-1), (theirs * them).sum(-1), (neutral * general).sum(-1),
                          (neutral * us).amax(-1), (neutral * them).amax(-1)), dim=-1)
    exposed = torch.stack((risk.amax(-1), risk.sum(-1), (risk * us).sum(-1), (risk * them).sum(-1)), dim=-1)
    return values, exposed, risk


def clock(packed):
    return (packed[:, OBS + 8] * 30).round()
