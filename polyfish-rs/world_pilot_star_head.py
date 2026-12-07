"""Decode the banked star balance from a strategic embedding."""

import torch
from torch import nn
from torch.nn import functional as F

STAR_SCALE = 30
DISCRETE_WIDTH = .24


class StarReadout(nn.Module):
    def __init__(self, economy_decoder, max_stars, kind):
        super().__init__()
        hidden = economy_decoder[0]
        self.kind = kind
        self.readout = nn.Sequential(nn.Linear(hidden.in_features, hidden.out_features), nn.ReLU(),
                                     nn.Linear(hidden.out_features, 1))
        last = economy_decoder[-1]
        self.readout[0].load_state_dict(hidden.state_dict())
        self.readout[-1].load_state_dict({"weight": last.weight[:1] * STAR_SCALE,
                                          "bias": last.bias[:1] * STAR_SCALE})
        self.residual = nn.Sequential(nn.Linear(hidden.in_features, 192), nn.SiLU(),
                                      nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.register_buffer("balances", torch.arange(max_stars + 1, dtype=torch.float32))

    def center(self, z):
        return (self.readout(z) + self.residual(z)).squeeze(1)

    def balance_logits(self, center):
        return -.5 * ((center[:, None] - self.balances) / DISCRETE_WIDTH).square()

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
            return F.smooth_l1_loss(center, balance, beta=.04)
        logits = self.balance_logits(center)
        reading = logits.softmax(1) @ self.balances
        return F.cross_entropy(logits, balance.long()) + .1 * F.l1_loss(reading, balance)


def load_star_readout(path, economy_decoder, device):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["schema"] != "polyfish-star-readout-v1":
        raise ValueError("wrong star readout checkpoint schema")
    readout = StarReadout(economy_decoder, saved["max_stars"], saved["kind"])
    readout.load_state_dict(saved["state"])
    return readout.to(device).eval().requires_grad_(False)
