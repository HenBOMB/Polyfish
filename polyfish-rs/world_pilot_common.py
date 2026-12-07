"""Shared building blocks for the graph world model."""

import json

import torch
from torch import nn
from torch.nn import functional as F

try:
    import orjson
except ImportError:
    orjson = None


def parse_json(data):
    return orjson.loads(data) if orjson is not None else json.loads(data)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c1 = nn.Conv2d(width, width, 3, padding=1)
        self.n1 = nn.GroupNorm(4, width)
        self.c2 = nn.Conv2d(width, width, 3, padding=1)
        self.n2 = nn.GroupNorm(4, width)

    def forward(self, x):
        return F.relu(x + self.n2(self.c2(F.relu(self.n1(self.c1(x))))))


def mlp(input_dim, hidden, output_dim):
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, output_dim))


def update_ema(target, model, decay=0.995):
    with torch.no_grad():
        for t, p in zip(target.parameters(), model.parameters()):
            t.lerp_(p, 1-decay)
