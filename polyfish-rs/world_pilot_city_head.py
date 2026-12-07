"""Frozen city ownership correction shared by real and predicted readouts."""

import torch
from torch import nn

from world_pilot_bottom_up import FIELDS

CITY_FIELD = next(i for i, (name, _, _) in enumerate(FIELDS) if name == "city")
SCHEMA = "polyfish-city-refinement-v1"


class CityRefinement(nn.Conv2d):
    """Use a corrected copy of the embedding for the frozen city head."""

    def __init__(self, channels=32):
        super().__init__(channels, channels, 1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, h):
        return h + super().forward(h)


def city_logits(readout, adapter, h):
    return readout(adapter(h) if adapter is not None else h)[CITY_FIELD]


def corrected_fields(readout, h, adapter):
    fields = readout(h)
    if adapter is None:
        return fields
    owners = city_logits(readout, adapter, h)
    return (*fields[:CITY_FIELD], owners, *fields[CITY_FIELD + 1:])


def load_city_refinement(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("schema") != SCHEMA or checkpoint.get("channels") != 32:
        raise ValueError("unsupported city correction")
    correction = CityRefinement(checkpoint["channels"]).to(device)
    correction.load_state_dict(checkpoint["state"])
    return correction.eval().requires_grad_(False)
