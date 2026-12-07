"""Explicit settlement tokens for within-turn forecasts on known tiles."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_city_head import CITY_FIELD
from world_pilot_common import mlp
from world_pilot_graph import BOARD

VILLAGE_STRUCTURE = 2
STRUCTURE_FIELD = 1


def settlement_mask(observed):
    known = observed.flags[:, 3] > .5
    present = (observed.categories[CITY_FIELD] != 0) | (observed.categories[STRUCTURE_FIELD] == VILLAGE_STRUCTURE)
    return (known & present).flatten(1)


@dataclass(frozen=True)
class SettlementState:
    boards: int
    board_ids: torch.Tensor
    tile_ids: torch.Tensor
    owner_logits: torch.Tensor

    def at_sites(self, planes):
        return planes.flatten(1)[self.board_ids, self.tile_ids]

    def decode(self):
        owners = self.tile_ids.new_zeros((self.boards, BOARD))
        owners[self.board_ids, self.tile_ids] = self.owner_logits.argmax(1)
        return owners.reshape(-1, 11, 11)


def encode_settlements(observed):
    support = settlement_mask(observed)
    board_ids, tile_ids = support.nonzero(as_tuple=True)
    owner = observed.categories[CITY_FIELD].flatten(1)[board_ids, tile_ids]
    logits = 4. * F.one_hot(owner, 3).float()
    return SettlementState(len(support), board_ids, tile_ids, logits)


class SettlementTransition(nn.Module):
    """Learn ownership dynamics in the latent carried by observed settlement sites."""

    def __init__(self):
        super().__init__()
        self.update = mlp(32 + 32 + 3 + 12 + 2, 64, 3)
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, state, starting_h, predicted_h, moves):
        ids, sites = state.board_ids, state.tile_ids
        before = starting_h.flatten(2).transpose(1, 2)[ids, sites]
        after = predicted_h.flatten(2).transpose(1, 2)[ids, sites]
        actions = moves[ids]
        action_kind = F.one_hot(actions[:, 0], 12)
        local = actions[:, 1:3] == sites[:, None]
        context = torch.cat((before, after - before, state.owner_logits.softmax(1), action_kind, local), dim=1)
        logits = state.owner_logits + self.update(context)
        return SettlementState(state.boards, ids, sites, logits)
