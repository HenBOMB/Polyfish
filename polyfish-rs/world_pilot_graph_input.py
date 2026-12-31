"""Structured graph-pilot input. The legacy frame remains the reconstruction label."""

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from world_pilot_common import mlp
from world_pilot_graph import BOARD, MAP, NODE, NODES, OBS, GraphPilot

INPUT_SCHEMA = "polyfish-graph-input-v3"
UNIT_ARMS = ("units384_control", "units384", "units256")
LOCAL_FIELDS = (*range(8, 14), 25, 26, 28, 29, 31, 34, 36, 38, 39, 40, 41, 42,
                *range(45, 55), 56, 57)
CITY_FIELDS = (32, 35, 33, 37, 55)
MAP_CHANNELS = 5 + len(LOCAL_FIELDS)
SUMMARY_WIDTH = 38
NODE_FIELDS = NODE - 3
VISIBLE_FIELD = 4 + LOCAL_FIELDS.index(38)
UNIT_OWNER_FIELD = 4 + LOCAL_FIELDS.index(25)
UNIT_STATUS_FIELDS = tuple(4 + LOCAL_FIELDS.index(i) for i in (26, 28, 29, 45, 47, 50))

GraphInput = Tuple[Tensor, Tensor]  # Edges, nodes.
Observation = Tuple[Tensor, Tensor, GraphInput]  # Map, summary, graph.
CompactedObservation = Tuple[Tensor, Tensor, GraphInput, Tensor]  # Includes per-tile unit indices.


def structure_packed(x: Tensor, node_limit: int = NODES,
                     categories: Optional[Tensor] = None) -> Observation:
    board = x[:, :MAP].reshape(-1, 70, BOARD)
    rows = x[:, OBS:OBS + node_limit * NODE].reshape(-1, node_limit, NODE)

    def category(start, stop):
        planes = board[:, start:stop]
        return (planes.argmax(1) + 1) * (planes.amax(1) > .5)

    def bits(start):
        weights = board.new_tensor([1, 2, 4, 8, 16, 32]).view(1, 6, 1)
        return (board[:, start:start + 6] * weights).sum(1)

    if categories is None:
        categories = torch.stack((category(0, 8), category(16, 25), bits(58), bits(64)), 1)
    planes = torch.cat((categories, board[:, LOCAL_FIELDS], x[:, None, -BOARD:]), 1)
    summary = torch.cat((x[:, MAP + 1:MAP + 34], x[:, OBS - 1:OBS], rows[:, 0, 4:8]), 1)

    nodes = rows[:, :, :NODE_FIELDS].clone()
    nodes[:, :2, 4:] = 0
    city = nodes[:, :, 0] == 2
    tile = nodes[:, :, 2].long().clamp_max(BOARD - 1)
    city_values = board[:, CITY_FIELDS].gather(2, tile[:, None].expand(-1, len(CITY_FIELDS), -1))
    nodes[:, :, 4:9] = torch.where(city[:, :, None], city_values.transpose(1, 2), nodes[:, :, 4:9])
    return planes.reshape(-1, MAP_CHANNELS, 11, 11), summary, (rows[:, :, NODE_FIELDS:].long() - 1, nodes)


class StructuredGraphPilot(GraphPilot):
    def __init__(self, arm, horizon):
        super().__init__(arm, horizon)
        self.terrain_category = nn.Embedding(9, 4, padding_idx=0)
        self.resource_category = nn.Embedding(10, 4, padding_idx=0)
        self.structure_category = nn.Embedding(64, 6, padding_idx=0)
        self.unit_category = nn.Embedding(64, 8, padding_idx=0)
        self.stem = nn.Conv2d(MAP_CHANNELS - 4 + 22, 32, 3, padding=1)
        self.flat = mlp(SUMMARY_WIDTH, 64, 64)
        self.global_state = nn.Linear(32 + 64 + 64, self.latent)
        self.visible_field = VISIBLE_FIELD

    def input_from_packed(self, x):
        return structure_packed(x)

    def encode_spatial(self, board):
        terrain = self.terrain_category(board[:, 0].long())
        resource = self.resource_category(board[:, 1].long())
        structure = self.structure_category(board[:, 2].long())
        units = self.unit_category(board[:, 3].long())
        categories = torch.cat((terrain, resource, structure, units), -1).permute(0, 3, 1, 2)
        planes = torch.cat((categories, board[:, 4:-1], board[:, -1:] * float(self.villages)), 1)
        return self.encode_map(planes, board[:, self.visible_field])

    def encode(self, inputs: Observation):
        board, summary, (edges, nodes) = inputs
        h, fog = self.encode_spatial(board)
        graph = self.graph_context(h, nodes, edges)
        z = self.global_state(torch.cat((h.mean((2, 3)), self.flat(summary), graph), 1)).tanh()
        return h, z, fog

    @torch.jit.export
    def plans(self, inputs: Observation, goals, owners):
        h, z, _ = self.encode(inputs)
        return self.score_plans(h, z, goals, owners)

    @torch.jit.export
    def moves(self, inputs: Observation, goals, targets, moves, owners):
        h, z, _ = self.encode(inputs)
        return self.score_actors(h, z, goals, targets, moves, owners)

    @torch.jit.export
    def mixed(self, inputs: Observation, goals, owners, actor_goals,
              targets, moves, move_owners):
        h, z, _ = self.encode(inputs)
        plans = self.score_plans(h, z, goals, owners)
        actions = self.score_actors(h, z, actor_goals, targets, moves, move_owners)
        return torch.cat((plans.flatten(), actions))

    def forward(self, inputs: Observation, goals, owners):
        return self.plans(inputs, goals, owners)


class UnitGraphPilot(StructuredGraphPilot):
    def __init__(self, arm, horizon):
        super().__init__(arm, horizon)
        self.use_unit_nodes = arm != "units384_control"
        self.kind = nn.Embedding(6, 8, padding_idx=0)
        self.unit_to_map = nn.Linear(64, 32, bias=False)
        self.owner_field = UNIT_OWNER_FIELD
        self.graph_node_limit = NODES
        self.unit_node_limit = BOARD
        self.register_buffer("status_fields", torch.tensor(UNIT_STATUS_FIELDS))
        self.register_buffer("tile_ids", torch.arange(BOARD))

    def input_from_packed(self, x):
        return structure_packed(x, self.graph_node_limit)

    def unit_rows(self, board):
        n = board.size(0)
        tiles = self.tile_ids.unsqueeze(0).expand(n, -1)
        if not self.use_unit_nodes:
            return board.new_zeros((n, 121, 12)), self.tile_ids.new_full((n, 121, 3), -1), tiles

        unit = board[:, 3].flatten(1)
        owner = board[:, self.owner_field].flatten(1)
        present = (unit > 0) & (owner != 0)
        stats = board.index_select(1, self.status_fields).flatten(2)
        positions = self.tile_ids
        if self.unit_node_limit < 121:
            order = tiles + (~present).long() * 121
            tiles = order.topk(self.unit_node_limit, dim=1, largest=False).indices
            unit, owner, present = unit.gather(1, tiles), owner.gather(1, tiles), present.gather(1, tiles)
            stats = stats.gather(2, tiles.unsqueeze(1).expand(-1, stats.size(1), -1))
            positions = tiles
        tile = positions.to(dtype=board.dtype).expand_as(unit)
        x = positions.remainder(11).to(dtype=board.dtype) / 10
        y = positions.div(11, rounding_mode="floor").to(dtype=board.dtype) / 10
        coords = torch.stack((x, y), -2).expand(n, -1, -1)
        rows = torch.cat((torch.stack((present.to(dtype=board.dtype) * 5, owner, tile, unit), 1),
                          stats, coords), 1).transpose(1, 2)
        links = self.tile_ids.new_full((n, tiles.size(1), 3), -1)
        links[:, :, 0] = torch.where(present, (owner < 0).long(), links[:, :, 0])
        return rows * present.unsqueeze(-1), links, tiles

    def encode(self, inputs: Observation):
        h, raw_z, fog = self.encode_pre_tanh(inputs)
        return h, raw_z.tanh(), fog

    def encode_pre_tanh(self, inputs: Observation):
        board, summary, (edges, rows) = inputs
        h, fog = self.encode_spatial(board)
        units, unit_edges, unit_tiles = self.unit_rows(board)
        tech = self.tech(rows[:, :, 3].long()) * (rows[:, :, :1] == 3)
        unit_identity = F.pad(self.unit_category(units[:, :, 3].long()), (0, 8))
        nodes, active = self.graph_nodes(h, torch.cat((rows, units), 1), torch.cat((edges, unit_edges), 1),
                                         torch.cat((tech, unit_identity), 1))
        graph = self.pool_graph(nodes, active)
        spatial_units = self.unit_to_map(nodes[:, -units.size(1):]).transpose(1, 2)
        if units.size(1) < 121:
            slots = unit_tiles.unsqueeze(1).expand(-1, spatial_units.size(1), -1)
            spatial_units = spatial_units.new_zeros((h.size(0), h.size(1), 121)).scatter(2, slots, spatial_units)
        h = h + spatial_units.reshape_as(h)
        raw_z = self.global_state(torch.cat((h.mean((2, 3)), self.flat(summary), graph), 1))
        return h, raw_z, fog

    @torch.jit.export
    def compact_mixed(self, inputs: CompactedObservation, goals, owners, actor_goals,
                      targets, moves, move_owners):
        board, summary, (edges, rows), unit_indices = inputs
        h, _ = self.encode_spatial(board)
        kind = rows[:, :, 0].long()
        identity = rows[:, :, 3].long()
        tech = self.tech(torch.where(kind == 3, identity, 0)) * (kind == 3).unsqueeze(-1)
        units = self.unit_category(torch.where(kind == 5, identity, 0)) * (kind == 5).unsqueeze(-1)
        nodes, active = self.graph_nodes(h, rows, edges, tech + F.pad(units, (0, 8)))
        graph = self.pool_graph(nodes, active)
        spatial_units = nodes.gather(1, unit_indices.clamp_min(0).unsqueeze(-1).expand(-1, -1, 64))
        spatial_units = spatial_units * (unit_indices >= 0).unsqueeze(-1)
        h = h + self.unit_to_map(spatial_units).transpose(1, 2).reshape_as(h)
        z = self.global_state(torch.cat((h.mean((2, 3)), self.flat(summary), graph), 1)).tanh()
        plans = self.score_plans(h, z, goals, owners)
        actions = self.score_actors(h, z, actor_goals, targets, moves, move_owners)
        return torch.cat((plans.flatten(), actions))


def make_model(arm, horizon):
    if arm in UNIT_ARMS:
        return UnitGraphPilot(arm, horizon)
    return StructuredGraphPilot(arm, horizon) if arm == "structured384" else GraphPilot(arm, horizon)
