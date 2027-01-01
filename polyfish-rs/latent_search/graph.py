"""Graph encoder and action-conditioned world model for packed observations."""

import json
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn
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
            t.lerp_(p, 1 - decay)


SCHEMA = "polyfish-graph-pilot-v2"
BOARD = 121
CHANNELS = 70
MAP = BOARD * CHANNELS
OBS = 8547
NODES = 320
NODE = 15
PACKED = OBS + NODES * NODE + BOARD
VISIBILITY = 38
TECH_BEGIN = MAP + 34
TECHS = OBS - 1 - TECH_BEGIN


@dataclass(frozen=True)
class Arm:
    latent: int
    graph: bool = False
    edges: bool = False
    roads: bool = False
    successor_decode: bool = False
    villages: bool = False
    enemy_supervise: bool = False
    enemy_consume: bool = False


ARMS = {
    "flat256": Arm(256),
    "nodes256": Arm(256, graph=True),
    "graph256": Arm(256, graph=True, edges=True),
    "graph384": Arm(384, graph=True, edges=True),
    "road384": Arm(384, graph=True, edges=True, roads=True),
    "decode384": Arm(384, graph=True, edges=True, successor_decode=True),
    "village384": Arm(384, graph=True, edges=True, successor_decode=True, villages=True),
    "fog_masked384": Arm(
        384, graph=True, edges=True, successor_decode=True, villages=True, enemy_supervise=True
    ),
    "fog384": Arm(
        384,
        graph=True,
        edges=True,
        successor_decode=True,
        villages=True,
        enemy_supervise=True,
        enemy_consume=True,
    ),
    "structured384": Arm(384, graph=True, edges=True, successor_decode=True),
    "units384_control": Arm(384, graph=True, edges=True, successor_decode=True),
    "units384": Arm(384, graph=True, edges=True, successor_decode=True),
    "units256": Arm(256, graph=True, edges=True, successor_decode=True),
}


def pack(frame):
    x = np.zeros(PACKED, dtype=np.float32)
    x[:OBS] = frame["observation"]
    nodes = np.asarray(frame["nodes"], dtype=np.float32)
    x[OBS : OBS + nodes.size] = nodes.reshape(-1)
    x[-BOARD:] = frame["village"]
    return x


def goal_codes(goals):
    return [[g["kind"], g["tile"] if g["tile"] >= 0 else BOARD, g["reserve"]] for g in goals]


class GraphLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.outgoing = nn.Linear(64, 64, bias=False)
        self.incoming = nn.Linear(64, 64, bias=False)
        self.edge_type = nn.Parameter(torch.ones(3, 64))
        self.update = nn.Linear(64, 64)
        self.norm = nn.LayerNorm(64)
        self.spread_missing_edges = False

    def forward(self, nodes, active, links, edges: bool):
        values = nodes
        if edges:
            b, n, d = nodes.shape
            if self.spread_missing_edges:
                # Invalid edges contribute zero. Spread those indexed writes across nodes.
                idx = torch.where(links >= 0, links, torch.arange(n, device=links.device).view(1, n, 1))
            else:
                idx = links.clamp_min(0)
            index = idx.reshape(b, -1, 1).expand(-1, -1, d)
            valid = (links >= 0).unsqueeze(-1) & active.unsqueeze(2)
            fetched = self.outgoing(nodes).gather(1, index).reshape(b, n, 3, d)
            valid = valid & active.gather(1, idx.reshape(b, -1, 1)).reshape(b, n, 3, 1)
            outgoing = (fetched * self.edge_type * valid).sum(2)
            messages = (self.incoming(nodes).unsqueeze(2) * self.edge_type * valid).reshape(b, -1, d)
            incoming = torch.zeros_like(nodes).scatter_add(1, index, messages)
            counts = torch.zeros_like(nodes[..., :1]).scatter_add(
                1, index[..., :1], valid.reshape(b, -1, 1).to(nodes.dtype)
            )
            values = nodes + outgoing + incoming / counts.clamp_min(1)
        return self.norm(nodes + F.gelu(self.update(values))) * active


class GraphPilot(nn.Module):
    def __init__(self, arm, horizon="own"):
        super().__init__()
        config = ARMS[arm]
        self.latent = config.latent
        self.graph = config.graph
        self.edges = config.edges
        self.roads = config.roads
        self.successor_decode = config.successor_decode
        self.villages = config.villages
        self.enemy_supervise = config.enemy_supervise
        self.enemy_consume = config.enemy_consume
        self.own_horizon = horizon == "own"
        width = self.latent
        self.stem = nn.Conv2d(71, 32, 3, padding=1)
        self.norm = nn.GroupNorm(4, 32)
        self.enemy = nn.Conv2d(32, 1, 1)
        nn.init.constant_(self.enemy.bias, -3.2)
        self.belief_fusion = nn.Conv2d(1, 32, 1, bias=False)
        self.blocks = nn.Sequential(Block(32), Block(32))
        self.flat = mlp(77, 64, 64)
        self.kind = nn.Embedding(5, 8, padding_idx=0)
        self.tech = nn.Embedding(128, 16)
        self.node_input = nn.Linear(65, 64)
        self.graph_layers = nn.ModuleList([GraphLayer(), GraphLayer()])
        self.global_state = nn.Linear(96, width)
        self.goal_kind = nn.Embedding(3, 16)
        self.goal_tile = nn.Embedding(122, 32)
        self.goal_fc = mlp(49, 64, 64)
        self.move_type = nn.Embedding(12, 16)
        self.move_source = nn.Embedding(122, 16)
        self.move_dest = nn.Embedding(122, 16)
        self.move_option = nn.Embedding(193, 32)
        self.move_fc = mlp(80, 64, 64)
        self.proposer = mlp(width + 64, 128, 1)
        self.direct = mlp(width + 64, 128, 1)
        self.value = mlp(width, 128, 1)
        self.outcome = mlp(width, 128, 12)
        self.fast = mlp(width + 128, 256, width)
        self.pre = mlp(width + 96, 256, width)
        self.reply = mlp(width + 96, 256, width)
        self.move_map = nn.Linear(64, 8)
        self.fast_map = nn.Conv2d(42, 32, 3, padding=1)
        self.pre_map = nn.Conv2d(37, 32, 3, padding=1)
        self.reply_map = nn.Conv2d(37, 32, 3, padding=1)
        self.actor = mlp(3 * width + 128, 256, 1)
        self.board_decoder = nn.Conv2d(32, 70, 1)
        self.economy_decoder = mlp(width, 128, 4)
        self.tech_decoder = nn.Linear(width, TECHS)
        for layer in (
            self.fast[-1],
            self.pre[-1],
            self.reply[-1],
            self.fast_map,
            self.pre_map,
            self.reply_map,
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode_map(self, planes, visible):
        early = F.relu(self.norm(self.stem(planes)))
        fog = self.enemy(early).squeeze(1)
        if self.enemy_consume:
            p = fog.detach().sigmoid() * (visible < 0.5)
            early = early + self.belief_fusion(p.unsqueeze(1))
        return self.blocks(early), fog

    def graph_nodes(self, h, rows, links, identity):
        kind = rows[:, :, 0].long()
        active = (kind > 0) & ((kind != 4) | self.roads)
        node_tile = rows[:, :, 2].long()
        local = (
            h.flatten(2).transpose(1, 2).gather(1, node_tile.clamp_max(120).unsqueeze(-1).expand(-1, -1, 32))
        )
        local = local * ((kind == 2) | (kind == 5)).unsqueeze(-1)
        nodes = self.node_input(
            torch.cat((self.kind(kind), identity, local, rows[:, :, 4:12], rows[:, :, 1:2]), -1)
        ) * active.unsqueeze(-1)
        for layer in self.graph_layers:
            nodes = layer(nodes, active.unsqueeze(-1), links, self.edges)
        return nodes, active

    def pool_graph(self, nodes, active):
        return (nodes[:, :2].mean(1) + nodes.sum(1) / active.sum(1, keepdim=True).clamp_min(1)) / 2

    def graph_context(self, h, rows, links):
        tech = self.tech(rows[:, :, 3].long()) * (rows[:, :, :1] == 3)
        nodes, active = self.graph_nodes(h, rows, links, tech)
        return self.pool_graph(nodes, active)

    def input_from_packed(self, x):
        return x

    def encode_packed(self, x):
        return self.encode(self.input_from_packed(x))

    def encode(self, x):
        board = x[:, :8470].reshape(-1, 70, 11, 11)
        village = x[:, -121:].reshape(-1, 1, 11, 11) * float(self.villages)
        h, fog = self.encode_map(torch.cat((board, village), 1), board[:, 38])
        if self.graph:
            rows = x[:, 8547:-121].reshape(-1, 320, 15)
            context = self.graph_context(h, rows[:, :, :12], rows[:, :, 12:15].long() - 1)
        else:
            context = self.flat(x[:, 8470:8547])
        z = torch.tanh(self.global_state(torch.cat((h.mean((2, 3)), context), 1)))
        return h, z, fog

    def goal_embedding(self, goals):
        return self.goal_fc(
            torch.cat(
                (
                    self.goal_kind(goals[:, 0]),
                    self.goal_tile(goals[:, 1]),
                    goals[:, 2:3].to(torch.float32) / 30,
                ),
                1,
            )
        )

    def move_embedding(self, moves):
        return self.move_fc(
            torch.cat(
                (
                    self.move_type(moves[:, 0]),
                    self.move_source(moves[:, 1]),
                    self.move_dest(moves[:, 2]),
                    self.move_option(moves[:, 3]),
                ),
                1,
            )
        )

    def local(self, h, tile):
        pos = tile.clamp_max(120).reshape(-1, 1, 1).expand(-1, h.size(1), -1)
        return h.flatten(2).gather(2, pos).squeeze(2) * (tile < 121).unsqueeze(1)

    def tile_plane(self, tile):
        return F.one_hot(tile, 122)[:, :121].to(torch.float32).reshape(-1, 1, 11, 11)

    def slow(self, h, z, goals):
        g = self.goal_embedding(goals)
        local = self.local(h, goals[:, 1])
        kind = F.one_hot(goals[:, 0], 3).to(torch.float32)
        context = torch.cat((kind, goals[:, 2:3].to(torch.float32) / 30), 1)
        planes = torch.cat(
            (self.tile_plane(goals[:, 1]), context.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 11, 11)), 1
        )
        pre_h = h + self.pre_map(torch.cat((h, planes), 1))
        pre = z + self.pre(torch.cat((z, g, local), 1))
        reply_h = pre_h + self.reply_map(torch.cat((pre_h, planes), 1))
        reply = pre + self.reply(torch.cat((pre, g, self.local(pre_h, goals[:, 1])), 1))
        return pre_h, pre, reply_h, reply, g

    def fast_latent(self, h, z, moves, m):
        return z + self.fast(torch.cat((z, m, self.local(h, moves[:, 1]), self.local(h, moves[:, 2])), 1))

    def fast_state(self, h, z, moves):
        p = self.tile_plane(moves[:, 1])
        q = self.tile_plane(moves[:, 2])
        move = self.move_embedding(moves)
        context = self.move_map(move).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 11, 11)
        return h + self.fast_map(torch.cat((h, p, q, context), 1)), self.fast_latent(h, z, moves, move)

    def decode(self, h, z):
        return self.board_decoder(h), self.economy_decoder(z), self.tech_decoder(z)

    def actor_inputs(self, h, z, goal, target, moves, owners):
        g = self.goal_embedding(goal).index_select(0, owners)
        z = z.index_select(0, owners)
        m = self.move_embedding(moves)
        tiles = h.flatten(2).transpose(1, 2).reshape(-1, h.size(1))
        base = owners * 121
        a, b = moves[:, 1], moves[:, 2]
        source = tiles.index_select(0, base + a.clamp_max(120)) * (a < 121).unsqueeze(1)
        dest = tiles.index_select(0, base + b.clamp_max(120)) * (b < 121).unsqueeze(1)
        future = z + self.fast(torch.cat((z, m, source, dest), 1))
        return torch.cat((z, future, target.index_select(0, owners), g, m), 1)

    def score_actors(self, h, z, goal, target, moves, owners):
        return self.actor(self.actor_inputs(h, z, goal, target, moves, owners)).flatten()

    def score_plans(self, h, z, goals, owners):
        h = h.index_select(0, owners)
        z = z.index_select(0, owners)
        _, pre, _, reply, g = self.slow(h, z, goals)
        source = torch.cat((z, g), 1)
        target = pre if self.own_horizon else reply
        return torch.cat(
            (self.proposer(source), self.direct(source).tanh(), self.value(target).tanh(), target), 1
        )

    @torch.jit.export
    def plans(self, x, goals, owners):
        h, z, _ = self.encode(x)
        return self.score_plans(h, z, goals, owners)

    @torch.jit.export
    def moves(self, x, goals, targets, moves, owners):
        h, z, _ = self.encode(x)
        return self.score_actors(h, z, goals, targets, moves, owners)

    def forward(self, x, goals, owners):
        return self.plans(x, goals, owners)


INPUT_SCHEMA = "polyfish-graph-input-v3"
UNIT_ARMS = ("units384_control", "units384", "units256")
LOCAL_FIELDS = (*range(8, 14), 25, 26, 28, 29, 31, 34, 36, 38, 39, 40, 41, 42, *range(45, 55), 56, 57)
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


def structure_packed(x: Tensor, node_limit: int = NODES, categories: Optional[Tensor] = None) -> Observation:
    board = x[:, :MAP].reshape(-1, 70, BOARD)
    rows = x[:, OBS : OBS + node_limit * NODE].reshape(-1, node_limit, NODE)

    def category(start, stop):
        planes = board[:, start:stop]
        return (planes.argmax(1) + 1) * (planes.amax(1) > 0.5)

    def bits(start):
        weights = board.new_tensor([1, 2, 4, 8, 16, 32]).view(1, 6, 1)
        return (board[:, start : start + 6] * weights).sum(1)

    if categories is None:
        categories = torch.stack((category(0, 8), category(16, 25), bits(58), bits(64)), 1)
    planes = torch.cat((categories, board[:, LOCAL_FIELDS], x[:, None, -BOARD:]), 1)
    summary = torch.cat((x[:, MAP + 1 : MAP + 34], x[:, OBS - 1 : OBS], rows[:, 0, 4:8]), 1)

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
    def mixed(self, inputs: Observation, goals, owners, actor_goals, targets, moves, move_owners):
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
        rows = torch.cat(
            (torch.stack((present.to(dtype=board.dtype) * 5, owner, tile, unit), 1), stats, coords), 1
        ).transpose(1, 2)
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
        nodes, active = self.graph_nodes(
            h,
            torch.cat((rows, units), 1),
            torch.cat((edges, unit_edges), 1),
            torch.cat((tech, unit_identity), 1),
        )
        graph = self.pool_graph(nodes, active)
        spatial_units = self.unit_to_map(nodes[:, -units.size(1) :]).transpose(1, 2)
        if units.size(1) < 121:
            slots = unit_tiles.unsqueeze(1).expand(-1, spatial_units.size(1), -1)
            spatial_units = spatial_units.new_zeros((h.size(0), h.size(1), 121)).scatter(
                2, slots, spatial_units
            )
        h = h + spatial_units.reshape_as(h)
        raw_z = self.global_state(torch.cat((h.mean((2, 3)), self.flat(summary), graph), 1))
        return h, raw_z, fog

    @torch.jit.export
    def compact_mixed(
        self, inputs: CompactedObservation, goals, owners, actor_goals, targets, moves, move_owners
    ):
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
