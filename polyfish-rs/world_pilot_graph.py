"""Map and graph encoders for the versioned Polyfish pilot."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_common import Block, mlp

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
    "fog_masked384": Arm(384, graph=True, edges=True, successor_decode=True, villages=True,
                         enemy_supervise=True),
    "fog384": Arm(384, graph=True, edges=True, successor_decode=True, villages=True,
                  enemy_supervise=True, enemy_consume=True),
    "structured384": Arm(384, graph=True, edges=True, successor_decode=True),
    "units384_control": Arm(384, graph=True, edges=True, successor_decode=True),
    "units384": Arm(384, graph=True, edges=True, successor_decode=True),
    "units256": Arm(256, graph=True, edges=True, successor_decode=True),
}


def pack(frame):
    x = np.zeros(PACKED, dtype=np.float32)
    x[:OBS] = frame["observation"]
    nodes = np.asarray(frame["nodes"], dtype=np.float32)
    x[OBS:OBS + nodes.size] = nodes.reshape(-1)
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
                1, index[..., :1], valid.reshape(b, -1, 1).to(nodes.dtype))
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
        for layer in (self.fast[-1], self.pre[-1], self.reply[-1],
                      self.fast_map, self.pre_map, self.reply_map):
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
        local = h.flatten(2).transpose(1, 2).gather(
            1, node_tile.clamp_max(120).unsqueeze(-1).expand(-1, -1, 32))
        local = local * ((kind == 2) | (kind == 5)).unsqueeze(-1)
        nodes = self.node_input(torch.cat((self.kind(kind), identity, local, rows[:, :, 4:12],
                                           rows[:, :, 1:2]), -1)) * active.unsqueeze(-1)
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
        return self.goal_fc(torch.cat((self.goal_kind(goals[:, 0]), self.goal_tile(goals[:, 1]),
                                       goals[:, 2:3].to(torch.float32) / 30), 1))

    def move_embedding(self, moves):
        return self.move_fc(torch.cat((self.move_type(moves[:, 0]), self.move_source(moves[:, 1]),
                                       self.move_dest(moves[:, 2]), self.move_option(moves[:, 3])), 1))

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
        planes = torch.cat((self.tile_plane(goals[:, 1]),
                            context.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 11, 11)), 1)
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
        return torch.cat((self.proposer(source), self.direct(source).tanh(),
                          self.value(target).tanh(), target), 1)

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
