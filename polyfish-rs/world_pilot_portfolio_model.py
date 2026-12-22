"""A graph world model conditioned on a set of unit and technology goals."""

import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_common import mlp
from world_pilot_graph import BOARD


SPATIAL_ORDER_KINDS = 4
SAVE_FOR_TECH = SPATIAL_ORDER_KINDS
ORDER_KINDS = SPATIAL_ORDER_KINDS + 1
ATTACK_ORDER = ORDER_KINDS
TECHNOLOGY_COUNT = 128
MAX_ORDERS = 7
DEFEND = 3


class PortfolioPilot(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.core = backbone
        self.order_kind = nn.Embedding(ORDER_KINDS, 16)
        self.order_embedding = mlp(16 + 4 * 32, 128, 64)
        self.tech_order_embedding = mlp(16 + backbone.tech.embedding_dim, 64, 64)
        self.order_count = nn.Embedding(MAX_ORDERS + 1, 64, padding_idx=0)
        self.count_head = mlp(backbone.latent + 64 + 1, 128, MAX_ORDERS + 1)
        self.pre_order_map = nn.Conv2d(2 * SPATIAL_ORDER_KINDS, 32, 3, padding=1, bias=False)
        self.reply_order_map = nn.Conv2d(2 * SPATIAL_ORDER_KINDS, 32, 3, padding=1, bias=False)
        self.matched_order = mlp(64 + 64 + 1, 64, 64)
        nn.init.normal_(self.order_count.weight[1:], std=0.1)
        for layer in (self.pre_order_map, self.reply_order_map):
            nn.init.normal_(layer.weight, std=0.01)

    def load_compatible_state_dict(self, state):
        """Load a current checkpoint or warm-start from a three-order checkpoint."""
        kind_weight = state.get("order_kind.weight")
        if kind_weight is None or kind_weight.shape != (SPATIAL_ORDER_KINDS, self.order_kind.embedding_dim):
            return self.load_state_dict(state)

        upgraded = state.copy()
        current = self.state_dict()
        for key in ("order_kind.weight", "order_count.weight", "count_head.2.weight", "count_head.2.bias"):
            old = state[key]
            new = current[key].clone()
            if old.shape != (4, *new.shape[1:]):
                raise ValueError(f"invalid legacy portfolio checkpoint shape for {key}: {old.shape}")
            new[:old.size(0)].copy_(old)
            upgraded[key] = new
        for key, value in self.tech_order_embedding.state_dict().items():
            upgraded.setdefault(f"tech_order_embedding.{key}", value)
        return self.load_state_dict(upgraded)

    @staticmethod
    def _tile_features(h, tiles):
        features = h.flatten(2).transpose(1, 2)
        return features.gather(1, tiles.unsqueeze(-1).expand(-1, -1, features.size(2)))

    @staticmethod
    def _masked_mean(features, active):
        features = features.masked_fill(~active.unsqueeze(-1), 0)
        return features.sum(1) / active.sum(1, keepdim=True).clamp_min(1)

    def _encode_orders(self, h, orders, active):
        if orders.ndim != 3 or orders.size(-1) != 3 or active.shape != orders.shape[:2]:
            raise ValueError("orders must be [batch, slots, 3] with a [batch, slots] mask")
        if orders.size(0) != h.size(0):
            raise ValueError("orders and board features must have the same batch size")
        kind, raw_source, raw_target = orders.masked_fill(~active.unsqueeze(-1), 0).unbind(-1)
        # Older checkpoints share the spatial Approach features with the Attack order.
        kind = kind.masked_fill(kind == ATTACK_ORDER, 1)
        technology = kind == SAVE_FOR_TECH
        spatial = active & ~technology
        source = raw_source.masked_fill(~spatial, 0)
        target = raw_target.masked_fill(~spatial, 0)
        destination = self.core.goal_tile(target)
        kind_embedding = self.order_kind(kind)
        # Map spatial orders to the legacy Reach/Defend features and learn a binding residual.
        legacy = self.core.goal_fc(torch.cat((self.core.goal_kind((kind == DEFEND).long()),
                                              destination, torch.zeros_like(destination[..., :1])), -1))
        binding = self.order_embedding(torch.cat((
            kind_embedding, self.core.goal_tile(source), destination,
            self._tile_features(h, source), self._tile_features(h, target)), -1))
        tech_features = self.core.tech(raw_target.masked_fill(~technology, 0))
        global_goal = self.tech_order_embedding(torch.cat((kind_embedding, tech_features), -1))
        encoded = torch.where(technology.unsqueeze(-1), global_goal, legacy + 0.1 * binding)
        return kind, source, target, encoded, spatial

    def _portfolio_context(self, encoded, active):
        if active.size(1) > MAX_ORDERS:
            raise ValueError(f"a portfolio supports at most {MAX_ORDERS} orders")
        return self._masked_mean(encoded, active) + self.order_count(active.sum(1))

    def propose(self, h, z, candidates, valid):
        """Return candidate logits and logits for each supported order count."""
        _, _, _, encoded, _ = self._encode_orders(h, candidates, valid)
        candidates_z = z.unsqueeze(1).expand(-1, candidates.size(1), -1)
        logits = self.core.proposer(torch.cat((candidates_z, encoded), -1)).squeeze(-1)
        available = valid.sum(1, keepdim=True).to(z.dtype).log1p()
        counts = self.count_head(torch.cat((z, self._masked_mean(encoded, valid), available), 1))
        return logits.masked_fill(~valid, 0), counts

    def forecast(self, h, z, orders, active):
        """Predict board and global latents before passing and after the reply."""
        kind, source, target, encoded, spatial = self._encode_orders(h, orders, active)
        context = self._portfolio_context(encoded, active)
        typed = F.one_hot(kind.masked_fill(~spatial, 0), SPATIAL_ORDER_KINDS).to(h.dtype)
        typed = typed * spatial.unsqueeze(-1)
        source_planes = (typed.unsqueeze(-1) * F.one_hot(source, BOARD).unsqueeze(2)).sum(1)
        target_planes = (typed.unsqueeze(-1) * F.one_hot(target, BOARD).unsqueeze(2)).sum(1)
        order_planes = torch.cat((source_planes, target_planes), 1).reshape_as(h[:, :2 * SPATIAL_ORDER_KINDS])
        destinations = target_planes.sum(1, keepdim=True).clamp_max(1).reshape_as(h[:, :1])
        defend = kind == DEFEND
        legacy = self._masked_mean(torch.stack((~defend, defend), -1).to(h.dtype), spatial)
        legacy = F.pad(legacy, (0, 2)).unsqueeze(-1).unsqueeze(-1).expand_as(h[:, :4])
        planes = torch.cat((destinations, legacy), 1)

        local = self._masked_mean(self._tile_features(h, target), spatial)
        pre_h = h + self.core.pre_map(torch.cat((h, planes), 1)) + self.pre_order_map(order_planes)
        pre_z = z + self.core.pre(torch.cat((z, context, local), 1))
        reply_local = self._masked_mean(self._tile_features(pre_h, target), spatial)
        reply_h = (pre_h + self.core.reply_map(torch.cat((pre_h, planes), 1))
                   + self.reply_order_map(order_planes))
        reply_z = pre_z + self.core.reply(torch.cat((pre_z, context, reply_local), 1))
        return pre_h, pre_z, reply_h, reply_z

    def policy(self, h, z, orders, active, target_z, moves, owners, *, fast_delta=True):
        """Score the legal action rows against their board's outstanding orders."""
        inputs = self.policy_inputs(h, z, orders, active, target_z, moves, owners, fast_delta=fast_delta)
        return self.core.actor(inputs).flatten()

    def goal_free_inputs(self, h, z, moves, owners):
        """Build actor inputs from the current board with an empty order context."""
        empty = moves.new_zeros((z.size(0), 1, 3))
        return self.policy_inputs(h, z, empty, empty[..., 0].bool(), z, moves, owners)

    def policy_inputs(self, h, z, orders, active, target_z, moves, owners, *, fast_delta=True):
        _, source, target, encoded, spatial = self._encode_orders(h, orders, active)
        context = self._portfolio_context(encoded, active).index_select(0, owners)
        move_features = self.core.move_embedding(moves)
        move_source, move_target = moves[:, 1], moves[:, 2]
        source_match = ((source.index_select(0, owners) == move_source.unsqueeze(1))
                        & spatial.index_select(0, owners))
        # Some actions, including capture, carry their only tile in the source field.
        endpoint = torch.where(move_target < BOARD, move_target, move_source)
        target_match = target.index_select(0, owners) == endpoint.unsqueeze(1)
        matching = self.matched_order(torch.cat((
            encoded.index_select(0, owners), move_features.unsqueeze(1).expand(-1, orders.size(1), -1),
            target_match.unsqueeze(-1).to(h.dtype)), -1))
        context = context + 0.1 * self._masked_mean(matching, source_match)

        tiles = h.flatten(2).transpose(1, 2).reshape(-1, h.size(1))
        base = owners * BOARD
        start = tiles.index_select(0, base + move_source.clamp_max(BOARD - 1)) * (move_source < BOARD).unsqueeze(1)
        end = tiles.index_select(0, base + move_target.clamp_max(BOARD - 1)) * (move_target < BOARD).unsqueeze(1)
        state = z.index_select(0, owners)
        future = state + self.core.fast(torch.cat((state, move_features, start, end), 1)) if fast_delta else state
        return torch.cat((state, future, target_z.index_select(0, owners), context, move_features), 1)
