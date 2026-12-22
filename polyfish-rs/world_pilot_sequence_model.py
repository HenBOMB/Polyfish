"""Parallel tactical continuations conditioned on a frozen board and an exact legal root."""

import hashlib
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from world_pilot_graph import BOARD
from world_pilot_latent_proposals import END_TURN, NO_OPTION, SIDE, candidate_table


SCHEMA = "polyfish-latent-sequence-v1"
FOLLOWUPS = 4
END, PAD, VOCAB = 6505, 6506, 6507
WIDTH, HEADS, BLOCKS, DROPOUT = 128, 4, 3, 0.1


def canonicalize(ids, root):
    """Keep the first EndTurn, if any, and suppress everything after either stop."""
    stops = (ids[:, :-1] == PAD) | (ids[:, :-1] == END)
    earlier = torch.cat((root[:, :1] == END_TURN, stops), dim=1)
    return ids.masked_fill(earlier.cumsum(1, dtype=torch.int32) > 0, PAD)


class Attention(nn.Module):
    """Explicit projections and head layout shared with the native inference graph."""

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(WIDTH, WIDTH)
        self.k = nn.Linear(WIDTH, WIDTH)
        self.v = nn.Linear(WIDTH, WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.dropout = nn.Dropout(DROPOUT)

    @staticmethod
    def heads(x):
        return x.unflatten(-1, (HEADS, WIDTH // HEADS)).transpose(1, 2)

    def forward(self, x, memory, mask=None):
        q = self.heads(self.q(x))
        k = self.heads(self.k(memory))
        v = self.heads(self.v(memory))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(WIDTH // HEADS)
        if mask is not None:
            scores = scores.masked_fill(mask, -torch.inf)
        context = self.dropout(scores.softmax(-1)) @ v
        return self.out(context.transpose(1, 2).flatten(2))


class SequenceBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.cross_attn = Attention()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.norm3 = nn.LayerNorm(WIDTH)
        self.ff1 = nn.Linear(WIDTH, 2 * WIDTH)
        self.ff2 = nn.Linear(2 * WIDTH, WIDTH)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x, memory, mask=None):
        y = self.norm1(x)
        x = x + self.dropout(self.self_attn(y, y, mask))
        x = x + self.dropout(self.cross_attn(self.norm2(x), memory))
        return x + self.dropout(self.ff2(F.relu(self.ff1(self.norm3(x)))))


class _SequenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        stride, codes, source, dest, mask = candidate_table()
        if len(codes) != PAD or codes[END] != (END_TURN, BOARD, BOARD, NO_OPTION):
            raise ValueError("incompatible tactical vocabulary")
        self.register_buffer("codes", torch.tensor(codes), persistent=False)
        self.register_buffer("source_indices", torch.tensor(source), persistent=False)
        self.register_buffer("destination_indices", torch.tensor(dest), persistent=False)
        self.register_buffer("destination_mask", torch.tensor(mask), persistent=False)
        pos = torch.arange(BOARD)
        self.register_buffer("tiles", pos, persistent=False)
        x, y = pos % SIDE, pos // SIDE
        dx, dy = x[None, :] - x[:, None], y[None, :] - y[:, None]
        offsets = torch.stack((dx, dy, torch.maximum(dx.abs(), dy.abs())), dim=2)
        self.register_buffer("goal_offsets", F.pad(offsets.float() / (SIDE - 1),
                                                   (0, 0, 0, 0, 0, 1)), persistent=False)
        self.tile = nn.Linear(37, WIDTH)
        self.state = nn.Linear(256, WIDTH)
        self.goal_kind = nn.Embedding(3, 16)
        self.goal_tile = nn.Embedding(BOARD + 1, 32)
        self.goal = nn.Linear(49, WIDTH)
        self.move_type = nn.Embedding(12, 16)
        self.move_source = nn.Embedding(BOARD + 1, 16)
        self.move_dest = nn.Embedding(BOARD + 1, 16)
        self.move_option = nn.Embedding(NO_OPTION + 1, 32)
        self.root = nn.Linear(80, WIDTH)
        self.position = nn.Parameter(torch.randn(FOLLOWUPS, WIDTH))
        self.blocks = nn.ModuleList(SequenceBlock() for _ in range(BLOCKS))
        self.norm = nn.LayerNorm(WIDTH)
        self.local_tile = nn.Linear(WIDTH, 48)
        self.local_query = nn.Linear(WIDTH, 48)
        self.local = nn.Linear(48, stride)
        self.stop = nn.Linear(WIDTH, 2)

    def move_embedding(self, move):
        return self.root(torch.cat((self.move_type(move[..., 0]), self.move_source(move[..., 1]),
                                    self.move_dest(move[..., 2]), self.move_option(move[..., 3])), dim=-1))

    def conditioning(self, h, z, goal, root):
        # The caller can keep the encoder live elsewhere without backpropagating through it.
        flags = (root[:, None, 1:3] == self.tiles[None, :, None]).to(h.dtype)
        tile = self.tile(torch.cat((h.detach().flatten(2).transpose(1, 2),
                                    self.goal_offsets[goal[:, 1]], flags), dim=2))
        state = self.state(z.detach())
        g = self.goal(torch.cat((self.goal_kind(goal[:, 0]), self.goal_tile(goal[:, 1]),
                                 goal[:, 2:3].to(h.dtype) / 30), dim=1))
        r = self.move_embedding(root)
        memory = torch.cat((tile, state[:, None], g[:, None], r[:, None]), dim=1)
        x = self.position + r[:, None] + g[:, None] + state[:, None]
        return x, memory, tile

    def features(self, h, z, goal, root, draft_embedding=None):
        x, memory, tile = self.conditioning(h, z, goal, root)
        if draft_embedding is not None:
            x = x + draft_embedding
        for block in self.blocks:
            x = block(x, memory)
        return self.norm(x), tile

    def logits(self, x, tile):
        # Share source/route and destination evidence across absolute board positions.
        hidden = F.relu(self.local_tile(tile)[:, None] + self.local_query(x)[:, :, None])
        local = self.local(hidden).flatten(2)
        tactical = local.index_select(2, self.source_indices)
        tactical = tactical + local.index_select(2, self.destination_indices) * self.destination_mask
        return torch.cat((tactical, self.stop(x)), dim=2)


class SequenceGenerator(_SequenceModel):
    kind = "generator"

    def forward(self, h, z, goal, root):
        """Return [batch, 4, 6507] logits with no teacher actions or intermediate states."""
        return self.logits(*self.features(h, z, goal, root))


class SequenceRefiner(_SequenceModel):
    kind = "refiner"

    def __init__(self):
        super().__init__()
        self.draft = nn.Embedding(VOCAB, WIDTH)
        self.energy = nn.Linear(WIDTH, 1)

    def forward(self, h, z, goal, root, draft):
        """Return replacement logits and energy of the input draft (lower means more legal)."""
        x, tile = self.features(h, z, goal, root, self.draft(draft))
        return self.logits(x, tile), self.energy(x.mean(dim=1)).squeeze(-1)


def _codes_sha256(model):
    raw = model.codes.cpu().numpy().astype("<i4").tobytes()
    return hashlib.sha256(raw).hexdigest()


def save_sequence_checkpoint(model, output, backbone_digest, generator_digest=""):
    """Write Python and native weights. Refiner provenance uses the generator SafeTensors hash."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    kind = model.kind
    metadata = {"schema": SCHEMA, "kind": kind, "backbone_sha256": backbone_digest,
                "tactical_codes_sha256": _codes_sha256(model)}
    action_representation = getattr(model, "action_representation", "id")
    if action_representation != "id":
        metadata["action_representation"] = action_representation
    if kind == "refiner":
        if not generator_digest:
            raise ValueError("refiner requires a frozen generator digest")
        metadata["generator_sha256"] = generator_digest
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    torch.save({**metadata, "state": state}, output / f"{kind}.pt.tmp")
    buffers = {name: getattr(model, name).cpu().contiguous() for name in
               ("codes", "source_indices", "destination_indices", "destination_mask", "goal_offsets")}
    for name in ("codes", "source_indices", "destination_indices"):
        buffers[name] = buffers[name].int()
    save_file({f"{kind}.{k}": v for k, v in {**state, **buffers}.items()},
              output / f"{kind}.safetensors.tmp", metadata=metadata)
    for suffix in ("pt", "safetensors"):
        (output / f"{kind}.{suffix}.tmp").replace(output / f"{kind}.{suffix}")


def load_sequence_checkpoint(path, device="cpu", *, backbone_digest=None, generator_digest=None):
    """Restore a selected Python checkpoint, optionally pinning its frozen inputs."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    models = {"generator": SequenceGenerator, "refiner": SequenceRefiner}
    if saved.get("schema") != SCHEMA or saved.get("kind") not in models:
        raise ValueError("incompatible action sequence checkpoint")
    model = models[saved["kind"]]()
    if saved.get("tactical_codes_sha256") != _codes_sha256(model):
        raise ValueError("incompatible tactical vocabulary")
    if backbone_digest is not None and saved.get("backbone_sha256") != backbone_digest:
        raise ValueError("incompatible frozen backbone")
    if generator_digest is not None and saved.get("generator_sha256") != generator_digest:
        raise ValueError("incompatible frozen generator")
    model.load_state_dict(saved["state"])
    return model.to(device).eval()
