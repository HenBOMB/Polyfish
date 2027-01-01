"""CPU reference implementation for native sequence parity checks."""

import hashlib
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

BOARD, SIDE = 121, 11
ATTACK, STEP, CAPTURE, END_TURN, NO_OPTION = 1, 2, 3, 10, 192
SCHEMA = "polyfish-latent-sequence-v1"
FOLLOWUPS = 4
END, PAD, VOCAB = 6505, 6506, 6507
WIDTH, HEADS, BLOCKS, DROPOUT = 128, 4, 3, 0.1


def candidate_table():
    routes = [
        (family, dy, dx)
        for family, radius in ((ATTACK, 3), (STEP, 2))
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dx or dy
    ]
    stride = len(routes) + 3
    codes, source_indices, destination_indices, destination_mask = [], [], [], []
    for source in range(BOARD):
        sy, sx = divmod(source, SIDE)
        for slot, (family, dy, dx) in enumerate(routes):
            ty, tx = sy + dy, sx + dx
            if 0 <= ty < SIDE and 0 <= tx < SIDE:
                dest = ty * SIDE + tx
                codes.append((family, source, dest, NO_OPTION))
                source_indices.append(source * stride + slot)
                dest_slot = len(routes) + (1 if family == ATTACK else 2)
                destination_indices.append(dest * stride + dest_slot)
                destination_mask.append(1.0)
        codes.append((CAPTURE, source, BOARD, NO_OPTION))
        source_indices.append(source * stride + len(routes))
        destination_indices.append(0)
        destination_mask.append(0.0)
    codes.append((END_TURN, BOARD, BOARD, NO_OPTION))
    return stride, codes, source_indices, destination_indices, destination_mask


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
        self.register_buffer(
            "goal_offsets", F.pad(offsets.float() / (SIDE - 1), (0, 0, 0, 0, 0, 1)), persistent=False
        )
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
        return self.root(
            torch.cat(
                (
                    self.move_type(move[..., 0]),
                    self.move_source(move[..., 1]),
                    self.move_dest(move[..., 2]),
                    self.move_option(move[..., 3]),
                ),
                dim=-1,
            )
        )

    def conditioning(self, h, z, goal, root):
        # The caller can keep the encoder live elsewhere without backpropagating through it.
        flags = (root[:, None, 1:3] == self.tiles[None, :, None]).to(h.dtype)
        tile = self.tile(
            torch.cat((h.detach().flatten(2).transpose(1, 2), self.goal_offsets[goal[:, 1]], flags), dim=2)
        )
        state = self.state(z.detach())
        g = self.goal(
            torch.cat(
                (self.goal_kind(goal[:, 0]), self.goal_tile(goal[:, 1]), goal[:, 2:3].to(h.dtype) / 30), dim=1
            )
        )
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
    metadata = {
        "schema": SCHEMA,
        "kind": kind,
        "backbone_sha256": backbone_digest,
        "tactical_codes_sha256": _codes_sha256(model),
    }
    action_representation = getattr(model, "action_representation", "id")
    if action_representation != "id":
        metadata["action_representation"] = action_representation
    if kind == "refiner":
        if not generator_digest:
            raise ValueError("refiner requires a frozen generator digest")
        metadata["generator_sha256"] = generator_digest
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    torch.save({**metadata, "state": state}, output / f"{kind}.pt.tmp")
    buffers = {
        name: getattr(model, name).cpu().contiguous()
        for name in ("codes", "source_indices", "destination_indices", "destination_mask", "goal_offsets")
    }
    for name in ("codes", "source_indices", "destination_indices"):
        buffers[name] = buffers[name].int()
    save_file(
        {f"{kind}.{k}": v for k, v in {**state, **buffers}.items()},
        output / f"{kind}.safetensors.tmp",
        metadata=metadata,
    )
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


STOP = PAD
AR_PAD = VOCAB


class AutoregressiveSequence(SequenceGenerator):
    kind = "autoregressive"

    def __init__(self):
        super().__init__()
        causal = torch.ones((FOLLOWUPS, FOLLOWUPS), dtype=torch.bool).triu(diagonal=1)
        self.register_buffer("causal", causal, persistent=False)
        self.register_buffer("excluded", torch.arange(VOCAB) == END, persistent=False)

    def queries(self, query, memory, history):
        slots = history.shape[1] + 1
        prior = self.move_embedding(self.codes[history.clamp_max(END)])
        prior = prior.masked_fill(history[..., None] >= END, 0)
        x = query[:, :slots] + F.pad(prior, (0, 0, 1, 0))
        for block in self.blocks:
            x = block(x, memory, self.causal[:slots, :slots])
        return self.norm(x)

    def forward(self, h, z, goal, root, tokens):
        """Score every slot from the strictly earlier tokens in the supplied paths."""
        query, memory, tile = self.conditioning(h, z, goal, root)
        x = self.queries(query, memory, tokens[:, :-1])
        return self.logits(x, tile).masked_fill(self.excluded, -1e4)

    @torch.inference_mode()
    def decode(self, h, z, goal, root):
        """Return greedy tokens and conditional scores along their generated prefixes."""
        query, memory, tile = self.conditioning(h, z, goal, root)
        active = root[:, 0] != END_TURN
        history = root.new_empty((len(root), 0))
        scores = []
        for _ in range(FOLLOWUPS):
            x = self.queries(query, memory, history)
            raw = self.logits(x[:, -1:], tile).squeeze(1)
            allowed = torch.isfinite(raw) & ~self.excluded
            token = raw.masked_fill(~allowed, -torch.inf).argmax(-1)
            token = token.masked_fill(~allowed.any(dim=1), STOP)
            history = torch.cat((history, token.masked_fill(~active, AR_PAD)[:, None]), dim=1)
            active = active & (token < END)
            scores.append(raw.masked_fill(self.excluded, -1e4))
        return history, torch.stack(scores, dim=1)


def load_autoregressive(path, device="cpu", *, backbone_digest=None):
    """Restore a causal generator with optional frozen-backbone provenance checking."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != SCHEMA or saved.get("kind") != AutoregressiveSequence.kind:
        raise ValueError("incompatible autoregressive sequence checkpoint")
    model = AutoregressiveSequence()
    if saved.get("tactical_codes_sha256") != _codes_sha256(model):
        raise ValueError("incompatible tactical vocabulary")
    if backbone_digest is not None and saved.get("backbone_sha256") != backbone_digest:
        raise ValueError("incompatible frozen backbone")
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


INACTIVE, MASK = VOCAB, VOCAB + 1
ACTION_INPUT_PARAMETERS = {
    "id": {"draft.weight"},
    "structured_v1": {"action_input.weight", "action_input.bias"},
}
ACTION_INPUT_WIDTH = 89


def canonical(ids):
    stop = ids >= END
    earlier = F.pad(stop[:, :-1], (1, 0), value=False).cumsum(1) > 0
    return torch.where(earlier, INACTIVE, torch.where(stop, STOP, ids))


def duplicate(draft, root, catalog):
    codes = catalog[draft.clamp(0, END - 1)]
    equal = (draft[:, :, None] == draft[:, None, :]).tril(diagonal=-1).any(-1)
    same_root = (codes == root[:, None]).all(-1)
    return (draft < END) & (equal | same_root)


def structured_action_table(codes):
    """Precompute catalog features and source/destination gather indices for both staged models."""
    family, source, dest, option = codes[:END].unbind(-1)
    tiles = torch.stack((source, dest), dim=-1)
    has_tile = tiles < BOARD
    has_option = option < NO_OPTION
    xy = torch.stack((tiles % SIDE, tiles // SIDE), dim=-1)
    coords = xy.masked_fill(~has_tile[..., None], 0).float() / (SIDE - 1)
    delta = (xy[:, 1] - xy[:, 0]).masked_fill(~has_tile.all(-1, keepdim=True), 0).float() / (SIDE - 1)
    geometry = torch.cat(
        (
            F.one_hot(family, num_classes=12),
            coords.flatten(1),
            delta,
            (option.float() / NO_OPTION).masked_fill(~has_option, 0)[:, None],
            has_option[:, None],
            has_tile,
        ),
        dim=1,
    )
    geometry = F.pad(geometry, (0, 3, 0, MASK + 1 - END))
    geometry[MASK, 22] = 1
    geometry[END : STOP + 1, 23] = 1
    geometry[INACTIVE, 24] = 1
    return geometry, F.pad(tiles, (0, 0, 0, MASK + 1 - END), value=BOARD)


class MaskedSequence(SequenceGenerator):
    kind = "masked"

    def __init__(self, action_representation="id"):
        super().__init__()
        if action_representation not in ACTION_INPUT_PARAMETERS:
            raise ValueError(f"unknown staged action representation {action_representation!r}")
        self.action_representation = action_representation
        # Encoder-specific random draws must leave the scorer heads and training RNG aligned.
        with torch.random.fork_rng(devices=[]):
            if action_representation == "id":
                self.draft = nn.Embedding(VOCAB + 2, WIDTH)
                nn.init.normal_(self.draft.weight, std=0.02)
                with torch.no_grad():
                    self.draft.weight[MASK].zero_()
            else:
                self.action_input = nn.Linear(ACTION_INPUT_WIDTH, WIDTH)
                geometry, indices = structured_action_table(self.codes)
                self.register_buffer("action_geometry", geometry, persistent=False)
                self.register_buffer("action_tiles", indices, persistent=False)

    def structured_features(self, h, draft):
        """Gather observed starting-board tile features with a zero row for missing tiles."""
        tiles = F.pad(h.detach().flatten(2), (0, 1))
        indices = self.action_tiles[draft].flatten(1)[:, None].expand(-1, tiles.shape[1], -1)
        local = tiles.gather(2, indices).transpose(1, 2).reshape(*draft.shape, 2 * tiles.shape[1])
        return torch.cat((self.action_geometry[draft].to(h.dtype), local), dim=-1)

    def action_embedding(self, h, draft):
        if self.action_representation == "id":
            return self.draft(draft)
        return self.action_input(self.structured_features(h, draft))

    def forward(self, h, z, goal, root, draft):
        logits = self.logits(*self.features(h, z, goal, root, self.action_embedding(h, draft)))
        logits[..., END] = -1e4
        return logits


class SequenceScorer(MaskedSequence):
    kind = "sequence_scorer"

    def __init__(self, action_representation="id"):
        super().__init__(action_representation)
        self.local_error = nn.Linear(WIDTH + 1, 1)
        self.energy = nn.Linear(WIDTH, 1)

    def forward(self, h, z, goal, root, draft):
        x, _ = self.features(h, z, goal, root, self.action_embedding(h, draft))
        repeat = duplicate(draft, root, self.codes).to(x.dtype)
        local = self.local_error(torch.cat((x, repeat[..., None]), -1)).squeeze(-1)
        active = draft < END
        pool = (x * active[..., None]).sum(1) / active.sum(1, keepdim=True).clamp_min(1)
        max_local = local.masked_fill(~active, -1e4).amax(1)
        energy = self.energy(pool).squeeze(-1) + torch.where(active.any(1), F.softplus(max_local), 0)
        return local, energy


def calibration_features(local, energy, draft, root, catalog):
    repeat = duplicate(draft, root, catalog)
    first = repeat & (repeat.cumsum(1) == 1)
    position = torch.eye(FOLLOWUPS, device=draft.device).expand(len(draft), -1, -1)
    local_features = torch.cat((local[..., None], repeat[..., None], first[..., None], position), -1)
    energy_features = torch.stack((energy, repeat.sum(1), repeat.any(1)), -1)
    return local_features, energy_features


class CalibratedScorer(nn.Module):
    def __init__(self, base, calibration, device="cpu"):
        super().__init__()
        self.base = base
        for key in ("local", "energy", "bias"):
            self.register_buffer(key, torch.tensor(calibration[key], dtype=torch.float32, device=device))

    def forward(self, h, z, goal, root, draft):
        local, energy = self.base(h, z, goal, root, draft)
        x, y = calibration_features(local, energy, draft, root, self.base.codes)
        return x @ self.local + self.bias, y @ self.energy


def verify_checkpoint(saved, model, backbone_digest):
    if saved.get("schema") != SCHEMA:
        raise ValueError("incompatible staged sequence checkpoint")
    if saved.get("tactical_codes_sha256") != _codes_sha256(model):
        raise ValueError("staged checkpoint vocabulary differs")
    if backbone_digest is not None and saved.get("backbone_sha256") != backbone_digest:
        raise ValueError("staged checkpoint encodes a different backbone")


def load_staged(path, device="cpu", backbone_digest=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cls = {"masked": MaskedSequence, "sequence_scorer": SequenceScorer}.get(saved.get("kind"))
    if cls is None:
        raise ValueError("incompatible staged sequence checkpoint")
    model = cls(saved.get("action_representation", "id"))
    verify_checkpoint(saved, model, backbone_digest)
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


@torch.inference_mode()
def decode_staged(model, h, z, goal, root, *, passes=0, scorer=None, unguided=False):
    inputs = h, z, goal, root
    all_masked = torch.full((len(root), FOLLOWUPS), MASK, dtype=torch.long, device=root.device)
    draft = canonical(model(*inputs, all_masked).argmax(-1)).masked_fill(root[:, :1] == 10, INACTIVE)
    for _ in range(passes):
        suspicious = duplicate(draft, root, model.codes) if scorer is None else scorer(*inputs, draft)[0] > 0
        suspicious &= draft < END
        logits = model(*inputs, draft.masked_fill(suspicious, MASK))
        ranked = logits[..., :END].topk(3, dim=-1).indices
        candidates = [torch.where(suspicious, ranked[..., i], draft) for i in range(3)]
        if unguided or scorer is None:
            draft = candidates[0]
        else:
            _, energy = scorer(*inputs, draft)
            for candidate in candidates:
                _, revised = scorer(*inputs, candidate)
                better = revised < energy
                draft = torch.where(better[:, None], candidate, draft)
                energy = torch.where(better, revised, energy)
    energy = None if scorer is None else scorer(*inputs, draft)[1]
    return draft.clamp_max(STOP), energy
