"""Causal action continuations from a frozen root board."""

import torch
from torch.nn import functional as F

from world_pilot_sequence_model import (
    END, END_TURN, FOLLOWUPS, PAD as DATA_PAD, SCHEMA, VOCAB,
    SequenceGenerator, _codes_sha256, load_sequence_checkpoint,
)


STOP = DATA_PAD
PAD = VOCAB


def teacher_tokens(target, root):
    """Make the first boundary STOP and leave later or inactive slots as PAD."""
    boundary = torch.cat((root[:, :1] == END_TURN, target[:, :-1] >= END), dim=1)
    inactive = boundary.cumsum(1, dtype=torch.int32) > 0
    tokens = target.masked_fill(target >= END, STOP)
    return tokens.masked_fill(inactive, PAD)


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
            history = torch.cat((history, token.masked_fill(~active, PAD)[:, None]), dim=1)
            active = active & (token < END)
            scores.append(raw.masked_fill(self.excluded, -1e4))
        return history, torch.stack(scores, dim=1)


def initialize_autoregressive(path, backbone_digest):
    """Copy the parallel generator's matching parameters before causal training."""
    generator = load_sequence_checkpoint(path, backbone_digest=backbone_digest)
    if generator.kind != "generator":
        raise ValueError("the autoregressive initializer must be a sequence generator")
    # Keep the warm-start RNG stream aligned with the parallel generator training.
    with torch.random.fork_rng(devices=[]):
        model = AutoregressiveSequence()
    model.load_state_dict(generator.state_dict())
    return model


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
