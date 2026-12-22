"""Fine-tune the native autoregressive proposal head on the parallel generator's batches."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_latent_proposals import (
    END_TURN, PROPOSAL_SCHEMA, LatentProposalHead, label_mask, save_proposal_checkpoint,
)
from world_pilot_sequence_model import END, FOLLOWUPS, PAD, canonicalize


class ARControl(nn.Module):
    """Teacher-forced control. Native inference still ranks the shortlist with the frozen actor."""

    kind = "ar_control"

    def __init__(self, backbone, proposal_path, backbone_digest=None):
        super().__init__()
        saved = torch.load(proposal_path, map_location="cpu", weights_only=True)
        if saved["schema"] != PROPOSAL_SCHEMA or (saved["latent"], saved["hidden"]) != (256, 48):
            raise ValueError("incompatible native proposal checkpoint")
        self.backbone_digest = saved["backbone_sha256"]
        if backbone_digest is not None and backbone_digest != self.backbone_digest:
            raise ValueError("proposal was trained against a different frozen backbone")
        self.proposal = LatentProposalHead(saved["latent"], saved["hidden"])
        self.proposal.load_state_dict(saved["state"])
        # Keep only the bound transition function so train(), parameters() and state_dict()
        # never traverse the caller-owned frozen encoder, actor, or predictors.
        self._fast_state = backbone.fast_state

    @torch.no_grad()
    def _trajectory(self, h, z, root, targets):
        # PAD maps to a no-op here only. It is never trained as an EndTurn demonstration.
        prior = self.proposal.codes[targets[:, :-1].clamp_max(END)]
        moves = torch.cat((root[:, None], prior), dim=1)
        spatial, strategic = [], []
        for move in moves.unbind(1):
            advanced_h, advanced_z = self._fast_state(h, z, move)
            active = move[:, 0] != END_TURN
            h = torch.where(active[:, None, None, None], advanced_h, h)
            z = torch.where(active[:, None], advanced_z, z)
            spatial.append(h)
            strategic.append(z)
        return torch.stack(spatial, dim=1).flatten(0, 1), torch.stack(strategic, dim=1).flatten(0, 1)

    def forward(self, h, z, goal, root, targets, legal):
        """Return joint logits and the balanced availability loss. Mask PAD in the policy loss."""
        targets = canonicalize(targets, root)
        spatial, strategic = self._trajectory(h, z, root, targets)
        goals = goal[:, None].expand(-1, FOLLOWUPS, -1).flatten(0, 1)
        availability, preference = self.proposal(spatial, strategic, goals)
        # Both the sequence sentinel and PAD fall outside the native tactical table.
        exact = label_mask(legal.flatten(0, 1).long().clamp_max(PAD), PAD)
        positives = (F.softplus(-availability) * exact).sum(1) / exact.sum(1).clamp_min(1)
        negatives = F.softplus(availability).masked_fill(exact, 0).topk(64, dim=1).values.mean(1)
        active = targets.flatten() != PAD
        loss = ((positives + negatives) * active).sum() / active.sum().clamp_min(1)
        joint = F.pad(availability + preference, (0, 1), value=-1e4)
        return joint.unflatten(0, (len(root), FOLLOWUPS)), loss

    def save(self, output, backbone_digest):
        """Export the original proposal format so the native autoregressive graph is unchanged."""
        if backbone_digest != self.backbone_digest:
            raise ValueError("cannot export against a different frozen backbone")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        save_proposal_checkpoint(self.proposal, output, backbone_digest)
