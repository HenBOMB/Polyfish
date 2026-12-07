"""Sliced characteristic-function regularization for the slow strategic encoder."""

import torch
from torch.nn import functional as F


class SlowObjective:
    def __init__(self, joint_target, weight, seed, slices=256):
        self.joint_target = joint_target
        self.weight = weight
        self.slices = slices
        self.generator = torch.Generator().manual_seed(seed)

    def penalty(self, root, successor):
        # Use the same random projections for both views, with separate empirical CFs.
        vectors = torch.randn(root.shape[-1], self.slices, generator=self.generator)
        directions = F.normalize(vectors, dim=0).to(root.device)
        frequencies = torch.linspace(0, 3, 17, device=root.device)
        gaussian = torch.exp(-frequencies.square() / 2)
        projected = (torch.stack((root, successor)).float() @ directions)[..., None] * frequencies
        cosine = projected.cos().mean(dim=1)
        sine = projected.sin().mean(dim=1)
        error = ((cosine - gaussian).square() + sine.square()) * gaussian
        # Divide the Epps–Pulley statistic by view batch size so weight is per sample.
        return self.weight * 2 * torch.trapezoid(error, frequencies, dim=-1).mean()
