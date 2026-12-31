"""Matched fast-model fine tuning. The only observed input is at step zero."""

import json

import numpy as np
import torch

from recursive_model import OUT, Dataset, System, load
from recursive_pretrain import optimize
from world_pilot_fast_experiment import predict, training_loss
from world_pilot_legal_prefix_train import fast_objective


def unroll(s, h, z, moves):
    hs, zs = [h], [z]
    for code in moves:
        h, z = predict(s.model, s.routes, h, z, code)
        hs.append(h)
        zs.append(z)
    return torch.stack(hs), torch.stack(zs)


def objective(s, data, roots, depth, board, rollout=None, hard_sites=0.0):
    dev = data.h.device
    rows = torch.as_tensor(roots, device=dev)
    indices = rows[None] + torch.arange(depth + 1, device=dev)[:, None]
    if rollout is None:
        h, z = unroll(s, data.h[rows], data.z[rows], data.by_frame[indices[:-1]])
    else:
        h, z = rollout(s, data, indices)
    th, tz = data.h[indices], data.z[indices]
    dh = th.diff(dim=0)
    visible = data.obs.flags[:, 3][indices] > 0.5
    eligible = visible[:1] & visible[:-1] & visible[1:]
    changed = dh.abs().amax(2) > 0.04
    error = (h[1:] - th[1:]).abs().mean(2)
    delta = (h.diff(dim=0) - dh).abs().mean(2)

    def average(x, mask):
        return ((x * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)).mean()

    edit, stable = eligible & changed, eligible & ~changed
    terms = torch.stack(
        [
            average(error, edit),
            average(error, stable),
            (z[1:] - tz[1:]).abs().mean(),
            average(delta, edit) + 0.5 * average(delta, stable),
            (z.diff(dim=0) - tz.diff(dim=0)).abs().mean(),
        ]
    )
    latent = fast_objective(terms)
    if not board:
        return latent, None
    ids = indices[:-1].flatten()
    rolled = (h[1:].flatten(0, 1), z[1:].flatten(0, 1))
    panel = data.panel(torch.searchsorted(data.idx, ids))
    field = training_loss(
        s.model,
        s.read,
        s.routes,
        panel,
        panel.owners,
        preserve=4.0,
        known_tiles_only=True,
        structure_preserve=1.0,
        field_preserve=0.2,
        star_weight=0.2,
        star_readout=s.stars,
        rolled=rolled,
    )
    if hard_sites:
        from torch.nn import functional as F
        readouts = s.read(rolled[0])
        known = eligible.flatten(0, 1)
        errors = []
        for i in [2, 3, 1, 4, 5, 0]:
            ce = F.cross_entropy(readouts[i], panel.after.categories[i], reduction="none")
            errors.append(ce * (1.0 if i in (2, 3) else .3))
        per_tile = torch.stack(errors).sum(0) * known
        hard = per_tile.flatten(1).topk(3, dim=1).values.mean()
        latent = latent + hard_sites * hard
    return latent, field


def samples(data, depth, n, rng):
    paths = rng.choice(data.windows[depth], n, replace=n > len(data.windows[depth]))
    offsets = rng.integers(0, [len(data.paths[i][5]) - depth + 1 for i in paths])
    return data.start_indices[paths] + offsets


def fit(s, train, val):
    rng = np.random.default_rng(86401)
    validation = [(d, samples(val, d, 32, rng)) for d in (1, 3, 5, 10) for _ in range(2)]

    @torch.no_grad()
    def metrics():
        return torch.stack([torch.stack(objective(s, val, rows, d, True)) for d, rows in validation]).mean(0)

    l0, b0 = metrics().tolist()
    weight = l0 / b0
    print("loss anchors", l0, b0, weight, flush=True)
    records = {"validation_latent": l0, "validation_board": b0, "board_weight": weight}
    (OUT / "anchors.json").write_text(json.dumps(records))
    batches = [
        (d, samples(train, d, 32, rng))
        for d in rng.choice([1, 3, 5, 8, 10], 600, p=[0.15, 0.2, 0.25, 0.2, 0.2]).tolist()
    ]
    for name in ("latent", "combined"):
        s.fitted()
        s.enable(s.fast)
        use_board = name == "combined"
        iterator = iter(batches)

        def loss(iterator=iterator, use_board=use_board):
            d, rows = next(iterator)
            latent, board = objective(s, train, rows, d, use_board)
            return latent + weight * board if use_board else latent

        def validation_loss(use_board=use_board):
            l, b = metrics().tolist()
            return {
                "score": l + weight * b,
                "val": l + weight * b if use_board else l,
                "latent": l,
                "board": b,
            }

        optimize(name, s.fast, loss, validation_loss, 400, 80, 0.00015, patience=2)
        frozen = System().fitted()
        for mod, ref in zip(s.modules, frozen.modules):
            for (key, t), p in zip(mod.named_parameters(), ref.parameters()):
                if not t.requires_grad and not torch.equal(t, p):
                    raise AssertionError(f"Frozen parameter changed: {key}")


if __name__ == "__main__":
    torch.manual_seed(211)
    system = System().fitted()
    fit(system, *[Dataset(system, load(part)) for part in ("train", "validation")])
