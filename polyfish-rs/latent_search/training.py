"""Fine-tune a released recursive predictor and select updates by held-out rollout quality."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import Dataset, load
from .graph import TECHS
from .observations import ACTIONS, FAST_MODULES, training_loss
from .predictor import CHECKPOINT, Predictor, export
from .transitions import advance_all, encode, view

WEIGHT = 0.11335453660616941


def heads(s):
    return [s.read, s.model.board_decoder, s.model.tech_decoder]


def segments(paths):
    for p in paths:
        for i in range(0, len(p[5]), 10):
            yield (*p[:3], p[3] + i, p[4][i : i + 11], p[5][i : i + 10], p[6][i : i + 11])


@torch.no_grad()
def cache_memory(s, data):
    ids = data.start_indices
    start = [data.frames[i] for i in ids]
    state = torch.cat([view(start[i : i + 256]) for i in range(0, len(start), 256)])
    actions = data.by_frame.cpu()
    cache = torch.empty(len(data.frames), 53, 11, 11)
    cache[ids] = encode(state)
    if hasattr(s, "finance"):
        amounts = (data.obs.economy[ids].cpu(), data.obs.tech[ids].cpu())
        balances = torch.empty(len(data.frames), TECHS + 4)
        balances[ids] = torch.cat(amounts, 1)
    for depth in range(1, 11):
        n = len(data.windows[depth])
        if n == 0:
            break
        positions = ids[:n] + depth
        state = s.local(state[:n], actions[positions - 1])
        cache[positions] = encode(state)
        if hasattr(s, "finance"):
            amounts = s.balances.advance(amounts[0][:n], amounts[1][:n], actions[positions - 1], state)
            balances[positions] = torch.cat(amounts, 1)
    if hasattr(s, "finance"):
        data.balances = balances.to(s.dev)
    return cache.to(s.dev)


def training_data(s, paths):
    data = Dataset(s, sorted(segments(paths), key=lambda p: -len(p[5])))
    data.messages = cache_memory(s, data)
    return data


def sample(data, depth, n, rng):
    ids = rng.integers(len(data.windows[depth]), size=n)
    return data.start_indices[ids]


def unroll(s, data, indices):
    h, z = data.h[indices[0]], data.z[indices[0]]
    hs, zs = [h], [z]
    memory = data.messages[indices].float()
    if hasattr(s, "finance"):
        accounts = data.balances[indices]
    for t, code in enumerate(data.by_frame[indices[:-1]].unbind(0)):
        h, z = s.feedback(s, h, z, code, memory[t], memory[t + 1])
        if hasattr(s, "finance"):
            z = s.finance(zs[-1], z, accounts[t], accounts[t + 1])
        hs.append(h)
        zs.append(z)
    return torch.stack(hs), torch.stack(zs)


def success(got, truth):
    known = truth.flags[:, 3] > 0.5
    fields = [((a == b) | ~known).flatten(1).all(1) for a, b in zip(got.categories, truth.categories)]
    road = (((got.flags[:, 0] > 0.5) == (truth.flags[:, 0] > 0.5)) | ~known).flatten(1).all(1)
    occupied = known & (truth.categories[2] != 0)
    return fields[2] & fields[3], torch.stack(fields).all(0) & road, occupied


def rank(m):
    return (
        0.50 * m["d5"]
        + 0.20 * m["clean5"]
        + 0.10 * m["d10"]
        + 0.10 * m["layout5"]
        + 0.05 * m["layout10"]
        + 0.05 * m["clean10"]
        - 0.1 * m["hp5"]
    )


def fast_objective(terms):
    changed_h, stable_h, z, h_step, z_step = terms.unbind()
    return changed_h + 0.7 * stable_h + z + 0.25 * h_step + 0.25 * z_step


def objective(s, data, roots, depth, hard_sites=0.0):
    dev = data.h.device
    rows = torch.as_tensor(roots, device=dev)
    indices = rows[None] + torch.arange(depth + 1, device=dev)[:, None]
    h, z = unroll(s, data, indices)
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
            errors.append(ce * (1.0 if i in (2, 3) else 0.3))
        per_tile = torch.stack(errors).sum(0) * known
        hard = per_tile.flatten(1).topk(3, dim=1).values.mean()
        latent = latent + hard_sites * hard
    return latent, field


@torch.no_grad()
def behavior(s, panel):
    result, failures = {}, Counter()
    for depth in (5, 10):
        roots = panel.start_indices[panel.windows[depth]]
        h, z = panel.h[roots], panel.z[roots]
        start = panel.obs.at(roots)
        amounts = (start.economy, start.tech)
        memory = view([panel.frames[i] for i in roots])
        clean = torch.ones(len(roots), dtype=torch.bool)
        for t in range(depth):
            code = panel.by_frame[roots + t]
            h, z, memory, amounts, got, local = advance_all(s, h, z, code, memory, start, amounts)
            truth = panel.obs.at(roots + t + 1)
            exact, layout, occupied = success(got, truth)
            if depth == 5:
                failures.update(ACTIONS[k] for k in code[clean & ~exact, 0].tolist())
                if not t:
                    result["d1"] = float(exact.float().mean())
            clean &= exact
        result.update(
            {
                f"n{depth}": len(roots),
                f"d{depth}": float(exact.float().mean()),
                f"clean{depth}": float(clean.float().mean()),
                f"layout{depth}": float(layout.float().mean()),
                f"local{depth}": float(success(local, truth)[0].float().mean()),
                f"tech{depth}": float((got.tech.bool() == truth.tech.bool()).all(1).float().mean()),
                f"balance{depth}": float((local.economy[:, 0] - truth.economy[:, 0]).abs().mean() * 30),
                f"hp{depth}": float((got.hp - truth.hp).abs()[occupied].mean()),
                f"stars{depth}": float((got.economy[:, 0] - truth.economy[:, 0]).abs().mean() * 30),
                f"h{depth}": float((h - panel.h[roots + depth]).square().mean().sqrt()),
                f"z{depth}": float((z - panel.z[roots + depth]).square().mean().sqrt()),
            }
        )
    result["misses"] = dict(failures)
    return result


def reconstruct(s, data, ids):
    actual = data.obs.at(ids)
    h, z = data.h[ids], data.z[ids]
    known = actual.flags[:, 3] > 0.5
    mask = known & (actual.categories[2] != 0)
    error = sum(F.cross_entropy(y, truth, reduction="none") for y, truth in zip(s.read(h), actual.categories))
    hp = F.smooth_l1_loss(s.model.board_decoder(h)[:, 26], actual.hp, reduction="none", beta=0.04)
    tech = F.binary_cross_entropy_with_logits(s.model.tech_decoder(z), actual.tech)
    return (
        (error * known).sum() / known.sum().clamp_min(1) + (hp * mask).sum() / mask.sum().clamp_min(1) + tech
    )


def setup(checkpoint, device):
    s = Predictor(checkpoint).s
    s.dev = device
    # Sparse memory updates run on CPU before the training batch is uploaded.
    for layer in (s.model, s.read, s.routes, s.stars, s.feedback, s.finance):
        layer.to(device)
    return s


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    s = setup(args.checkpoint, args.device)
    mirror = setup(args.checkpoint, "cpu")
    layers = [s.feedback, s.finance]
    if args.joint:
        layers += [getattr(s.model, key) for key in FAST_MODULES] + [s.routes]
    if args.tune_heads:
        layers += heads(s)
    for layer in layers:
        layer.requires_grad_(True)

    train_data = training_data(s, load("train", args.data))
    paths = load("validation", args.data)
    validation = training_data(s, paths)
    if not all(len(d.windows[10]) for d in (train_data, validation)):
        raise ValueError("Both splits need sequences of at least ten visible actions")
    panel = Dataset(mirror, [(*p[:4], p[4][:11], p[5][:10], p[6][:11]) for p in paths if len(p[5]) >= 5])
    random = np.random.default_rng(81478)
    val_rows = [(d, sample(validation, d, 48, random)) for d in (1, 3, 5, 5, 8, 10) for _ in range(2)]

    def terms(data, ids, depth):
        latent, field = objective(s, data, ids, depth, args.hard_sites)
        if args.tune_heads:
            latent = latent + 0.2 * reconstruct(s, data, torch.as_tensor(ids, device=s.dev))
        return torch.stack((latent, field))

    def loss():
        d = int(rng.choice([1, 3, 5, 8, 10], p=[0.05, 0.1, 0.30, 0.15, 0.40]))
        latent, field = terms(train_data, sample(train_data, d, args.batch, rng), d)
        return latent + args.weight * field

    @torch.no_grad()
    def evaluate():
        for key in ("model", "read", "routes", "stars", "feedback", "finance"):
            getattr(mirror, key).load_state_dict(getattr(s, key).state_dict())
        latent, field = torch.stack([terms(validation, ids, d) for d, ids in val_rows]).mean(0).tolist()
        return dict(val=latent + args.weight * field, latent=latent, board=field, **behavior(mirror, panel))

    args.output.mkdir(parents=True)
    (args.output / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    opt = torch.optim.AdamW([p for layer in layers for p in layer.parameters()], lr=args.lr)
    best_score = -math.inf
    best_step = 0
    start = time.monotonic()
    for check in range(args.checks + 1):
        losses = []
        for _ in range(args.every if check else 0):
            opt.zero_grad(set_to_none=True)
            value = loss()
            value.backward()
            torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 5.0, error_if_nonfinite=True)
            opt.step()
            losses.append(value.detach())
        metrics = evaluate()
        if not check:
            base = metrics
        score = rank(metrics)
        guard = (
            metrics["d5"] >= base["d5"] - 0.005
            and metrics["d1"] >= base["d1"] - 0.01
            and metrics["clean5"] >= base["clean5"] - 0.01
            and metrics["hp5"] <= base["hp5"] + 0.004
        )
        if score > best_score and guard:
            best_score, best_step = score, check
            tmp = args.output / "predictor.writing"
            export(mirror, args.output.name, tmp)
            tmp.replace(args.output / "predictor.pt")
        row = dict(
            step=check * args.every,
            best=best_step * args.every,
            rank=score,
            train=float(torch.stack(losses).mean()) if losses else None,
            seconds=time.monotonic() - start,
            **metrics,
        )
        line = json.dumps(row, allow_nan=False)
        with (args.output / "progress.jsonl").open("a") as out:
            print(line, file=out)
        print(line, flush=True)
        if check - best_step >= 4 or (check > 1 and metrics["val"] > base["val"] * 1.08):
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--checks", type=int, default=8)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--joint", action="store_true")
    p.add_argument("--tune-heads", action="store_true")
    p.add_argument("--weight", type=float, default=WEIGHT)
    p.add_argument("--hard-sites", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=7121)
    args = p.parse_args()
    if args.checks < 0 or min(args.every, args.batch, args.lr) <= 0:
        p.error("Invalid training budget")
    train(args)


if __name__ == "__main__":
    main()
