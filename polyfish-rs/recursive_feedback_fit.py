"""Resume the selected simulator with a learned correction from its recurrent memory."""

import argparse
import gc
from collections import Counter

import numpy as np
import torch

from recursive_data import load
from recursive_feedback import advance_all, checkpoint, construct, heads, sample, training_data, unroll
from recursive_fit import objective
from recursive_hour import WEIGHT, apply, heldout, measure, paths_for, success, weights
from recursive_hour_cycles import best, rows
from recursive_hour_data import RUN
from recursive_local import view
from world_pilot_fast_experiment import ACTIONS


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
            code = panel.by_frame[roots+t]
            h, z, memory, amounts, got, local = advance_all(s, h, z, code, memory, start, amounts)
            truth = panel.obs.at(roots+t+1)
            exact, layout, occupied = success(got, truth)
            if depth == 5:
                failures.update(ACTIONS[k] for k in code[clean & ~exact, 0].tolist())
                if not t:
                    result["d1"] = float(exact.float().mean())
            clean &= exact
        result.update({
            f"n{depth}": len(roots), f"d{depth}": float(exact.float().mean()),
            f"clean{depth}": float(clean.float().mean()), f"layout{depth}": float(layout.float().mean()),
            f"local{depth}": float(success(local, truth)[0].float().mean()),
            f"tech{depth}": float((got.tech.bool() == truth.tech.bool()).all(1).float().mean()),
            f"balance{depth}": float((local.economy[:, 0] - truth.economy[:, 0]).abs().mean() * 30),
            f"hp{depth}": float((got.hp - truth.hp).abs()[occupied].mean()),
            f"stars{depth}": float((got.economy[:, 0] - truth.economy[:, 0]).abs().mean() * 30),
            f"h{depth}": float((h - panel.h[roots + depth]).square().mean().sqrt()),
            f"z{depth}": float((z - panel.z[roots + depth]).square().mean().sqrt()),
        })
    result["misses"] = dict(failures)
    return result


def total_seconds():
    return sum(rows(f.stem)[-1]["active"] for f in RUN.glob("*.jsonl")
               if f.stat().st_size and not f.stem.startswith("combat"))


def reconstruct(s, data, ids):
    import torch.nn.functional as F
    actual = data.obs.at(ids)
    h, z = data.h[ids], data.z[ids]
    known = actual.flags[:, 3] > .5
    mask = known & (actual.categories[2] != 0)
    error = sum(F.cross_entropy(y, truth, reduction="none")
                for y, truth in zip(s.read(h), actual.categories))
    hp = F.smooth_l1_loss(s.model.board_decoder(h)[:, 26], actual.hp, reduction="none", beta=.04)
    tech = F.binary_cross_entropy_with_logits(s.model.tech_decoder(z), actual.tech)
    return ((error * known).sum() / known.sum().clamp_min(1)
            + (hp * mask).sum() / mask.sum().clamp_min(1) + tech)


def train(name, parent, local, sources, lr, every, checks, seed, batch=48, joint=False,
          board_weight=WEIGHT, depths=(.08,.12,.43,.12,.25), global_update=False, hard_sites=0.,
          tune_heads=False, budget=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    s = construct("mps", parent, local, global_update)
    mirror = construct("cpu", parent, local, global_update)
    layers = [s.feedback] + (s.fast if joint else [])
    if hasattr(s, "finance"):
        layers.append(s.finance)
    if tune_heads:
        layers.extend(heads(s))
    s.enable(layers)
    print("resume", name, parent, sources, flush=True)
    train_sets = [training_data(s, paths_for(k)) for k in sources]
    panel = heldout(mirror)
    validation = training_data(s, load("validation"))
    random = np.random.default_rng(81478)
    val_rows = [(d, sample(validation, d, 48, random)) for d in (1, 3, 5, 5, 8, 10) for _ in range(2)]

    def objective_terms(data, ids, depth):
        l, b = objective(s, data, ids, depth, True, rollout=unroll, hard_sites=hard_sites)
        if tune_heads:
            l = l + .2 * reconstruct(s, data, torch.as_tensor(ids, device=s.dev))
        return l, b

    def loss():
        data = train_sets[rng.integers(len(train_sets))]
        depth = int(rng.choice([1, 3, 5, 8, 10], p=depths))
        ids = sample(data, depth, batch, rng)
        latent, field = objective_terms(data, ids, depth)
        return latent + board_weight * field

    def evaluate():
        apply(mirror, weights(s))
        mirror.feedback.load_state_dict(s.feedback.state_dict())
        if hasattr(s, "finance"):
            mirror.finance.load_state_dict(s.finance.state_dict())
        for dst, src in zip(heads(mirror), heads(s)):
            dst.load_state_dict(src.state_dict())
        val = [torch.stack(objective_terms(validation, ids, d)) for d, ids in val_rows]
        l, b = torch.stack(val).mean(0).tolist()
        return dict(val=l+board_weight*b, latent_with_priority=l, board=b, **behavior(mirror, panel))

    return measure(name, s, layers, loss, evaluate, lr, every, checks, 4,
                   {"resume": parent, "sources": sources, "local": local, "seed": seed,
                    "batch": batch, "joint": joint, "board_weight": board_weight, "depths": depths,
                    "global_update": hasattr(s, "finance"), "hard_sites": hard_sites, "tune_heads": tune_heads},
                   lambda: checkpoint(s), budget=budget)


def series(args):
    torch.set_num_threads(4)
    name = args.parent
    for i in range(args.count):
        if total_seconds() >= args.stop:
            print("Training budget reached", total_seconds(), flush=True)
            break
        j = i + args.start
        sources = [f"train{k}" for k in (args.shard+2*i, args.shard+2*i+1)]
        target = f"{args.prefix}{j}"
        mix = (.05, .1, .30, .15, .40) if args.longer else (.08, .12, .43, .12, .25)
        result = train(target, name, args.local, sources, args.lr * args.decay ** i,
                       args.every, args.checks, args.seed + j, args.batch, args.joint, args.weight,
                       depths=mix, global_update=args.global_update, hard_sites=args.hard_sites, tune_heads=args.tune_heads,
                       budget=args.stop-total_seconds())
        print("active seconds", total_seconds(), "selected", target, best(target), flush=True)
        gc.collect()
        torch.mps.empty_cache()
        if not result:
            print("No gain", target)
            break
        name = target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent")
    p.add_argument("local")
    p.add_argument("--prefix", default="residual")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--lr", type=float, default=.0003)
    p.add_argument("--decay", type=float, default=.85)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--checks", type=int, default=8)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--joint", action="store_true")
    p.add_argument("--global-update", action="store_true")
    p.add_argument("--hard-sites", type=float, default=0.)
    p.add_argument("--tune-heads", action="store_true")
    p.add_argument("--longer", action="store_true")
    p.add_argument("--weight", type=float, default=WEIGHT)
    p.add_argument("--seed", type=int, default=7121)
    p.add_argument("--stop", type=float, default=3600.)
    series(p.parse_args())
