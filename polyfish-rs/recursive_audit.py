"""Paired map bootstrap and a fixed-cohort audit using all ten intermediate states."""

import argparse
import json

import numpy as np
import torch

from recursive_eval import DEPTHS, initial, next_step
from recursive_fit import unroll
from recursive_model import OUT, Dataset, System, load

ARMS = ["baseline", "latent", "combined", "latent2", "combined2"]


def ci(delta, seeds):
    unique, index = np.unique(seeds, return_inverse=True)
    total = np.bincount(index, weights=delta)
    counts = np.bincount(index)
    draws = np.random.default_rng(8827).integers(len(unique), size=(5000, len(unique)))
    boot = total[draws].sum(1) / counts[draws].sum(1)
    return [float(delta.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]


def matched(out):
    intervals = {}
    paths = None
    for d in DEPTHS:
        files = {k: dict(np.load(out / f"{k}_{d}.npz")) for k in ARMS + ["reset"]}
        baseline = files["baseline"]
        for data in files.values():
            for field in ("path", "length", "seed"):
                np.testing.assert_array_equal(baseline[field], data[field])
        if d == 1:
            for field in baseline:
                np.testing.assert_allclose(baseline[field], files["reset"][field], atol=1e-5)
        ids = baseline["length"] >= 10
        if paths is None:
            paths = baseline["path"][ids]
        np.testing.assert_array_equal(paths, baseline["path"][ids])
        for a, b in [
            ("combined", "latent"),
            ("combined2", "latent2"),
            ("combined2", "combined"),
            ("combined2", "latent"),
            ("combined2", "baseline"),
            ("reset", "baseline"),
        ]:
            delta = files[a]["unit"].astype(float) - files[b]["unit"]
            intervals[f"{d}_{a}_minus_{b}"] = ci(delta[ids], baseline["seed"][ids])
    (out / "intervals.json").write_text(json.dumps(intervals, indent=2))


def portable_cohort(out, replay):
    dest = out / "fixed_inputs.npz"
    if replay:
        with np.load(dest, allow_pickle=False) as packed:
            meta, obs, eco = packed["metadata"], packed["observations"], packed["economy"]
            moves, legal = packed["moves"], json.loads(packed["legal"].item())
        return [
            (
                *key,
                list(zip(boards, balances, [np.zeros(121, bool)] * 11)),
                list(map(tuple, commands)),
                [list(map(tuple, l)) for l in choices],
            )
            for key, boards, balances, commands, choices in zip(
                meta.tolist(), obs, eco, moves.tolist(), legal, strict=True
            )
        ]
    subset = [p for p in load("test", out) if len(p[5]) >= 10]
    np.savez_compressed(
        dest,
        metadata=np.array([p[:4] for p in subset]),
        observations=np.array([[row[0] for row in p[4][:11]] for p in subset]),
        economy=np.array([[row[1] for row in p[4][:11]] for p in subset]),
        moves=np.array([p[5][:10] for p in subset]),
        legal=json.dumps([p[6][:11] for p in subset]),
    )
    return subset


@torch.no_grad()
def audit(out, replay=False):
    system = System("cpu").fitted()
    subset = portable_cohort(out, replay)
    data = Dataset(system, subset)
    ids = data.start_indices
    result = {}
    for arm in ARMS:
        system.fitted(arm)
        state = initial(data, ids)
        actions = torch.stack([data.by_frame[ids + t] for t in range(10)])
        hs, zs = unroll(system, state[0], state[1], actions)
        clean = torch.ones(len(ids), dtype=torch.bool)
        history = []
        for t, action in enumerate(actions, 1):
            state = next_step(system, state, action)
            torch.testing.assert_close(state[0], hs[t])
            torch.testing.assert_close(state[1], zs[t])
            got = state[2]
            truth = data.obs.at(ids + t)
            visible = truth.flags[:, 3] > 0.5
            mismatch = (
                (got.categories[2] != truth.categories[2]) | (got.categories[3] != truth.categories[3])
            ) & visible
            correct = ~mismatch.flatten(1).any(1)
            clean &= correct
            if t in DEPTHS:
                stored = np.load(out / f"{arm}_{t}.npz")
                mask = stored["length"] >= 10
                order = np.argsort(stored["path"][mask])
                np.testing.assert_array_equal(correct.numpy(), stored["unit"][mask][order])
            history.append(
                {
                    "depth": t,
                    "n": len(ids),
                    "endpoint": int(correct.sum()),
                    "prefix": int(clean.sum()),
                    "wrong_tiles_mean": float(mismatch.sum() / len(ids)),
                }
            )
        result[arm] = history
    (out / "prefix.json").write_text(json.dumps(result, indent=2))
    print(out.name, len(ids), [(arm, [i["prefix"] for i in v]) for arm, v in result.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--portable", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for folder in (OUT, OUT / "confirmation"):
        matched(folder)
        audit(folder, args.portable)
