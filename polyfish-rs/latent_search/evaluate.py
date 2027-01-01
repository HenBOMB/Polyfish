"""Score recursive forecasts on visible prefixes and whole uninterrupted turns."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import OUT, Dataset, load
from .graph import parse_json
from .predictor import CHECKPOINT, Predictor
from .transitions import advance_all, view


class Legality(nn.Module):
    def __init__(self):
        super().__init__()
        self.option = nn.Embedding(193, 16)
        self.score = nn.Sequential(
            nn.Linear(32 * 2 + 256 + 12 + 16, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(self, h, z, queries):
        i, k, a, b, c = queries.unbind(1)
        spatial = h.flatten(2).transpose(1, 2)

        def local(tile):
            return spatial[i, tile.clamp_max(120)] * (tile != 121)[:, None]

        return self.score(
            torch.cat((local(a), local(b), z[i], F.one_hot(k, 12), self.option(c)), 1)
        ).flatten()


def questions(paths, offsets, device, depth=None):
    rows = []
    for p, start in zip(paths, offsets):
        root = set(p[6][0])
        for t in range(1, len(p[6])) if depth is None else [depth]:
            current = set(p[6][t])
            for code in sorted(current | root):
                if code[0] in range(1, 10):
                    rows.append((start + t if depth is None else start, *code, code in current))
    return torch.as_tensor(rows, device=device, dtype=torch.long).reshape(-1, 6)


def score(probe, query, h, z, actual_h, actual_z, got, want, root):
    known = want.flags[:, 3] > 0.5

    def equal(x, y):
        return ((x == y) | ~known).flatten(1).all(1)

    def count(x):
        return (x & known).flatten(1).sum(1)

    def changed(x, y):
        return (x.categories[2] != y.categories[2]) | (x.categories[3] != y.categories[3])

    fields = [equal(a, b) for a, b in zip(got.categories, want.categories)]
    false = changed(got, want)
    edit = changed(want, root)
    hp_mask = known & (want.categories[2] != 0)
    road = equal(got.flags[:, 0] > 0.5, want.flags[:, 0] > 0.5)
    legal = probe(h, z, query[:, :5]) > 0
    true = query[:, 5] > 0

    def legal_counts(mask):
        return torch.bincount(query[mask, 0], minlength=len(h))

    return {
        "unit": fields[2] & fields[3],
        "ownership": fields[3],
        "terrain": fields[0],
        "structure": fields[1],
        "city": fields[4],
        "resources": fields[5],
        "road": road,
        "layout": torch.stack(fields + [road]).all(0),
        "units_wrong": count(false),
        "changed_units": count(edit),
        "recovered": count(edit & ~false),
        "false_edits": count(~edit & false),
        "city_edits": count(root.categories[4] != want.categories[4]),
        "city_correct": count(
            (root.categories[4] != want.categories[4]) & (got.categories[4] == want.categories[4])
        ),
        "hp_total": ((got.hp - want.hp).abs() * hp_mask).flatten(1).sum(1),
        "hp_n": count(hp_mask),
        "stars": (got.economy[:, 0] - want.economy[:, 0]).abs() * 30,
        "income": (got.economy[:, 1] - want.economy[:, 1]).abs() * 20,
        "tech": (got.tech.bool() == want.tech.bool()).all(1),
        "h_mse": (h - actual_h).square().flatten(1).mean(1),
        "z_mse": (z - actual_z).square().mean(1),
        "tp": legal_counts(legal & true),
        "fp": legal_counts(legal & ~true),
        "fn": legal_counts(~legal & true),
    }


def ci(delta, seeds):
    unique, index = np.unique(seeds, return_inverse=True)
    total = np.bincount(index, weights=delta)
    counts = np.bincount(index)
    draws = np.random.default_rng(8827).integers(len(unique), size=(5000, len(unique)))
    boot = total[draws].sum(1) / counts[draws].sum(1)
    return [float(delta.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]


def full_turns(folder, split):
    sizes = {}
    seeds = json.loads((folder / "split.json").read_text())[split]
    for seed in seeds:
        with gzip.open(folder / "frames" / f"{seed}.jsonl.gz", "rb") as f:
            for line in f:
                rec = parse_json(line)
                if rec["type"] == "result":
                    continue
                turn = rec["turn"]
                n, plies = turn["pre_end"], turn["plies"]
                if 0 < n < len(plies) and plies[n]["legal"][plies[n]["chosen"]][0] == 10:
                    key = (seed, rec["root"], rec["seat"])
                    assert key not in sizes
                    sizes[key] = n
    return sizes


def selection(folder, split, whole=True):
    sizes = full_turns(folder, split) if whole else {}
    paths, full = [], []
    for p in load(split, folder):
        complete = p[3] == 0 and len(p[5]) == sizes.get(p[:3])
        if complete or len(p[5]) >= 5:
            paths.append(p)
            full.append(complete)
    print("full nonempty turns", int(sum(full)), len(sizes), "eligible paths", len(paths), flush=True)
    return paths, np.array(full), len(sizes)


def summarize(rows, baseline=None):
    avg = {k: float(v.mean()) for k, v in rows.items()}
    keys = (
        "unit",
        "clean",
        "layout",
        "clean_layout",
        "stars",
        "income",
        "tech",
        "city",
        "units_wrong",
        "raw_unit",
        "raw_layout",
        "raw_clean",
        "raw_tech",
        "stars_exact",
        "income_exact",
        "joint",
        "raw_hp_total",
        "raw_stars",
    )
    out = {k: avg[k] for k in keys}
    out.update(
        n=len(rows["seed"]),
        maps=len(np.unique(rows["seed"])),
        unit_count=int(rows["unit"].sum()),
        clean_count=int(rows["clean"].sum()),
        layout_count=int(rows["layout"].sum()),
        hp_mae=avg["hp_total"] / max(avg["hp_n"], 1e-10),
        raw_hp_mae=avg["raw_hp_total"] / max(avg["hp_n"], 1e-10),
        spatial_rmse=avg["h_mse"] ** 0.5,
        global_rmse=avg["z_mse"] ** 0.5,
        legal_f1=2 * avg["tp"] / max(2 * avg["tp"] + avg["fp"] + avg["fn"], 1e-10),
    )
    if baseline:
        np.testing.assert_array_equal(rows["id"], baseline["id"])
        np.testing.assert_array_equal(rows["seed"], baseline["seed"])
        for k in ("unit", "clean", "layout", "raw_unit", "raw_layout", "joint"):
            lift = rows[k].astype(float) - baseline[k]
            out[f"{k}_lift_ci"] = ci(lift, rows["seed"])
    out["unit_ci"] = ci(rows["unit"].astype(float), rows["seed"])
    return out


@torch.no_grad()
def evaluate(s, probe, data, full):
    parts = defaultdict(lambda: defaultdict(list))
    lengths = np.array([len(p[5]) for p in data.paths])
    groups = defaultdict(list)
    for i, size in enumerate(lengths):
        groups[size if full[i] else min(10, size)].append(i)
    for maxlen, all_ids in sorted(groups.items()):
        for start in range(0, len(all_ids), 192):
            ids = np.asarray(all_ids[start : start + 192])
            roots = data.start_indices[ids]
            paths = [data.paths[i] for i in ids]
            seeds = np.asarray([p[0] for p in paths])
            h, z, root = data.h[roots], data.z[roots], data.obs.at(roots)
            amounts = (root.economy, root.tech)
            memory = view([data.frames[i] for i in roots])
            clean = torch.ones(len(roots), dtype=torch.bool)
            all_layout, raw_clean = clean.clone(), clean.clone()
            for t in range(1, maxlen + 1):
                code = data.by_frame[roots + t - 1]
                h, z, memory, amounts, raw, got = advance_all(s, h, z, code, memory, root, amounts)
                target = roots + t
                truth = data.obs.at(target)
                query = questions(paths, range(len(paths)), "cpu", t)
                fields = score(probe, query, h, z, data.h[target], data.z[target], got, truth, root)
                ref = score(probe, query, h, z, data.h[target], data.z[target], raw, truth, root)
                clean &= fields["unit"]
                raw_clean &= ref["unit"]
                all_layout &= fields["layout"]
                fields["income_exact"] = fields["income"] < 0.5
                fields["stars_exact"] = fields["stars"] < 0.5
                fields["joint"] = (
                    fields["tech"] & fields["layout"] & fields["stars_exact"] & fields["income_exact"]
                )
                fields.update(
                    clean=clean.clone(),
                    raw_unit=ref["unit"],
                    raw_layout=ref["layout"],
                    raw_hp_total=ref["hp_total"],
                    raw_stars=ref["stars"],
                    raw_tech=ref["tech"],
                    clean_layout=all_layout.clone(),
                    raw_clean=raw_clean.clone(),
                )
                slices = {}
                if t in (1, 3, 5, 10):
                    slices[f"depth{t}"] = lengths[ids] >= max(t, 5)
                if t <= 10:
                    slices[f"fixed{t}"] = lengths[ids] >= 10
                if t == maxlen:
                    slices["turn"] = full[ids]
                    if t >= 5:
                        slices["long_turn"] = full[ids]
                for label, mask in slices.items():
                    if not mask.any():
                        continue
                    dest = parts[label]
                    for k, v in fields.items():
                        dest[k].append(v.numpy()[mask])
                    dest["seed"].append(seeds[mask])
                    dest["id"].append(ids[mask])
    return {key: {k: np.concatenate(v) for k, v in values.items()} for key, values in parts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--checkpoint", type=Path, nargs="+", default=[CHECKPOINT])
    parser.add_argument("--probe", type=Path, default=OUT / "legality.pt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    probe = Legality().eval()
    (state,) = torch.load(args.probe, map_location="cpu", weights_only=True)
    probe.load_state_dict(state)
    paths, full, total = selection(args.data, args.split)
    if not paths:
        raise ValueError("No complete turn or five-step sequence in this split")
    report = {"eligible_turns": int(full.sum()), "nonempty_turns": total, "checkpoints": {}}
    baseline = None
    for checkpoint in args.checkpoint:
        s = Predictor(checkpoint).s
        s.dev = "cpu"
        tables = evaluate(s, probe, Dataset(s, paths), full)
        results = report["checkpoints"][str(checkpoint)] = {}
        for label, rows in tables.items():
            results[label] = summary = summarize(rows, baseline[label] if baseline else None)
            if label in ("depth5", "depth10", "turn", "long_turn"):
                print(
                    checkpoint,
                    label,
                    {
                        k: round(summary[k], 5)
                        for k in ("n", "unit", "layout", "raw_layout", "joint", "legal_f1")
                    },
                    flush=True,
                )
        if baseline is None:
            baseline = tables
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
