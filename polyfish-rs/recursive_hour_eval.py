"""Evaluate live rollouts against the same replay prefixes and complete eligible turns."""

import argparse
import gzip
import json
from collections import defaultdict

import numpy as np
import torch

from recursive_audit import ci
from recursive_data import load
from recursive_eval import initial, score
from recursive_feedback import advance_all, construct
from recursive_hour import advance, system
from recursive_hour_data import RUN
from recursive_legal import Legality, questions
from recursive_local import view
from recursive_model import Dataset, restore
from world_pilot_common import parse_json
from world_pilot_fast_experiment import decoded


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
    keys = ("unit", "clean", "layout", "clean_layout", "stars", "income", "tech", "city",
            "units_wrong", "raw_unit", "raw_layout", "raw_clean", "raw_tech", "stars_exact",
            "income_exact", "joint", "raw_hp_total", "raw_stars")
    out = {k: avg[k] for k in keys}
    out.update(n=len(rows["seed"]), maps=len(np.unique(rows["seed"])), unit_count=int(rows["unit"].sum()),
               clean_count=int(rows["clean"].sum()), layout_count=int(rows["layout"].sum()),
               hp_mae=avg["hp_total"]/max(avg["hp_n"],1e-10),
               raw_hp_mae=avg["raw_hp_total"]/max(avg["hp_n"],1e-10),
               spatial_rmse=avg["h_mse"]**.5, global_rmse=avg["z_mse"]**.5,
               legal_f1=2*avg["tp"]/max(2*avg["tp"] + avg["fp"] + avg["fn"],1e-10))
    if baseline:
        np.testing.assert_array_equal(rows["id"], baseline["id"])
        np.testing.assert_array_equal(rows["seed"], baseline["seed"])
        for k in ("unit", "clean", "layout", "raw_unit", "raw_layout", "joint"):
            lift = rows[k].astype(float) - baseline[k]
            out[f"{k}_lift_ci"] = ci(lift, rows["seed"])
    out["unit_ci"] = ci(rows["unit"].astype(float), rows["seed"])
    return out


@torch.no_grad()
def evaluate(s, probe, data, full, baseline):
    parts = defaultdict(lambda: defaultdict(list))
    lengths = np.array([len(p[5]) for p in data.paths])
    groups = defaultdict(list)
    for i, size in enumerate(lengths):
        groups[size if full[i] else min(10, size)].append(i)
    for maxlen, all_ids in sorted(groups.items()):
        for start in range(0, len(all_ids), 192):
            ids = np.asarray(all_ids[start:start+192])
            roots = data.start_indices[ids]
            paths = [data.paths[i] for i in ids]
            seeds = np.asarray([p[0] for p in paths])
            state = initial(data, roots)
            h, z, root = state[:3]
            amounts = (root.economy, root.tech)
            memory = view([data.frames[i] for i in roots])
            clean = torch.ones(len(roots), dtype=torch.bool)
            all_layout, raw_clean = clean.clone(), clean.clone()
            for t in range(1, maxlen+1):
                code = data.by_frame[roots+t-1]
                if baseline:
                    state = advance(s, state, code)
                    h, z, got = state[:3]
                    raw = decoded(s.model, s.read, h, z, s.stars)
                else:
                    h, z, memory, amounts, raw, got = advance_all(s, h, z, code, memory, root, amounts)
                target = roots + t
                truth = data.obs.at(target)
                query = questions(paths, range(len(paths)), "cpu", t)
                fields = score(probe, query, h, z, data.h[target], data.z[target], got, truth, root)
                ref = score(probe, query, h, z, data.h[target], data.z[target], raw, truth, root)
                clean &= fields["unit"]
                raw_clean &= ref["unit"]
                all_layout &= fields["layout"]
                fields["income_exact"] = fields["income"] < .5
                fields["stars_exact"] = fields["stars"] < .5
                fields["joint"] = fields["tech"] & fields["layout"] & fields["stars_exact"] & fields["income_exact"]
                fields.update(clean=clean.clone(), raw_unit=ref["unit"], raw_layout=ref["layout"],
                              raw_hp_total=ref["hp_total"], raw_stars=ref["stars"], raw_tech=ref["tech"],
                              clean_layout=all_layout.clone(), raw_clean=raw_clean.clone())
                slices = {}
                if t in (1, 3, 5, 10):
                    slices[f"depth{t}"] = lengths[ids] >= max(t,5)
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
    return {key: {k: np.concatenate(v) for k,v in values.items()} for key, values in parts.items()}


def run(folder, arms, split, whole, tag):
    torch.set_num_threads(4)
    output = RUN / tag
    output.mkdir(exist_ok=True)
    probe = Legality().eval()
    restore([probe], "legality")
    paths, full, total = selection(folder, split, whole)
    data = Dataset(system(), paths)
    report = {"eligible_turns": int(full.sum()), "nonempty_turns": total}
    baseline = None
    for name in ["combined2", *arms]:
        s = system() if name == "combined2" else construct("cpu", name, "battle1")
        tables = evaluate(s, probe, data, full, name == "combined2")
        report[name] = {}
        for label, rows in tables.items():
            summary = summarize(rows, baseline.get(label) if baseline else None)
            report[name][label] = summary
            np.savez_compressed(output / f"{name}_{label}.npz", **rows)
            if label in ("depth5", "depth10", "turn", "long_turn"):
                print(name, label, {k:round(summary[k],5) for k in (
                    "n", "unit", "clean", "layout", "hp_mae", "stars", "legal_f1", "spatial_rmse", "raw_unit"
                )}, flush=True)
        if baseline is None:
            baseline = tables
        (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--skip-turns", action="store_true")
    args = parser.parse_args()
    run(RUN / ("final" if args.final else "validation"), args.arms, "test" if args.final else "validation",
        not args.skip_turns, args.tag)
