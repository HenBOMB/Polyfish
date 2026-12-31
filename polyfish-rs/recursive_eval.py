"""Evaluate the same fixed prefixes with no observations injected between actions."""

import argparse
import json
from collections import defaultdict

import numpy as np
import torch

from recursive_legal import Legality, questions
from recursive_model import OUT, Dataset, System, load, restore
from world_pilot_fast_experiment import decoded, predict
from world_pilot_graph_train import BINARY_FIELDS
from world_pilot_settlements import encode_settlements
from world_pilot_units import CONTEXT_PLANES, forecast_attack_units, unit_context

DEPTHS = (1, 2, 3, 5, 8, 10)


def next_step(s, current, action):
    h, z, observed, context, cities = current
    future, summary = predict(s.model, s.routes, h, z, action)
    cities = s.city(cities, h, future, action)
    units = forecast_attack_units(s.units, observed, context, h, future, action)
    new = decoded(s.model, s.read, future, summary, s.stars, settlements=cities, units=units)
    new.flags[:, 3] = observed.flags[:, 3]
    raw = s.model.board_decoder(future)
    extras = [((raw[:, i] > 0).float() if i in BINARY_FIELDS else raw[:, i]) for i in CONTEXT_PLANES]
    extras[CONTEXT_PLANES.index(31)] = torch.where(new.categories[4] == 2, -1.0, new.categories[4].float())
    return future, summary, new, torch.stack(extras, 3).reshape(len(action), 121, -1), cities


def initial(data, roots):
    known = data.obs.at(roots)
    context = unit_context([data.frames[i] for i in roots], data.h.device)
    return data.h[roots], data.z[roots], known, context, encode_settlements(known)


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


def summarize(rows, mask):
    avg = {k: float(v[mask].mean()) for k, v in rows.items()}
    avg.update(
        n=int(mask.sum()),
        maps=len(np.unique(rows["seed"][mask])),
        spatial_rmse=avg["h_mse"] ** 0.5,
        global_rmse=avg["z_mse"] ** 0.5,
        legal_f1=2 * avg["tp"] / max(1e-10, 2 * avg["tp"] + avg["fp"] + avg["fn"]),
        hp_mae=avg["hp_total"] / max(1e-10, avg["hp_n"]),
        recovery=avg["recovered"] / max(1e-10, avg["changed_units"]),
    )
    return avg


@torch.no_grad()
def evaluate(s, probe, data, name, controls=False, out=OUT):
    collected = defaultdict(lambda: defaultdict(list))
    order = np.argsort([-len(p[5]) for p in data.paths])
    for start in range(0, len(order), 128):
        indices = order[start : start + 128]
        roots = data.start_indices[indices]
        paths = [data.paths[i] for i in indices]
        lengths = np.array([len(p[5]) for p in paths])
        init = state = initial(data, roots)
        for t in range(1, min(10, max(lengths)) + 1):
            # Inactive rows are carried as padding. They never enter a metric.
            n = int((lengths >= t).sum())
            prev = roots + np.minimum(t - 1, lengths - 1)
            code = data.by_frame[prev]
            state = next_step(s, state, code)
            if t not in DEPTHS:
                continue
            ids = roots[:n] + t
            h, z = data.h[ids], data.z[ids]
            root, want = data.obs.at(roots[:n]), data.obs.at(ids)
            q = questions(paths[:n], range(n), s.dev, t)
            predictions = {name: state}
            if controls:
                predictions["unchanged"] = init
                predictions["exact"] = (
                    h,
                    z,
                    decoded(s.model, s.read, h, z, s.stars, settlements=encode_settlements(want)),
                )
                predictions["reset"] = next_step(s, initial(data, ids - 1), code[:n])
            for arm, values in predictions.items():
                scores = score(
                    probe, q, values[0][:n], values[1][:n], h, z, values[2].at(slice(n)), want, root
                )
                slots = collected[arm, t]
                for field, v in scores.items():
                    slots[field].append(v.cpu().numpy())
                slots["seed"].append(np.array([p[0] for p in paths[:n]]))
                slots["path"].append(indices[:n])
                slots["length"].append(lengths[:n])
    summary = defaultdict(dict)
    for (arm, t), slot in collected.items():
        rows = {k: np.concatenate(v) for k, v in slot.items()}
        assert len(rows["path"]) == len(data.windows[t])
        if not all(np.isfinite(v).all() for v in rows.values()):
            raise ValueError(f"{arm} at {t} nonfinite")
        np.savez(out / f"{arm}_{t}.npz", **rows)
        summary[arm][t] = {
            "all": summarize(rows, rows["length"] >= t),
            "fixed": summarize(rows, rows["length"] >= 10),
        }
    for arm, table in summary.items():
        (out / f"{arm}_metrics.json").write_text(json.dumps(table, indent=2))
        for t, metrics in table.items():
            print(
                arm,
                t,
                {
                    k: round(metrics["fixed"][k], 4)
                    for k in ("spatial_rmse", "global_rmse", "unit", "city", "stars", "hp_mae", "legal_f1")
                },
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "arms",
        nargs="+",
        choices=["baseline", "latent", "combined", "latent2", "combined2", "combined3", "combined4"],
    )
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    s = System("cpu").fitted()
    probe = Legality().eval()
    restore([probe], "legality")
    out = OUT / "confirmation" if args.confirm else OUT
    data = Dataset(s, load("test", out))
    for name in args.arms:
        s.fitted(name)
        evaluate(s, probe, data, name, controls=name == "baseline", out=out)


if __name__ == "__main__":
    main()
