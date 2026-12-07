"""Evaluate matched goal effects and ranking within exact, held-out forks."""

from collections import defaultdict

import numpy as np
import torch

from world_pilot_graph_data import stack


def _pairwise_errors(prediction, target, shuffled, i, j):
    def errors(values):
        delta = target[i] - target[j]
        return np.square(values[i] - values[j] - delta).mean()

    return errors(prediction), errors(np.zeros_like(prediction)), np.mean([
        errors(prediction[order]) for order in shuffled
    ])


@torch.inference_mode()
def evaluate(model, groups, device):
    model.eval()
    rng = np.random.default_rng(48206)
    raw_rows, real_rows, predicted_rows = [], [], []
    roots = []
    for begin in range(0, len(groups), 8):
        part = groups[begin:begin + 8]
        flat = [row for group in part for row in group]
        counts = [len(group) for group in part]
        owners = torch.arange(len(part), device=device).repeat_interleave(
            torch.tensor(counts, device=device), output_size=len(flat))
        source = stack([group[0]["states"][0] for group in part], device)[0]
        h, z, _ = model.encode_packed(source)
        goals = torch.tensor([row["goal"] for row in flat], device=device)
        _, predicted, _, _, _ = model.slow(h[owners], z[owners], goals)
        target, counters, _ = stack([row["pre"] for row in flat], device)
        _, raw, _ = model.encode_pre_tanh(model.input_from_packed(target))
        actual = raw.tanh()
        predicted_value = model.value(predicted).tanh().flatten()
        exact_value = model.value(actual).tanh().flatten()
        decoded = model.economy_decoder(predicted)
        raw, actual, predicted, counters, decoded, predicted_value, exact_value = [
            value.cpu().numpy() for value in
            (raw, actual, predicted, counters, decoded, predicted_value, exact_value)
        ]
        raw_rows.append(raw)
        real_rows.append(actual)
        predicted_rows.append(predicted)
        end = 0
        for group, count in zip(part, counts):
            begin = end
            end += count
            rows = slice(begin, end)
            labels = np.array([r["result"] for r in group])
            regret = (labels.max() - labels) / 2
            rankable = labels.max() > labels.min()
            pair_i, pair_j = np.triu_indices(count, 1)
            order = rng.permutation(count)
            shuffled = [np.roll(order, shift)[order.argsort()] for shift in range(1, count)]
            latent_err = _pairwise_errors(predicted[rows], actual[rows], shuffled, pair_i, pair_j)
            decoded_err = _pairwise_errors(decoded[rows], counters[rows], shuffled, pair_i, pair_j)
            distinct = labels[pair_i] != labels[pair_j]
            root = {
                "seed": group[0]["seed"], "seat": group[0]["seat"], "turn": group[0]["root"],
                "goals": count, "rankable": bool(rankable),
                "predicted_regret": float(regret[predicted_value[rows].argmax()]),
                "exact_regret": float(regret[exact_value[rows].argmax()]),
                "random_regret": float(regret.mean()),
                "latent_forecast_mse": float(np.square(predicted[rows] - actual[rows]).mean()),
                "latent_within_root_var": float(actual[rows].var(0).mean()),
                "changed_counters": bool(decoded_err[1] > 1e-9),
            }
            for key, vals in (("latent_effect", latent_err), ("decoded_effect", decoded_err)):
                root.update({f"{key}_{method}": float(error) for method, error in
                             zip(("model", "no_change", "shuffle"), vals)})
            for name, value in (("exact", exact_value[rows]), ("predicted", predicted_value[rows])):
                vdiff = value[pair_i[distinct]] - value[pair_j[distinct]]
                label = labels[pair_i[distinct]] - labels[pair_j[distinct]]
                if rankable:
                    root[f"{name}_pair_accuracy"] = float(np.mean(
                        (vdiff * label > 0) + 0.5 * (vdiff == 0)))
            roots.append(root)
    result = {
        "maps": len({row["seed"] for row in roots}),
        "roots": len(roots),
        "distinct_outcome_roots": sum(row["rankable"] for row in roots),
        "changed_counter_roots": sum(row["changed_counters"] for row in roots),
        "roots_data": roots,
    }
    if not roots:
        return result
    keys = ("predicted_regret", "exact_regret", "random_regret", "latent_forecast_mse", "latent_within_root_var",
            "latent_effect_model", "latent_effect_no_change", "latent_effect_shuffle",
            "decoded_effect_model", "decoded_effect_no_change", "decoded_effect_shuffle")
    for key in keys:
        result[key] = float(np.mean([row[key] for row in roots]))
    for key in ("predicted_regret", "exact_regret", "random_regret",
                "predicted_pair_accuracy", "exact_pair_accuracy"):
        values = [row[key] for row in roots if row["rankable"]]
        result[f"{key}_distinct"] = float(np.mean(values)) if values else None
    for key, arrays in (("pre_tanh", raw_rows), ("exact_latent", real_rows), ("predicted_latent", predicted_rows)):
        values = np.concatenate(arrays, axis=0)
        result[f"{key}_variance"] = float(values.var(0).mean())
        if key == "exact_latent":
            result["tanh_saturation"] = float((np.abs(values) >= .95).mean())
    return result


def paired_interval(test, control, key="predicted_regret", *, distinct=False):
    def identity(row):
        return row["seed"], row["seat"], row["turn"]

    base = {identity(row): row for row in control["roots_data"]}
    diffs = defaultdict(list)
    for row in test["roots_data"]:
        baseline = base[identity(row)]
        if distinct and not baseline["rankable"]:
            continue
        diffs[row["seed"]].append(row[key] - baseline[key])
    per_map = np.array([np.mean(diffs[seed]) for seed in sorted(diffs)])
    if not len(per_map):
        return None
    rng = np.random.default_rng(8077)
    indices = rng.integers(0, len(per_map), size=(5000, len(per_map)))
    lo, hi = np.quantile(per_map[indices].mean(1), [.025, .975])
    return {"map_mean_delta": float(per_map.mean()), "ci95": [float(lo), float(hi)],
            "maps": int(len(per_map))}
