"""Probe board facts and intervene on frozen five-turn endpoint embeddings."""

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from distill_portfolio_value_gaps import gaps
from run_portfolio_planner import checkpoint_identity, log_json
from train_live_portfolio_critic import compare, report_scores
from world_pilot_common import mlp

GROUPS = {
    "economy_and_technology": ("stars", "income", "cities", "technologies_owned"),
    "territory_and_exploration": ("owned_tiles", "known_tiles", "visible_enemy_cities", "neutral_villages_visible"),
    "army_size_and_value": ("units", "army", "visible_enemy_units", "visible_enemy_army"),
    "deployment_and_villages": ("friendly_units_center", "visible_enemy_units_center",
                                "villages_with_friendly_unit_within_two", "villages_with_enemy_unit_within_two",
                                "friendly_units_on_villages"),
    "city_pressure_and_capital": ("friendly_cities_with_enemy_within_two", "enemy_cities_with_friendly_within_two",
                                  "visible_enemy_units_within_two_of_capital", "capital_owned", "capital_sieged",
                                  "garrison_hp", "nearest_enemy", "nearest_support"),
}
PENALTIES = (0.001, 0.01, 0.1, 1, 10)


@dataclass(frozen=True)
class Probe:
    weight: torch.Tensor
    bias: torch.Tensor
    penalty: torch.Tensor

    def __call__(self, x):
        return x @ self.weight + self.bias


def center(values):
    return values - values.mean(dim=1, keepdim=True)


def fit_probe(x, y, validation, targets):
    x, y = x.flatten(0, 1).double(), y.flatten(0, 1).double()
    validation, targets = validation.flatten(0, 1).double(), targets.flatten(0, 1).double()
    average, label_average = x.mean(0), y.mean(0)
    deviations = x.std(0, unbiased=False).clamp_min(1e-5)
    x_std = (x - average) / deviations
    gram = x_std.T @ x_std / len(x)
    rhs = x_std.T @ (y - label_average) / len(x)
    identity = torch.eye(gram.size(0), dtype=gram.dtype)
    weights = torch.stack([torch.linalg.solve(gram + identity * a, rhs) / deviations[:, None] for a in PENALTIES])
    predictions = (validation - average) @ weights + label_average
    best = (predictions - targets).square().mean(1).argmin(0)
    selected = weights[best, :, torch.arange(y.size(1))].T.float()
    return Probe(selected, label_average.float() - average.float() @ selected, torch.tensor(PENALTIES)[best])


def feature_metrics(predicted, actual, baseline, names):
    delta = (actual[:, :, None] - actual[:, None, :])
    estimates = predicted[:, :, None] - predicted[:, None, :]
    unequal = delta > 1e-6
    correct = (estimates > 1e-6).float() + 0.5 * (estimates.abs() <= 1e-6).float()
    residual = (predicted - actual).square().mean(dim=(0, 1))
    reference = (baseline - actual).square().mean(dim=(0, 1))
    errors = (predicted - actual).abs().mean(dim=(0, 1))
    return {
        name: {"r2_vs_baseline": float(1 - residual[i] / reference[i]) if reference[i] > 1e-8 else None,
               "mae": float(errors[i]),
               "ordered_pairs": int(unequal[..., i].sum()),
               "pair_direction_accuracy": (float(correct[..., i][unequal[..., i]].mean())
                                           if unequal[..., i].any() else None)}
        for i, name in enumerate(names)
    }


def panels(data):
    keys = ("seeds", "ids", "turns", "goals", "exact", "predicted", "facts", "outcomes", "live", "predicted_scores", "exact_scores")
    result = {}
    for split in ("train", "validation", "test"):
        columns = {}
        for key in keys:
            array = data[f"{split}_{key}"]
            columns[key] = array if array.dtype.kind in "US" else torch.from_numpy(array)
        result[split] = SimpleNamespace(**columns)
    return result


def frozen_critic(data):
    first, bias1, second, bias2 = (torch.from_numpy(data[f"critic_{key}"]) for key in ("0.weight", "0.bias", "2.weight", "2.bias"))

    def logits(embedding):
        return F.linear(F.linear(embedding, first, bias1).relu(), second, bias2).squeeze(-1)

    return logits


def goal_codes(panel, vocabulary):
    return torch.from_numpy((panel.goals[..., None] == np.asarray(vocabulary)).astype(np.float32))


def run_probes(train, validation, test, names):
    vocabulary = sorted(set(train.goals.flatten().tolist()))
    def inputs(panel):
        return {"exact": panel.exact.mean(1), "forecast": panel.predicted, "goal_only": goal_codes(panel, vocabulary)}

    x_train, x_val, x_test = map(inputs, (train, validation, test))
    truth_train, truth_valid, truth_test = (panel.facts.mean(1) for panel in (train, validation, test))
    baseline = truth_train.mean(dim=(0, 1))
    absolute, relative, weights = {}, {}, {}
    for kind in x_train:
        p = fit_probe(x_train[kind], truth_train, x_val[kind], truth_valid)
        absolute[kind] = feature_metrics(p(x_test[kind]), truth_test, baseline, names)
        r = fit_probe(center(x_train[kind]), center(truth_train), center(x_val[kind]), center(truth_valid))
        relative[kind] = feature_metrics(r(center(x_test[kind])), center(truth_test), 0, names)
        weights[kind] = r
    relative["exact_probe_on_forecast"] = feature_metrics(weights["exact"](center(x_test["forecast"])),
                                                         center(truth_test), 0, names)
    relative["forecast_swapped"] = feature_metrics(weights["forecast"](center(x_test["forecast"].roll(1, dims=1))),
                                                  center(truth_test), 0, names)
    return {"absolute": absolute, "relative": relative,
            "penalty_relative": {kind: probe.penalty.tolist() for kind, probe in weights.items()}}, weights


def values_for_panel(scores, evaluation):
    return scores[:, None].expand_as(evaluation.targets)


def score_change(scores, baseline, evaluation, intervals=True):
    projected = values_for_panel(scores, evaluation)
    summary = report_scores(projected, evaluation)
    unequal = gaps(evaluation.targets.mean(1)) > 0
    differences = gaps(scores)[unequal]
    summary.update(decisive_pairs=int(unequal.sum()), ordered_pairs=float(
        (differences > 0).float().sum() + 0.5 * (differences == 0).float().sum()))
    if intervals:
        summary["versus_forecast"] = compare(projected, values_for_panel(baseline, evaluation), evaluation)
    return summary


def random_subspaces(width, ranks, count):
    rng = torch.Generator().manual_seed(272)
    return {rank: [torch.linalg.qr(torch.randn(width, rank, generator=rng), mode="reduced").Q
                   for _ in range(count)] for rank in ranks}


def value_directions(logits, training):
    examples = training.exact.mean(1).requires_grad_(True)
    slopes = torch.autograd.grad(logits(examples).sum(), examples)[0].flatten(0, 1)
    _, singular, directions = torch.linalg.svd(slopes, full_matrices=False)
    first = directions[0]
    first *= torch.sign(first @ slopes.mean(0))
    return first[:, None], float(singular[0].square() / singular.square().sum())


def pair_slices(test, baseline, corrected, direction, names):
    pair = torch.triu_indices(3, 3, offset=1)
    first, second = pair[0], pair[1]
    outcomes = test.outcomes.mean(1)
    target = outcomes[:, first] - outcomes[:, second]
    live = test.live.all(1)
    known = live[:, first] & live[:, second]
    slices = {}
    for label, selection in (("both_live", known), ("at_least_one_terminal", ~known)):
        choose = target.ne(0) & selection
        summary = {"pairs": int(choose.sum())}
        for name, scores in (("forecast", baseline), ("corrected", corrected)):
            delta = target * (scores[:, first] - scores[:, second])
            summary[name] = float((delta[choose] > 0).sum() + 0.5 * (delta[choose] == 0).sum())
        slices[label] = summary
    facts = test.facts.mean(1)
    exact = test.exact.mean(1) @ direction
    forecast = test.predicted @ direction
    truth = (facts[:, first] - facts[:, second])[known]
    exact_diff = (exact[:, first] - exact[:, second])[known]
    pred_diff = (forecast[:, first] - forecast[:, second])[known]
    slices["live_fact_signed_alignment"] = {
        name: {"exact": float(F.cosine_similarity(truth[:, i], exact_diff.squeeze(1), dim=0)),
               "forecast": float(F.cosine_similarity(truth[:, i], pred_diff.squeeze(1), dim=0))}
        for i, name in enumerate(names)
    }
    return slices


def interventions(score, test, probe, label_scale, names, direction, gradient_energy):
    ev = SimpleNamespace(targets=test.outcomes, live_shortlist=test.live, seeds=test.seeds.tolist())
    forecast, exact = test.predicted, test.exact.mean(1)
    baseline = score(forecast)
    torch.testing.assert_close(baseline, test.predicted_scores)
    torch.testing.assert_close(score(test.exact), test.exact_scores)
    predicted_effect, exact_effect = center(forecast), center(exact)
    predicted_state, exact_state = forecast.mean(1, keepdim=True), exact.mean(1, keepdim=True)
    effect_error = exact_effect - predicted_effect
    factor = exact_effect.square().sum(dim=(1, 2), keepdim=True).sqrt()
    factor /= predicted_effect.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)

    def patch(tensor, intervals=True):
        summary = score_change(score(tensor.clamp(-1, 1)), baseline, ev, intervals=intervals)
        return {**summary, "clipped_coordinates": float((tensor.abs() > 1).float().mean())}

    result = {
        "forecast": score_change(baseline, baseline, ev, intervals=False),
        "exact_mean": score_change(score(exact), baseline, ev),
        "exact_endpoints_scored_separately": score_change(score(test.exact).mean(1), baseline, ev),
        "exact_root_mean": patch(exact_state + predicted_effect),
        "exact_goal_effect": patch(predicted_state + exact_effect),
        "half_exact_goal_effect": patch(forecast + 0.5 * effect_error),
        "same_effect_norm_as_exact": patch(predicted_state + predicted_effect * factor),
    }
    def projection(delta, basis):
        return delta @ basis @ basis.T

    correction = projection(effect_error, direction)
    corrected = score((forecast + correction).clamp(-1, 1))
    result["top_value_direction"] = {
        **patch(forecast + correction),
        "unclipped": score_change(score(forecast + correction), baseline, ev),
        "training_gradient_energy": gradient_energy,
        "heldout_squared_goal_error_fraction": float(correction.square().sum() / effect_error.square().sum()),
        "largest_one_coordinate_weight_squared": float(direction.square().max()),
        "pair_slices": pair_slices(test, baseline, corrected, direction, names),
    }
    random = random_subspaces(forecast.size(-1), [1, 4], 32)
    random_regrets_by_rank = {}
    for rank, bases in random.items():
        regrets = torch.tensor([patch(forecast + projection(effect_error, q), intervals=False)["regret"]
                                for q in bases])
        result[f"random_rank_{rank}_control"] = {
            "samples": len(regrets), "mean_regret": float(regrets.mean()),
            "regret_10_50_90": torch.quantile(regrets, torch.tensor([0.1, 0.5, 0.9])).tolist(),
        }
        random_regrets_by_rank[rank] = regrets
    random_regrets = random_regrets_by_rank[4]
    for group, group_names in GROUPS.items():
        ix = [names.index(name) for name in group_names]
        weights = probe.weight[:, ix] / label_scale[ix].clamp_min(1e-5)
        basis = torch.linalg.svd(weights, full_matrices=False).U[:, :4]
        correct = patch(forecast + projection(effect_error, basis))
        wrong = patch(forecast + projection(exact_effect.roll(1, dims=1) - predicted_effect, basis))
        result[group] = {**correct, "goal_swapped_regret": wrong["regret"],
                         "value_direction_overlap_squared": float((basis.T @ direction).square().sum()),
                         "regret_quantile_of_random_controls": float((random_regrets <= correct["regret"]).float().mean())}
    return result, corrected


def repeated_goal_offset(training, test):
    def contrast(panel):
        scope = (panel.goals == "expand").any(1) & (panel.goals == "normal").any(1)
        i = torch.from_numpy(np.argmax(panel.goals[scope] == "expand", axis=1))
        j = torch.from_numpy(np.argmax(panel.goals[scope] == "normal", axis=1))
        rows = torch.arange(len(i))
        exact = panel.exact.mean(1)[scope]
        predicted = panel.predicted[scope]
        return predicted[rows, i] - predicted[rows, j], exact[rows, i] - exact[rows, j]

    return {
        key: {"pairs": len(held), "fraction_explained_by_the_same_offset_at_every_start":
              float(1 - (held - old.mean(0)).square().sum() / held.square().sum())}
        for key, old, held in zip(("forecast", "exact"), contrast(training), contrast(test), strict=True)
    }


def nonlinear_probe(train_x, train_y, valid_x, valid_y):
    torch.manual_seed(683)
    model = mlp(train_x.size(-1), 32, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(751)
    best = None
    history = []
    for step in range(1, 301):
        ids = torch.randint(len(train_x), (64,), generator=rng)
        loss = F.mse_loss(center(model(train_x[ids])), train_y[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            with torch.no_grad():
                held = float(F.mse_loss(center(model(valid_x)), valid_y))
            history.append({"update": step, "train_loss": float(loss.detach()), "validation_loss": held})
            if best is None or held < best[0]:
                best = (held, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model.eval().requires_grad_(False), best[1], history


def recover_direction(score, direction, training, validation, test):
    train_y, val_y, test_y = (center(panel.exact.mean(1)) @ direction for panel in (training, validation, test))
    vocab = sorted(set(training.goals.flatten().tolist()))
    train_kind, val_kind, test_kind = (center(goal_codes(panel, vocab)) for panel in (training, validation, test))
    goal = fit_probe(train_kind, train_y, val_kind, val_y)
    linear = fit_probe(center(training.predicted), train_y, center(validation.predicted), val_y)

    def features(panel):
        return torch.cat((panel.predicted, center(panel.predicted)), dim=-1)

    train_x, val_x, test_x = map(features, (training, validation, test))
    avg = train_x.mean(dim=(0, 1), keepdim=True)
    scale = train_x.flatten(0, 1).std(0).clamp_min(1e-4)
    y_scale = train_y.square().mean().sqrt().clamp_min(1e-4)
    nonlinear, update, losses = nonlinear_probe((train_x - avg) / scale, train_y / y_scale,
                                                (val_x - avg) / scale, val_y / y_scale)
    with torch.no_grad():
        base = center(test.predicted) @ direction
        readouts = {"uncorrected": base, "goal_only": goal(test_kind),
                    "linear_forecast": linear(center(test.predicted)),
                    "nonlinear_forecast": center(nonlinear((test_x - avg) / scale)) * y_scale}
        ev = SimpleNamespace(targets=test.outcomes, live_shortlist=test.live, seeds=test.seeds.tolist())
        baseline = score(test.predicted)
        measurements = {}
        for key, projected in readouts.items():
            patched = (test.predicted + (projected - base) @ direction.T).clamp(-1, 1)
            measurements[key] = {"r2_vs_no_effect": float(1 - (projected - test_y).square().sum() / test_y.square().sum()),
                                 **score_change(score(patched), baseline, ev)}
    return {"selected_update": update, "history": losses, "readouts": measurements}, {
        "state": nonlinear.state_dict(), "input_mean": avg, "input_scale": scale, "target_scale": y_scale,
        "direction": direction,
    }


def example_cases(test, names, probe, patched):
    actual = test.outcomes.mean(1)
    original = test.predicted_scores.argmax(1)
    recovered = patched.argmax(1)
    gain = actual.gather(1, recovered[:, None]).squeeze(1) - actual.gather(1, original[:, None]).squeeze(1)
    actual_facts = test.facts.mean(1)
    estimated = probe(center(test.predicted))
    result = {}
    for root in gain.argsort(descending=True, stable=True).tolist():
        if gain[root] <= 0:
            break
        right, wrong = int(recovered[root]), int(original[root])
        category = "both_live" if test.live[root, :, [right, wrong]].all() else "includes_terminal"
        if category in result:
            continue
        truth = actual_facts[root, right] - actual_facts[root, wrong]
        forecast = estimated[root, right] - estimated[root, wrong]
        result[category] = {
            "position": str(test.ids[root]), "turn": int(test.turns[root]),
            "predicted_pick": str(test.goals[root, wrong]), "patched_pick": str(test.goals[root, right]),
            "both_opponent_results": {"predicted_pick": test.outcomes[root, :, wrong].tolist(),
                                      "patched_pick": test.outcomes[root, :, right].tolist()},
            "forecast_scores": test.predicted_scores[root].tolist(),
            "facts_for_patched_minus_predicted": dict(zip(names, truth.tolist(), strict=True)),
            "inferred_facts_for_patched_minus_predicted": dict(zip(names, forecast.tolist(), strict=True)),
        }
        if len(result) == 2:
            break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with np.load(args.vectors, allow_pickle=False) as data:
        train, valid, test = panels(data).values()
        names = data["facts_names"].tolist()
        logits = frozen_critic(data)
    training_maps, valid_maps, test_maps = (set(split.seeds.tolist()) for split in (train, valid, test))
    if training_maps & valid_maps or test_maps & (training_maps | valid_maps):
        raise ValueError("the probe folds must be map disjoint")
    probes, weights = run_probes(train, valid, test, names)
    label_scale = center(train.facts.mean(1)).flatten(0, 1).std(0)
    direction, energy = value_directions(logits, train)
    def score(vector):
        return logits(vector).sigmoid()

    patches, recovered = interventions(score, test, weights["exact"], label_scale, names, direction, energy)
    rereading, probe = recover_direction(score, direction, train, valid, test)
    probe_path = args.output.with_suffix(".pt")
    with probe_path.open("xb") as destination:
        torch.save(probe, destination)
    report = {"vectors": checkpoint_identity(args.vectors), "test_roots": len(test.seeds), "test_maps": len(test_maps),
              "test_forecasts": int(np.prod(test.predicted.shape[:2])),
              "probes": probes, "interventions": patches, "normal_expansion_offset": repeated_goal_offset(train, test),
              "value_direction_readouts": rereading, "readout_checkpoint": checkpoint_identity(probe_path),
              "examples": example_cases(test, names, weights["forecast"], recovered)}
    log_json(args.output, report)
    print({name: round(arm["regret"], 5) for name, arm in patches.items() if "regret" in arm}, flush=True)


if __name__ == "__main__":
    main()
