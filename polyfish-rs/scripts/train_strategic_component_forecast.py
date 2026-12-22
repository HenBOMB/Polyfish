"""Compare board-and-goal forecasters against a fixed strong reply policy."""

import copy
from dataclasses import replace
from math import isfinite
from pathlib import Path
import time

import torch
from torch import nn

from audit_portfolio_goal_collapse import normalized_geometry
from continue_strategic_forecast import ForecastBatch, combine, critic_logits, score
from distill_portfolio_value_gaps import regret
from evaluate_portfolio_commitments import paired_interval
from portfolio_hierarchy import Hierarchy, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from strategic_portfolio_targets import FIELDS, NAMES, TECH, load_prepared_split, load_split
from train_live_portfolio_critic import compare, report_scores
from train_portfolio_latent_anticollapse import earlier_test_seeds, pair_means, parser_for_experiment, residual
from train_signed_strategic_effects import shuffle_pairs
from train_strategic_portfolio_forecast import (
    bounded, expected_regret, gap_intervals, new_forecast, pairs, panel, reference, train_critic,
)
from world_pilot_common import mlp
from world_pilot_portfolio_train import load_portfolio


COMPONENTS = {
    "territory": (*FIELDS["regional"], *FIELDS["settlement"], "cities"),
    "economy": ("stars", "income", *TECH),
    "military": ("units", *FIELDS["contact"], *FIELDS["preparation"][:2], *FIELDS["payoff"], *FIELDS["capital"]),
}
ARMS = (("shared_mixed", False, False), ("components_mixed", True, False),
        ("shared_strategist", False, True), ("components_strategist", True, True))
CAPACITY = {"width32": (32,), "width128": (128,), "depth2": (96, 120)}
CAPACITY_SEEDS = (127, 811)
ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}
ACTIVATION_MILESTONES = (0, 200, 400, 800, 1200, 1600)
DECISION_MSE_WEIGHT = 0.1


class ComponentEffects(nn.Module):
    def __init__(self, feature_width):
        super().__init__()
        field_order = [fact for group in COMPONENTS.values() for fact in group]
        if sorted(field_order) != sorted(NAMES):
            raise ValueError("forecast components must partition the strategic state fields")
        self.register_buffer("field_order", torch.tensor([field_order.index(name) for name in NAMES]))
        self.heads = nn.ModuleList(mlp(feature_width, width, len(group))
                                   for width, group in zip((14, 10, 10), COMPONENTS.values(), strict=True))
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, features):
        return torch.cat([head(features) for head in self.heads], dim=-1)[..., self.field_order]


def board_goal_only(data):
    return replace(data, orders=data.orders[..., :0])


def strategist(data):
    return replace(data, replies=data.replies[:, :1], outcomes=data.outcomes[:, :1], live=data.live[:, :1])


def start_model(data, components, hidden=(), seed=127, activation="relu"):
    torch.manual_seed(seed)
    model = new_forecast(data)
    if components:
        model.effect = ComponentEffects(model.effect[0].in_features)
    elif hidden and hidden != CAPACITY["width32"]:
        layers = []
        width = model.effect[0].in_features
        for size in hidden:
            layers.extend((nn.Linear(width, size), ACTIVATIONS[activation]()))
            width = size
        output = nn.Linear(width, len(NAMES))
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        model.effect = nn.Sequential(*layers, output)
    return model.eval()


@torch.no_grad()
def measure(model, forks, critic, *, include_goal_gap=False, decision_metrics=False):
    raw, loss = forks.forward(model, slice(None), include_goal_gap=include_goal_gap)
    forecast = bounded(raw)
    scores = score(critic, forecast, forks.data, forks.ref)
    gaps = forks.pair.difference(forecast)
    left = ((gaps - forks.prior) / forks.ref.gap_scale)[forks.live]
    right = ((forks.gaps - forks.prior) / forks.ref.gap_scale)[forks.live]
    groups = {name: torch.tensor([NAMES.index(key) for key in fields]) for name, fields in COMPONENTS.items()}
    absolute = (((raw - forks.actual) / forks.ref.scale).square() * forks.ref.weights).mean()
    metrics = {"rank": report_scores(scores, panel(forks.data), from_logits=True),
               "loss": float(loss), "endpoint_mse": float(absolute),
               "live_pairs": int(forks.live.sum()),
               "geometry": normalized_geometry(left, right),
               "components": {name: normalized_geometry(left[:, indices], right[:, indices])
                              for name, indices in groups.items()}}
    if decision_metrics:
        logits = scores[:, 0]
        metrics["expected_regret"] = float(expected_regret(logits, forks.data.outcomes.mean(dim=1)))
        metrics["bounded_endpoint_mse"] = float(
            (((forecast - forks.actual) / forks.ref.scale).square() * forks.ref.weights).mean())
        metrics["logit_probability_choice_mismatches"] = int(
            (logits.argmax(dim=-1) != logits.sigmoid().argmax(dim=-1)).sum())
    return metrics, scores, gaps


@torch.no_grad()
def conditional_effects(model, train, other):
    def normalized_effects(forks):
        _, effect = model(*forks.features)
        predicted = forks.pair.difference(effect)
        known_gap = forks.pair.difference(forks.features[-3])
        actual = (forks.gaps - known_gap) / forks.ref.gap_scale
        return predicted, actual

    train_pair = replace(train.pair, live=train.live)
    predicted, actual = normalized_effects(train)
    predicted_prior, actual_prior = (pair_means(values, train_pair) for values in (predicted, actual))
    predicted, actual = normalized_effects(other)
    guess = residual(predicted, other.pair, predicted_prior)
    truth = residual(actual, other.pair, actual_prior)
    valid = other.live & torch.tensor([name in actual_prior for name in other.pair.names]).reshape_as(other.live)
    shuffled, comparable = shuffle_pairs(other.pair.names, other.data.seeds, valid)
    swapped = guess.flatten(0, 1)[shuffled].reshape_as(guess)
    return {"pairs": int(valid.sum()), "shuffled_pairs": int(comparable.sum()),
            "all": normalized_geometry(guess[valid], truth[valid]),
            "matched": normalized_geometry(guess[comparable], truth[comparable]),
            "shuffled": normalized_geometry(swapped[comparable], truth[comparable])}


def prior_cycle_error(forks):
    projected = forks.pair.difference(forks.features[-3])
    mismatch = (projected - forks.prior) / forks.ref.gap_scale
    partial = (forks.live.sum(1, keepdim=True) < forks.live.size(1)) & forks.live
    return {"live_pairs": int(forks.live.sum()), "pairs_on_partial_slates": int(partial.sum()),
            "all_pair_rms": float(mismatch[forks.live].square().mean().sqrt()),
            "partial_pair_rms": float(mismatch[partial].square().mean().sqrt()) if partial.any() else None}


def fit(name, components, train, valid, critic, include_goal_gap, args, hidden=(), seed=127, activation="relu",
        *, decision_mse_weight=None, validation_key=None):
    started = time.monotonic()
    model = start_model(train.data, components, hidden, seed, activation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.08)
    rng = torch.Generator().manual_seed(941)
    history, snapshots, best = [], {}, None
    milestones = {*ACTIVATION_MILESTONES, args.steps} if args.compare_activations else set()
    for update in range(args.steps + 1):
        if update in milestones:
            snapshots[update] = copy.deepcopy(model.state_dict())
        if update % 20 == 0 or update == args.steps:
            metrics, _, _ = measure(model, valid, critic, include_goal_gap=include_goal_gap,
                                    decision_metrics=args.compare_decision_loss)
            with torch.no_grad():
                raw, train_loss = train.forward(model, slice(None), include_goal_gap=include_goal_gap)
                training = {"train_loss": float(train_loss)}
                if args.compare_decision_loss:
                    train_logits = critic_logits(critic, bounded(raw), train.ref)
                    train_outcomes = train.data.outcomes.mean(dim=1)
                    train_regret = expected_regret(train_logits, train_outcomes)
                    training.update(train_endpoint_mse=float(train_loss), train_expected_regret=float(train_regret),
                                    train_hard_regret=float(regret(train_logits, train_outcomes).mean()))
                    if decision_mse_weight is not None:
                        training["train_loss"] = float(train_regret + decision_mse_weight * train_loss)
            if hidden:
                metrics["conditional_effect"] = conditional_effects(model, train, valid)
                effect_r2 = metrics["conditional_effect"]["all"]["r2_vs_zero"]
            else:
                effect_r2 = metrics["geometry"]["r2_vs_zero"]
            ranking = metrics["rank"]["regret"]
            key = (-effect_r2, ranking) if args.compare_capacity else (ranking, -effect_r2)
            if validation_key is not None:
                key = validation_key(metrics)
            history.append({"update": update, **training, "validation": metrics})
            if best is None or key < best[0]:
                best = (key, update, copy.deepcopy(model.state_dict()), ranking, effect_r2)
        if update == args.steps:
            break
        rows = torch.randint(len(train.data.seeds), (64,), generator=rng)
        raw, loss = train.forward(model, rows, include_goal_gap=include_goal_gap)
        if decision_mse_weight is not None:
            logits = critic_logits(critic, bounded(raw), train.ref)
            outcomes = train.data.outcomes[rows].mean(dim=1)
            loss = expected_regret(logits, outcomes) + decision_mse_weight * loss
        if not torch.isfinite(loss):
            raise ValueError(f"{name} forecast loss became nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    path = args.output / f"{name}.pt"
    last_effect = {"train": conditional_effects(model, train, train),
                   "validation": conditional_effects(model, train, valid)}
    if decision_mse_weight is None:
        objective = "endpoint_and_gap" if include_goal_gap else "endpoint_mse"
    else:
        objective = "expected_regret" if decision_mse_weight == 0 else "expected_regret_and_endpoint_mse"
    torch.save({"forecast": best[2], "update": best[1], "components": components, "objective": objective,
                "hidden": hidden, "seed": seed, "activation": activation, "milestones": snapshots,
                "decision_mse_weight": decision_mse_weight}, path)
    model.load_state_dict(best[2])
    record = {"update": best[1], "history": history, "checkpoint": checkpoint_identity(path),
              "objective": objective, "parameters": sum(p.numel() for p in model.parameters()),
              "hidden": hidden, "seed": seed, "activation": activation, "last_effect": last_effect,
              "decision_mse_weight": decision_mse_weight,
              "milestones": list(snapshots), "seconds": time.monotonic() - started}
    print({"arm": name, "update": best[1], "validation_regret": best[3], "validation_goal_effect_r2": best[4]},
          flush=True)
    return model.requires_grad_(False), record


def paired_results(new, old, scores, gaps, test):
    weights = test.ref.gap_scale
    pairs_new, pairs_old = (gaps[arm] for arm in (new, old))
    components = {}
    for name, fields in COMPONENTS.items():
        selected = torch.tensor([NAMES.index(field) for field in fields])
        weight = test.ref.weights[selected]
        newer = (((pairs_new - test.gaps) / weights)[test.live][:, selected].square() * weight).sum()
        older = (((pairs_old - test.gaps) / weights)[test.live][:, selected].square() * weight).sum()
        components[name] = {"error_reduction": float(1 - newer / older),
                            "paired_95_interval": gap_intervals(pairs_new, test.gaps, pairs_old, test.live,
                                                                 test.data, test.ref, fields)}
    return {"ranking": compare(scores[new], scores[old], panel(test.data)), "components": components}


@torch.no_grad()
def component_oracle(model, forks, critic):
    forecast = bounded(forks.forward(model, slice(None))[0])
    shared = forecast.mean(1, keepdim=True)
    exact_effect = forks.actual - forks.actual.mean(1, keepdim=True)
    baseline = score(critic, forecast, forks.data, forks.ref)
    results = {}
    for name, fields in COMPONENTS.items():
        indices = torch.tensor([NAMES.index(key) for key in fields])
        substituted = forecast.clone()
        substituted[..., indices] = (shared + exact_effect)[..., indices]
        values = score(critic, bounded(substituted), forks.data, forks.ref)
        results[name] = {"rank": report_scores(values, panel(forks.data), from_logits=True),
                         "vs_shared_strategist": compare(values, baseline, panel(forks.data))}
    return results


def capacity_results(metrics, scores, test):
    per_start = {}
    report = {}
    expected = test.data.outcomes.mean(1)
    for arm, hidden in CAPACITY.items():
        labels = [f"{arm}_{seed}" for seed in CAPACITY_SEEDS]
        values = [metrics[label] for label in labels]
        per_start[arm] = torch.stack([regret(scores[label].mean(1), expected) for label in labels]).mean(0)
        report[arm] = {"hidden": hidden, "regret": float(per_start[arm].mean()),
                       "endpoint_mse": sum(row["endpoint_mse"] for row in values) / len(values),
                       "effect_r2": sum(row["conditional_effect"]["all"]["r2_vs_zero"] for row in values) / len(values)}
    for arm, loss in per_start.items():
        delta = loss - per_start["width32"]
        report[arm]["regret_delta_vs_width32"] = float(delta.mean())
        report[arm]["regret_interval_vs_width32"] = paired_interval(list(zip(test.data.seeds, delta.tolist(), strict=True)))
    return report


def decision_loss_results(metrics, scores, test):
    outcomes = test.data.outcomes.mean(dim=1)
    matched = {}
    for seed in CAPACITY_SEEDS:
        baseline, decision = f"relu_{seed}", f"decision_{seed}"
        old, new = (regret(scores[arm].mean(dim=1), outcomes) for arm in (baseline, decision))
        matched[str(seed)] = new - old
    delta = torch.stack(list(matched.values())).mean(dim=0)
    result = {
        "regret_delta": float(delta.mean()),
        "regret_paired_95_interval": paired_interval(list(zip(test.data.seeds, delta.tolist(), strict=True))),
        "improved": sum(int((values < 0).sum()) for values in matched.values()),
        "worsened": sum(int((values > 0).sum()) for values in matched.values()),
        "decisions": delta.numel() * len(matched),
    }
    for field in ("endpoint_mse", "bounded_endpoint_mse"):
        result[field] = {arm: sum(metrics[f"{arm}_{seed}"][field] for seed in CAPACITY_SEEDS) / len(CAPACITY_SEEDS)
                         for arm in ("relu", "decision")}
    return result


def activation_results(models, records, scores, metrics, train, test, critic):
    expected = test.data.outcomes.mean(1)
    phases = {}
    for label, model in models.items():
        path = Path(records[label]["checkpoint"]["path"])
        if checkpoint_identity(path) != records[label]["checkpoint"]:
            raise ValueError(f"locked checkpoint changed for {label}")
        saved = torch.load(path, weights_only=True, map_location="cpu")
        phases[label] = {"selected": (scores[label], metrics[label]["conditional_effect"]["all"]["r2_vs_zero"])}
        for update, state in saved["milestones"].items():
            model.load_state_dict(state)
            _, values, _ = measure(model, test, critic)
            effect = conditional_effects(model, train, test)["all"]["r2_vs_zero"]
            phases[label][str(update)] = values, effect
        model.load_state_dict(saved["forecast"])
    result = {}
    per_start = {}
    for activation in ACTIVATIONS:
        labels = [f"{activation}_{seed}" for seed in CAPACITY_SEEDS]
        histories = [records[label]["history"] for label in labels]
        rows = []
        for run in zip(*histories, strict=True):
            if len({point["update"] for point in run}) != 1:
                raise ValueError("activation runs did not record the same updates")
            rows.append({"update": run[0]["update"],
                         "regret": sum(point["validation"]["rank"]["regret"] for point in run) / len(run),
                         "endpoint_mse": sum(point["validation"]["endpoint_mse"] for point in run) / len(run),
                         "train_mse": sum(point["train_loss"] for point in run) / len(run)})
        test_trend = {}
        for phase in phases[labels[0]]:
            predictions = [phases[label][phase] for label in labels]
            loss = torch.stack([regret(values.mean(1), expected) for values, _ in predictions]).mean(0)
            per_start[activation, phase] = loss
            test_trend[phase] = {"regret": float(loss.mean()),
                                 "effect_r2": sum(effect for _, effect in predictions) / len(predictions)}
        result[activation] = {"validation_curve": rows, "fresh_checkpoints": test_trend,
                              "selected_updates": [records[label]["update"] for label in labels]}
    for phase in result["silu"]["fresh_checkpoints"]:
        delta = per_start["silu", phase] - per_start["relu", phase]
        comparison = result["silu"]["fresh_checkpoints"][phase]
        comparison["regret_delta_vs_relu"] = float(delta.mean())
        comparison["paired_interval_vs_relu"] = paired_interval(list(zip(test.data.seeds, delta.tolist(), strict=True)))
    for activation, row in result.items():
        trend = row["fresh_checkpoints"]
        early = "400" if "400" in trend else "0"
        for phase, metrics_at_phase in trend.items():
            delta = per_start[activation, phase] - per_start[activation, early]
            metrics_at_phase["trend_baseline_update"] = int(early)
            metrics_at_phase["trend_regret_delta"] = float(delta.mean())
            metrics_at_phase["trend_paired_interval"] = paired_interval(list(zip(test.data.seeds, delta.tolist(), strict=True)))
    return result


def main():
    parser = parser_for_experiment(require_raw_splits=False)
    parser.add_argument("--prepared-corpus", type=Path, help="directory with prepared one-opponent targets")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--compare-gap-loss", action="store_true", help="compare with the earlier paired-gap objective")
    parser.add_argument("--include-mixed-control", action="store_true", help="include the historical mixed-opponent target")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--compare-capacity", action="store_true", help="compare width and depth with endpoint MSE")
    experiment.add_argument("--compare-activations", action="store_true", help="compare ReLU and SiLU at width 128")
    experiment.add_argument("--width-128", action="store_true", help="fit the 128-unit ReLU forecaster on two seeds")
    experiment.add_argument("--compare-decision-loss", action="store_true",
                            help="compare endpoint MSE against expected regret plus endpoint MSE at width 128")
    args = parser.parse_args()
    raw_splits = (args.train, args.extra_train, args.validation, args.test)
    if args.prepared_corpus:
        if any(raw_splits) or args.include_mixed_control:
            parser.error("--prepared-corpus supplies all splits and uses a single opponent")
    elif not all(raw_splits):
        parser.error("provide all four raw split inputs or --prepared-corpus")
    if not isfinite(args.lr) or args.lr <= 0 or args.steps <= 0:
        parser.error("training updates and learning rate must be positive")
    if args.compare_decision_loss and (args.compare_gap_loss or args.include_mixed_control):
        parser.error("decision-loss comparison uses only the matched Strategist endpoint-MSE control")
    started = time.monotonic()
    torch.set_num_threads(4)
    meta = read_json(args.spatial_fit / "report.json")
    source_path = Path(meta["identities"]["checkpoint"]["path"])
    if checkpoint_identity(source_path) != meta["identities"]["checkpoint"]:
        raise ValueError("the fixed hierarchy changed")
    source = torch.load(source_path, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("a frozen encoder changed")
    actor, params = load_portfolio(actor_path, "cpu")
    coarse = load_state_encoder(coarse_path)
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(source["state"])
    ranker = meta["ranker"]

    prepared = read_json(args.prepared_corpus / "prepared.json") if args.prepared_corpus else None
    if prepared and (prepared["hierarchy"], prepared["actor"], prepared["ranker"], prepared["opponent"]) != (
            meta["identities"]["checkpoint"], source["actor"], ranker, "strategist"):
        raise ValueError("the prepared corpus needs the same hierarchy, frozen actor and lower prior")

    def load(split, paths):
        data = (load_prepared_split(args.prepared_corpus, split, prepared) if prepared
                else load_split(split, paths, source, ranker, hierarchy, actor, coarse))
        return board_goal_only(data)

    train_data = load("train", args.train)
    if not prepared:
        train_data = combine(train_data, load("train", args.extra_train))
    valid_data = load("validation", args.validation)
    trained = set(train_data.seeds) | set(source["train_seeds"])
    validated = set(valid_data.seeds) | set(source["validation_seeds"])
    if trained & validated:
        raise ValueError("training and validation maps overlap")
    strong_train, strong_valid = strategist(train_data), strategist(valid_data)
    training_ref = reference(strong_train, pairs(strong_train))
    strong = ForecastBatch(strong_train, training_ref)
    mixed = ForecastBatch(train_data, training_ref)
    strong.live = mixed.live.clone()
    valid = ForecastBatch(strong_valid, training_ref)
    critic, critic_step, critic_history = train_critic(strong_train, strong_valid, training_ref, steps=240)

    args.output.mkdir(parents=True, exist_ok=False)
    critic_path = args.output / "critic.pt"
    torch.save(critic.state_dict(), critic_path)
    report = {"train_roots": len(train_data.seeds), "train_maps": len(set(train_data.seeds)),
              "train_pairs": int(strong.live.sum()), "source": meta["identities"]["checkpoint"],
              "forecast_steps": args.steps, "learning_rate": args.lr, "field_groups": COMPONENTS,
              "prior_cycle_error": {"train": prior_cycle_error(strong), "validation": prior_cycle_error(valid)},
              "critic": {"objective": "expected_regret", "checkpoint": checkpoint_identity(critic_path),
                         "update": critic_step, "history": critic_history},
              "training": {}}
    if prepared:
        report["prepared_corpus"] = prepared
    models, corpora = {}, {}
    if args.compare_capacity:
        runs = [(f"{arm}_{seed}", False, strong, False, hidden, seed, "relu")
                for arm, hidden in CAPACITY.items() for seed in CAPACITY_SEEDS]
    elif args.compare_activations:
        runs = [(f"{activation}_{seed}", False, strong, False, CAPACITY["width128"], seed, activation)
                for activation in ACTIVATIONS for seed in CAPACITY_SEEDS]
    elif args.width_128 or args.compare_decision_loss:
        runs = [(f"relu_{seed}", False, strong, False, CAPACITY["width128"], seed, "relu") for seed in CAPACITY_SEEDS]
        if args.compare_decision_loss:
            runs.extend((f"decision_{seed}", False, strong, False, CAPACITY["width128"], seed, "relu")
                        for seed in CAPACITY_SEEDS)
            report["decision_loss_mse_weight"] = DECISION_MSE_WEIGHT
            report["decision_loss_training_starts"] = int(
                (strong_train.outcomes.amax(dim=-1) > strong_train.outcomes.amin(dim=-1)).any(dim=-1).sum())
    else:
        runs = [(f"{name}_with_gap" if include_gap else name, components, strong if strong_only else mixed,
                 include_gap, (), 127, "relu")
                for name, components, strong_only in ARMS if strong_only or args.include_mixed_control
                for include_gap in ((False, True) if args.compare_gap_loss else (False,))]
    for label, components, data, include_gap, hidden, seed, activation in runs:
        models[label], report["training"][label] = fit(
            label, components, data, valid, critic, include_gap, args, hidden, seed, activation,
            decision_mse_weight=DECISION_MSE_WEIGHT if label.startswith("decision_") else None,
        )
        corpora[label] = data
        report["training"][label]["selected_effect"] = {
            "train": conditional_effects(models[label], data, data),
            "validation": conditional_effects(models[label], data, valid),
        }
    log_json(args.output / "locked_validation.json", report)

    used = trained | validated | earlier_test_seeds(args) | set(params["train_seeds"]) | set(params.get("validation_seeds", ()))
    test_data = load("test", args.test)
    if set(test_data.seeds) & used:
        raise ValueError("test seeds overlap earlier maps")
    test = ForecastBatch(strategist(test_data), training_ref)
    metrics, scores, gaps = {}, {}, {}
    for name, model in models.items():
        metrics[name], scores[name], gaps[name] = measure(model, test, critic,
                                                          decision_metrics=args.compare_decision_loss)
        metrics[name]["conditional_effect"] = conditional_effects(model, corpora[name], test)
    scores["exact"] = score(critic, test.actual, test.data, training_ref)
    metrics["exact"] = {"rank": report_scores(scores["exact"], panel(test.data), from_logits=True)}
    report["test"] = metrics
    if args.compare_capacity:
        report["capacity"] = capacity_results(metrics, scores, test)
    elif args.compare_activations:
        report["activation"] = activation_results(models, report["training"], scores, metrics, strong, test, critic)
    elif args.compare_decision_loss:
        report["decision_loss"] = decision_loss_results(metrics, scores, test)
    elif not args.width_128:
        contrasts = [("components_strategist", "shared_strategist")]
        if args.include_mixed_control:
            contrasts.extend((("shared_strategist", "shared_mixed"), ("components_mixed", "shared_mixed"),
                              ("components_strategist", "components_mixed")))
        if args.compare_gap_loss:
            contrasts.extend((name, f"{name}_with_gap") for name in models if not name.endswith("_with_gap"))
        report["paired"] = {f"{name}_vs_{baseline}": paired_results(name, baseline, scores, gaps, test)
                            for name, baseline in contrasts}
        report["exact_vs_shared_strategist"] = compare(scores["exact"], scores["shared_strategist"], panel(test.data))
        report["exact_component_oracle"] = component_oracle(models["shared_strategist"], test, critic)
    report["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", report)
    print({name: row["rank"]["regret"] for name, row in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()
