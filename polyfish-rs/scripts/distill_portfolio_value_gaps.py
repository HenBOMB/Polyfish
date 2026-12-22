"""Fit an exact endpoint critic, then train a frozen-head forecast to preserve its rankings."""

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from evaluate_portfolio_commitments import endpoint, load_panel, paired_interval
from portfolio_hierarchy import HORIZON, Hierarchy, goal_key, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_portfolio_hierarchy import high_panel, pairwise
from world_pilot_portfolio_train import load_portfolio


@dataclass(frozen=True)
class Panel:
    seeds: list[int]
    context: torch.Tensor
    exact: torch.Tensor
    outcomes: torch.Tensor
    live: torch.Tensor

    @property
    def expected(self):
        return self.outcomes.mean(dim=1)


def align_replies(strategist, greedy):
    by_id = {row["id"]: row for row in greedy}
    root_ids = {row["id"] for row in strategist}
    if by_id.keys() != root_ids or len(root_ids) != len(strategist) or len(by_id) != len(greedy):
        raise ValueError("the two reply panels must have identical, distinct roots")
    aligned = []
    for row in strategist:
        other = by_id.get(row["id"])
        if other is None or any(row[key] != other[key] for key in ("seed", "seat", "turn", "packed", "proposal")):
            raise ValueError("opponents did not start from the same observation and frozen policy")
        branches = {goal_key(branch["spec"]): branch for branch in other["branches"]}
        keys = [goal_key(branch["spec"]) for branch in row["branches"]]
        if set(branches) != set(keys) or len(branches) != len(keys) or other["proposal"] is None:
            raise ValueError("the two replies did not use the same goal catalog")
        ordered = [branches[key] for key in keys]
        if any(x["spec"] != y["spec"] or any(x["rounds"][0][field] != y["rounds"][0][field]
                                           for field in ("actions", "orders", "facts_after_own_turn"))
               for x, y in zip(ordered, row["branches"], strict=True)):
            raise ValueError("the focal actor diverged before the first opponent reply")
        aligned.append({**other, "branches": ordered})
    return aligned


def gather(states, indices):
    return states.gather(1, indices.unsqueeze(-1).expand(-1, -1, states.size(-1)))


@torch.no_grad()
def make_panel(network, actor, encoder, rows, repeats):
    start, code, valid, exact1, outcomes1 = high_panel(actor, encoder, rows)
    _, _, _, exact2, outcomes2 = high_panel(actor, encoder, repeats)
    indices, _, _ = network.plan(start, code, valid)
    for row, shortlist in zip(rows, indices.tolist(), strict=True):
        actual = [goal_key(row["branches"][i]["spec"]) for i in shortlist]
        saved = [goal_key(spec) for spec in row["proposal"]["goals"]]
        if actual != saved:
            raise ValueError(f"{row['id']}: the frozen proposer changed the archived shortlist")
    exact = torch.stack((gather(exact1, indices), gather(exact2, indices)), dim=1)
    labels = torch.stack((outcomes1.gather(1, indices), outcomes2.gather(1, indices)), dim=1)
    live = torch.tensor([
        [[endpoint(row["branches"][i], HORIZON)["result"] is None for i in shortlist]
         for row in (one, two)]
        for one, two, shortlist in zip(rows, repeats, indices.tolist(), strict=True)
    ])
    return Panel([row["seed"] for row in rows], gather(network.context(start, code), indices),
                 exact, labels, live)


def gaps(values):
    return values.unsqueeze(-1) - values.unsqueeze(-2)


def regret(scores, expected):
    chosen = expected.gather(1, scores.argmax(dim=1, keepdim=True)).squeeze(1)
    return expected.max(dim=1).values - chosen


def repeated_pairs(panel):
    return (gaps(panel.outcomes) > 0).all(dim=1)


def metrics(scores, panel):
    expected = panel.expected
    ranks = regret(scores, expected)
    positive = gaps(expected) > 0
    stable = repeated_pairs(panel)
    differences = gaps(scores)
    correct = (differences > 0).float() + 0.5 * (differences == 0).float()
    decisive = positive.any(dim=(1, 2))
    both_live = panel.live.all(dim=1)
    live_pairs = positive & both_live.unsqueeze(1) & both_live.unsqueeze(2)
    live_slates = panel.live.all(dim=-1) & (gaps(panel.outcomes) > 0).any(dim=(-1, -2))
    repeated_scores = scores[:, None, :].expand_as(panel.outcomes)
    per_opponent = regret(repeated_scores.flatten(0, 1), panel.outcomes.flatten(0, 1)).reshape_as(live_slates)
    return {
        "roots": len(expected),
        "maps": len(set(panel.seeds)),
        "decisive_roots": int(decisive.sum()),
        "regret": float(ranks.mean()),
        "score": float((expected.max(dim=1).values - ranks).mean()),
        "correct_best_of_decisive": int(((ranks == 0) & decisive).sum()),
        "pair_accuracy": float(correct[positive].mean()) if positive.any() else None,
        "repeated_pairs": int(stable.sum()),
        "repeated_pair_accuracy": float(correct[stable].mean()) if stable.any() else None,
        "median_repeated_gap": float(differences[stable].median()) if stable.any() else None,
        "nonterminal_pairs": int(live_pairs.sum()),
        "nonterminal_pair_accuracy": float(correct[live_pairs].mean()) if live_pairs.any() else None,
        "decisive_live_slates": int(live_slates.sum()),
        "live_regret": float(per_opponent[live_slates].mean()) if live_slates.any() else None,
        "brier": float(F.mse_loss(scores, expected)),
        "strategist_regret": float(regret(scores, panel.outcomes[:, 0]).mean()),
        "greedy_regret": float(regret(scores, panel.outcomes[:, 1]).mean()),
    }


def exact_scores(critic, panel):
    return critic(panel.exact).squeeze(-1).sigmoid().mean(dim=1)


def exact_loss(critic, panel):
    logits = critic(panel.exact).squeeze(-1)
    matchup = F.binary_cross_entropy_with_logits(logits, panel.outcomes)
    average = logits.sigmoid().mean(dim=1).clamp(1e-6, 1 - 1e-6)
    ranking = pairwise(average.logit(), panel.expected, torch.ones_like(average, dtype=torch.bool))
    return matchup + ranking


@dataclass(frozen=True)
class GapTargets:
    gaps: torch.Tensor
    weights: torch.Tensor
    mean_embedding: torch.Tensor


@torch.no_grad()
def build_targets(teacher, panel):
    values = exact_scores(teacher, panel)
    margin = gaps(values)
    actual = gaps(panel.outcomes)
    agreed = (actual >= 0).all(dim=1) & (actual > 0).any(dim=1) & (margin > 0)
    stable = repeated_pairs(panel)
    weighted = torch.where(stable, 1., 0.25) * agreed
    return GapTargets(margin, weighted, panel.exact.mean(dim=1))


def forecaster_losses(forecaster, critic, panel, target):
    forecast = forecaster(panel.context).tanh()
    logits = critic(forecast).squeeze(-1)
    scores = logits.sigmoid()
    anchor = F.mse_loss(forecast, target.mean_embedding)
    relative = F.mse_loss(forecast - forecast.mean(1, keepdim=True),
                          target.mean_embedding - target.mean_embedding.mean(1, keepdim=True))
    outcomes = F.binary_cross_entropy_with_logits(logits, panel.expected)
    outcomes += pairwise(logits, panel.expected, torch.ones_like(logits, dtype=torch.bool))
    margin_error = F.smooth_l1_loss(gaps(scores), target.gaps, beta=0.1, reduction="none")
    pairs = (target.weights > 0).sum(dim=(1, 2))
    across_roots = (margin_error * target.weights).sum(dim=(1, 2)) / pairs.clamp_min(1)
    gap = across_roots.sum() / (pairs > 0).sum().clamp_min(1)
    return forecast, logits, anchor, relative, outcomes, gap


@torch.no_grad()
def forecast_report(forecaster, critic, panel, target):
    _, logits, anchor, relative, outcomes, gap = forecaster_losses(forecaster, critic, panel, target)
    scores = logits.sigmoid()
    return {
        **metrics(scores, panel),
        "anchor_mse": float(anchor),
        "effect_mse": float(relative),
        "outcome_loss": float(outcomes),
        "gap_loss": float(gap),
        "teacher_pairs": int((target.weights > 0).sum()),
        "teacher_repeated_pairs": int((target.weights == 1).sum()),
    }


def fit(module, objective, validate, updates, lr=0.001, tail_only=False, interval=10):
    module.requires_grad_(not tail_only)
    if tail_only:
        module[-1].requires_grad_(True)
    optimizer = torch.optim.AdamW([p for p in module.parameters() if p.requires_grad], lr=lr)
    first = validate(module)
    history = [{"update": 0, "validation": first}]
    best = (first["regret"], first["brier"]), 0, copy.deepcopy(module.state_dict())
    for step in range(1, updates + 1):
        loss = objective(module)
        if not loss.isfinite():
            raise ValueError("nonfinite distillation objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % interval == 0 or step == updates:
            result = validate(module)
            history.append({"update": step, "training_loss": float(loss.detach()), "validation": result})
            candidate = (result["regret"], result["brier"])
            if candidate < best[0]:
                best = candidate, step, copy.deepcopy(module.state_dict())
    module.load_state_dict(best[2])
    return module.eval().requires_grad_(False), best[1], history


def read_panels(args, source, actor, encoder, network):
    files = {
        "train": (args.strategist_dev, args.greedy_repeats),
        "validation": (args.strategist_validation or args.strategist_dev,
                       args.greedy_validation or args.greedy_repeats),
    }
    if not args.validation_only:
        files["test"] = args.strategist_test, args.greedy_repeats
    ranker = read_json(args.strategist_dev / "collection.json")["ranker"]
    panels = {}
    for split, (one, two) in files.items():
        for directory, policy in ((one, "strategist"), (two, "greedy")):
            metadata = read_json(directory / "collection.json")
            if metadata["opponent"] != policy or metadata["actor"] != source["actor"] or metadata["ranker"] != ranker:
                raise ValueError("expected distinct opponents with the same frozen actor and lower prior")
        rows = load_panel(one / f"{split}.jsonl.gz")
        replies = align_replies(rows, load_panel(two / f"{split}.jsonl.gz"))
        panels[split] = make_panel(network, actor, encoder, rows, replies)
    training = set(panels["train"].seeds) | set(source["train_seeds"])
    validation = set(panels["validation"].seeds) | set(source["validation_seeds"])
    test = set(panels["test"].seeds) if "test" in panels else set()
    if training & (validation | test) or validation & test:
        raise ValueError("value gap training and evaluation must be map disjoint")
    return panels, sorted(training), sorted(validation)


def save_checkpoint(path, source, teacher, forecast, train_seeds, val_seeds):
    state = source["state"].copy()
    state.update({f"value.{name}": value for name, value in teacher.state_dict().items()})
    state.update({f"forecast.{name}": value for name, value in forecast.state_dict().items()})
    torch.save({**source, "state": state, "train_seeds": train_seeds, "validation_seeds": val_seeds}, path)


def paired_effect(new, old, panel):
    change = regret(new, panel.expected) - regret(old, panel.expected)
    return {"regret_delta": float(change.mean()),
            "map_paired_95_interval": paired_interval(list(zip(panel.seeds, change.tolist(), strict=True)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "strategist-dev", "strategist-test", "greedy-repeats", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--strategist-validation", type=Path)
    parser.add_argument("--greedy-validation", type=Path)
    parser.add_argument("--critic-updates", type=int, default=160)
    parser.add_argument("--frozen-critic", type=Path, help="reuse a value-only fit as the exact teacher")
    parser.add_argument("--forecast-updates", type=int, default=240)
    parser.add_argument("--gap-weight", type=float, default=1.5)
    parser.add_argument("--decision-credit", choices=("exact-gap", "live-order"), default="exact-gap")
    parser.add_argument("--forecast-lr", type=float, default=0.001)
    parser.add_argument("--forecast-tail-only", action="store_true")
    parser.add_argument("--forecast-drift-weight", type=float, default=0)
    parser.add_argument("--embedding-weight", type=float, default=1)
    parser.add_argument("--outcome-weight", type=float, default=0.3)
    parser.add_argument("--forecast-check-every", type=int, default=10)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if min(args.critic_updates, args.forecast_updates) < 1 or not 0 < args.gap_weight < float("inf"):
        parser.error("updates and gap weight must be positive")
    if (not 0 < args.forecast_lr < float("inf") or args.forecast_check_every < 1
            or any(not 0 <= weight < float("inf") for weight in (
                args.forecast_drift_weight, args.embedding_weight, args.outcome_weight
            ))):
        parser.error("forecast learning rate and check interval must be positive, and loss weights nonnegative")
    started = time.monotonic()
    torch.set_num_threads(4)
    source = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    base = Path(source["actor"]["base"]["path"])
    encoder_file = Path(source["state_encoder"]["path"])
    if checkpoint_identity(base) != source["actor"]["base"] or checkpoint_identity(encoder_file) != source["state_encoder"]:
        raise ValueError("the frozen actor or endpoint encoder changed")
    actor, _ = load_portfolio(base, torch.device("cpu"))
    encoder = load_state_encoder(encoder_file)
    network = Hierarchy(actor.core.latent)
    network.load_state_dict(source["state"])
    network.eval().requires_grad_(False)
    panels, train_seeds, val_seeds = read_panels(args, source, actor, encoder, network)
    train, valid = panels["train"], panels["validation"]
    args.output.mkdir(parents=True, exist_ok=False)

    def validate_teacher(critic):
        with torch.no_grad():
            return metrics(exact_scores(critic, valid), valid)

    if args.frozen_critic is None:
        teacher, teacher_step, teacher_history = fit(
            copy.deepcopy(network.value), lambda fitted: exact_loss(fitted, train),
            validate_teacher, args.critic_updates,
        )
    else:
        fitted = torch.load(args.frozen_critic, weights_only=True, map_location="cpu")
        if (fitted["actor"], fitted["state_encoder"]) != (source["actor"], source["state_encoder"]) or any(
            not torch.equal(value, fitted["state"][name]) for name, value in source["state"].items()
            if not name.startswith("value.")
        ):
            raise ValueError("the supplied critic must differ from the original model only in the value weights")
        if (set(fitted["train_seeds"]) - set(train_seeds) or set(fitted["validation_seeds"]) - set(val_seeds)):
            raise ValueError("the supplied critic used maps outside the declared training and validation sets")
        teacher = copy.deepcopy(network.value)
        teacher.load_state_dict({name.removeprefix("value."): value for name, value in fitted["state"].items()
                                 if name.startswith("value.")})
        teacher_step, teacher_history = None, []
    targets = {name: build_targets(teacher, panel) for name, panel in panels.items()}
    if args.decision_credit == "exact-gap" and not (targets["train"].weights == 1).any():
        raise ValueError("the exact critic had no training pairs corroborated by both opponents")
    report = {"teacher_update": teacher_step, "teacher_history": teacher_history, "arms": {}, "comparisons": {},
              "settings": {"critic_updates": args.critic_updates, "forecast_updates": args.forecast_updates,
                           "gap_weight": args.gap_weight, "checkpoint": str(args.checkpoint),
                           "forecast_lr": args.forecast_lr, "forecast_tail_only": args.forecast_tail_only,
                           "forecast_drift_weight": args.forecast_drift_weight,
                           "embedding_weight": args.embedding_weight, "outcome_weight": args.outcome_weight,
                           "forecast_check_every": args.forecast_check_every,
                           "decision_credit": args.decision_credit,
                           "frozen_critic": checkpoint_identity(args.frozen_critic) if args.frozen_critic else None}}
    forecasts = {"shipped": (network.forecast, network.value), "frozen_head": (network.forecast, teacher)}
    with torch.no_grad():
        original_target = network.forecast(train.context).tanh()
    candidate_name = "value_gaps" if args.decision_credit == "exact-gap" else "live_order"
    for name, weight in (("continuation", 0), (candidate_name, args.gap_weight)):
        def loss(forecast):
            prediction, logits, absolute, relative, outcomes, gap = forecaster_losses(
                forecast, teacher, train, targets["train"]
            )
            objective = args.embedding_weight * (3 * absolute + 6 * relative) + args.outcome_weight * outcomes
            if weight:
                # Learn directly from each opponent on same-root pairs while both games are live.
                credit = (gap if args.decision_credit == "exact-gap" else
                          pairwise(logits[:, None, :].expand_as(train.outcomes), train.outcomes, train.live))
                objective = objective + weight * credit
            if args.forecast_drift_weight:
                objective = objective + args.forecast_drift_weight * F.mse_loss(
                    prediction, original_target
                )
            return objective

        forecast, update, history = fit(
            copy.deepcopy(network.forecast), loss,
            lambda fitted: forecast_report(fitted, teacher, valid, targets["validation"]), args.forecast_updates,
            lr=args.forecast_lr, tail_only=args.forecast_tail_only, interval=args.forecast_check_every,
        )
        forecasts[name] = (forecast, teacher)
        report["arms"][name] = {"selected_update": update, "history": history}
        save_checkpoint(args.output / f"{name}.pt", source, teacher, forecast, train_seeds, val_seeds)
    with torch.no_grad():
        for split, panel in panels.items():
            exact = exact_scores(teacher, panel)
            report.setdefault("exact_teacher", {})[split] = metrics(exact, panel)
            predictions = {}
            for name, (forecast, critic) in forecasts.items():
                predictions[name] = critic(forecast(panel.context).tanh()).squeeze(-1).sigmoid()
                report["arms"].setdefault(name, {})[split] = forecast_report(forecast, critic, panel, targets[split])
            report["comparisons"][split] = {
                name: paired_effect(predictions[candidate_name], predictions[name], panel)
                for name in ("continuation", "frozen_head", "shipped")
            }
            report.setdefault("against_shipped", {})[split] = {
                name: paired_effect(scores, predictions["shipped"], panel)
                for name, scores in (("continuation", predictions["continuation"]), ("exact_teacher", exact))
            }
    report["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", report)
    print({"exact_teacher_update": teacher_step,
           **{name: arm.get("selected_update") for name, arm in report["arms"].items()},
           "validation": report["comparisons"]["validation"], "test": report["comparisons"].get("test")}, flush=True)


if __name__ == "__main__":
    main()
