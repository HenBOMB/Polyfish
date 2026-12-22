"""Fit the five-exchange predictor and distill shared-target turn preferences."""

import argparse
from collections import Counter
import copy
from pathlib import Path
from statistics import mean
import time

import torch
from torch.nn import functional as F

from evaluate_portfolio_commitments import endpoint, load_panel, paired_interval
from portfolio_hierarchy import (
    HORIZON, Hierarchy, board_embeddings, encode_endpoint, goal_key, goal_tensor,
    load_state_encoder, portfolio_features,
)
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_portfolio_ranker import load_ranker
from world_pilot_portfolio_train import load_portfolio


def high_panel(actor, encoder, rows):
    states = board_embeddings(actor, [row["packed"] for row in rows])
    groups = [row["branches"] for row in rows]
    code, valid = goal_tensor([[branch["spec"] for branch in group] for group in groups])
    targets = encode_endpoint(encoder, [endpoint(b, HORIZON) for group in groups for b in group])
    outcomes = torch.zeros(valid.shape)
    outcomes[valid] = torch.tensor([b["value"] for group in groups for b in group])
    states5 = targets.new_zeros((*valid.shape, targets.size(-1)))
    states5[valid] = targets
    return states, code, valid, states5, outcomes


def pairwise(scores, targets, valid, min_gap=0, matched=None):
    gap = targets.unsqueeze(-1) - targets.unsqueeze(-2)
    pairs = (gap > min_gap) & valid.unsqueeze(-1) & valid.unsqueeze(-2)
    if matched is not None:
        pairs &= matched.unsqueeze(-1) == matched.unsqueeze(-2)
    diff = scores.unsqueeze(-1) - scores.unsqueeze(-2)
    return (F.softplus(-diff) * pairs).sum() / pairs.sum().clamp_min(1)


def effects(values, valid):
    mask = valid.unsqueeze(-1)
    mean_state = (values * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
    return (values - mean_state) * mask


def high_loss(network, panel, separate_forecast_credit):
    z, code, valid, real, wdl = panel
    forecast, logits = network.all_forecasts(z, code)
    exact_scores = network.value(real).squeeze(-1)
    forecast_scores = network.value(forecast.detach() if separate_forecast_credit else forecast).squeeze(-1)
    absolute = F.mse_loss(forecast[valid], real[valid])
    relative = F.mse_loss(effects(forecast, valid)[valid], effects(real, valid)[valid])
    critic = F.binary_cross_entropy_with_logits(exact_scores[valid], wdl[valid])
    critic += pairwise(exact_scores, wdl, valid)
    best = wdl == wdl.masked_fill(~valid, -torch.inf).amax(1, keepdim=True)
    proposal = (logits.masked_fill(~valid, -torch.inf).logsumexp(1)
                - logits.masked_fill(~(best & valid), -torch.inf).logsumexp(1)).mean()
    # Keep the transition close to the observed-state metric while exposing the scorer to prediction error.
    predicted = F.binary_cross_entropy_with_logits(forecast_scores[valid], wdl[valid])
    predicted += pairwise(forecast_scores, wdl, valid)
    return 3 * absolute + 6 * relative + 0.5 * critic + 0.3 * predicted + 0.5 * proposal


@torch.no_grad()
def high_metrics(network, panel, seeds, intervals=False):
    z, code, valid, real, wdl = panel
    candidates, _, scores = network.plan(z, code, valid)
    proposed = wdl.gather(1, candidates)
    picked = proposed.gather(1, scores.argmax(dim=1, keepdim=True)).squeeze(1)
    best = wdl.masked_fill(~valid, -torch.inf).amax(1)
    top = proposed.amax(1)
    forecast, _ = network.all_forecasts(z, code)
    actual = effects(real, valid)
    predicted = effects(forecast, valid)
    shuffled = predicted.clone()
    for i, mask in enumerate(valid):
        shuffled[i, mask] = predicted[i, mask].roll(1, dims=0)
    exact_scores = network.value(real).squeeze(-1).masked_fill(~valid, -torch.inf)
    exact = wdl.gather(1, exact_scores.argmax(1, keepdim=True)).squeeze(1)
    exact_three = exact_scores.gather(1, candidates).argmax(1, keepdim=True)
    exact_proposed = proposed.gather(1, exact_three).squeeze(1)
    chosen_goals = code[..., 0].gather(1, candidates).gather(1, scores.argmax(dim=1, keepdim=True))
    report = {
        "regret": float((best - picked).mean()),
        "regret_within_three": float((top - picked).mean()),
        "proposal_regret": float((best - top).mean()),
        "exact_embedding_regret": float((best - exact).mean()),
        "exact_embedding_regret_within_three": float((top - exact_proposed).mean()),
        "endpoint_mse": float(F.mse_loss(forecast[valid], real[valid])),
        "score": float(picked.mean()),
        "baseline_score": float(wdl[:, 0].mean()),
        "expand_only_score": float(wdl[(code[..., 0] == 1) & valid].mean()),
        "chosen_kinds": Counter(int(kind) for kind in chosen_goals.flatten()),
        "decisive_roots": int((best[:, None] > wdl).logical_and(valid).any(1).sum()),
        "effect_mse": float(F.mse_loss(predicted[valid], actual[valid])),
        "no_effect_mse": float(actual[valid].square().mean()),
        "shuffled_effect_mse": float(F.mse_loss(shuffled[valid], actual[valid])),
    }
    if intervals:
        report["score_delta_interval"] = paired_interval(list(zip(seeds, (picked - wdl[:, 0]).tolist(), strict=True)))
    return report


@torch.no_grad()
def lower_panel(actor, ranker, encoder, network, rows, panel):
    root_z, codes, valid, _, _ = panel
    goals5, _ = network.all_forecasts(root_z, codes)
    probes, targets, goal_codes, seeds = [], [], [], []
    for i, row in enumerate(rows):
        for j, branch in enumerate(row["branches"]):
            for probe in branch["probes"]:
                probes.append(probe)
                targets.append(goals5[i, j])
                goal_codes.append(codes[i, j])
                seeds.append(row["seed"])
    if not probes:
        raise ValueError("the lower planner needs matched exact portfolio outcomes")
    chunks = [portfolio_features(actor, ranker, probes[i:i + 32]) for i in range(0, len(probes), 32)]
    # Every exact slate has two or three alternatives. Pad across encoding batches.
    width = max(slate.size(1) for _, slate, _, _ in chunks)
    z = torch.cat([x[0] for x in chunks])
    portfolio = torch.cat([F.pad(p, (0, 0, 0, width - p.size(1))) for _, p, _, _ in chunks])
    prior = torch.cat([F.pad(q, (0, width - q.size(1))) for _, _, q, _ in chunks])
    exists = torch.cat([F.pad(m, (0, width - m.size(1))) for _, _, _, m in chunks])
    following = encode_endpoint(encoder, [a["reply"] for p in probes for a in p["alternatives"]])
    target = torch.stack(targets)
    progress = torch.zeros_like(prior)
    progress[exists] = -(following - target.repeat_interleave(exists.sum(1), dim=0)).square().mean(-1)
    wdl = torch.zeros_like(prior)
    wdl[exists] = torch.tensor([a["value"] for p in probes for a in p["alternatives"]])
    unfinished = torch.zeros_like(exists)
    unfinished[exists] = torch.tensor([a["reply"]["result"] is None for p in probes for a in p["alternatives"]])
    remaining = torch.tensor([1 - p["commitment_exchange"] / HORIZON for p in probes])
    return z, portfolio, prior, torch.stack(goal_codes), target, remaining, exists, progress, wdl, unfinished, seeds


def lower_loss(network, panel, progress_weight, progress_on_ties):
    *inputs, valid, progress, wdl, unfinished, _ = panel
    scores = network.lower_scores(*inputs)
    closeness = pairwise(scores, progress, valid & unfinished, min_gap=0.005,
                         matched=wdl if progress_on_ties else None)
    actual = pairwise(scores, wdl, valid)
    return actual + progress_weight * closeness


@torch.no_grad()
def lower_metrics(network, panel):
    *inputs, valid, progress, wdl, unfinished, _ = panel
    current = inputs[2].masked_fill(~valid, -torch.inf).argmax(1, keepdim=True)
    learned = network.lower_scores(*inputs).masked_fill(~valid, -torch.inf).argmax(1, keepdim=True)
    best = wdl.masked_fill(~valid, -torch.inf).amax(1)
    progress_best = progress.masked_fill(~valid, -torch.inf).amax(1, keepdim=True)
    report = {}
    for name, picks in (("current", current), ("conditioned", learned)):
        report[name] = {
            "regret": float((best - wdl.gather(1, picks).squeeze(1)).mean()),
            "distance_regret": float((progress_best - progress.gather(1, picks)).mean()),
        }
    report["different_choices"] = int((learned != current).sum())
    report["probes"] = len(current)
    return report


def fit(network, parameters, training, validation, loss, evaluate, updates, metric):
    baseline = evaluate(network, validation)
    best = (metric(baseline), 0, copy.deepcopy(network.state_dict()))
    history = [{"update": 0, "validation": baseline}]
    optimizer = torch.optim.AdamW(parameters, lr=0.001)
    for step in range(1, updates + 1):
        objective = loss(network, training)
        if not objective.isfinite():
            raise ValueError("nonfinite hierarchy loss")
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        if step % 20 == 0 or step == updates:
            measured = evaluate(network, validation)
            history.append({"update": step, "training_loss": float(objective.detach()),
                            "validation_loss": float(loss(network, validation).detach()), "validation": measured})
            candidate = metric(measured)
            if candidate < best[0]:
                best = (candidate, step, copy.deepcopy(network.state_dict()))
    network.load_state_dict(best[2])
    return history, best[1]


def replay_metrics(rows):
    outcomes = []
    kinds = Counter()
    expansion = []
    for row in rows:
        proposal = row["proposal"]
        if proposal is None:
            raise ValueError("replay report needs an in-rollout hierarchy choice")
        by_goal = {goal_key(b["spec"]): b["value"] for b in row["branches"]}
        values = [by_goal[goal_key(goal)] for goal in proposal["goals"]]
        selected = goal_key(proposal["goals"][proposal["chosen"]])
        kinds["technology" if selected[1] is not None else selected[0]] += 1
        if ("expand", None, False) in by_goal:
            expansion.append(by_goal["expand", None, False])
        outcomes.append((row["seed"], values[proposal["chosen"]], max(values),
                         by_goal["normal", None, False], max(by_goal.values())))
    return {"roots": len(outcomes), "score": mean(x[1] for x in outcomes), "regret_within_three": mean(x[2] - x[1] for x in outcomes),
            "regret_on_recorded_catalog": mean(x[4] - x[1] for x in outcomes),
            "expand_only_score": mean(expansion) if len(expansion) == len(outcomes) else None,
            "chosen_goals": kinds,
            "no_commitment_score": mean(x[3] for x in outcomes),
            "score_delta_interval": paired_interval([(x[0], x[1] - x[3]) for x in outcomes])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state-encoder", type=Path)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--report-replay", action="store_true")
    parser.add_argument("--high-updates", type=int, default=160)
    parser.add_argument("--lower-updates", type=int, default=100)
    parser.add_argument("--progress-weight", type=float, default=0.4)
    parser.add_argument("--progress-on-ties", action="store_true")
    parser.add_argument("--separate-forecast-credit", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(613)
    torch.set_num_threads(4)
    if args.report_replay:
        log_json(args.output, {p.stem.split(".")[0]: replay_metrics(load_panel(p))
                               for p in sorted(args.data.glob("*.jsonl.gz"))})
        return
    if args.state_encoder is None or min(args.high_updates, args.lower_updates) < 1:
        parser.error("training needs a state encoder and positive update limits")
    started = time.monotonic()
    provenance = read_json(args.data / "collection.json")
    base = provenance["actor"]["base"]
    path = Path(base["path"])
    if checkpoint_identity(path)["sha256"] != base["sha256"]:
        raise ValueError("the actor encoder changed since data collection")
    actor, _ = load_portfolio(path, torch.device("cpu"))
    encoder = load_state_encoder(args.state_encoder)
    ranker = load_ranker(Path(provenance["ranker"]), actor)
    network = Hierarchy(actor.core.latent)
    encoder_id = checkpoint_identity(args.state_encoder)
    inherited_train, inherited_validation = set(), set()
    if args.warm_start:
        parent = torch.load(args.warm_start, weights_only=True, map_location="cpu")
        if parent["actor"] != provenance["actor"] or parent["state_encoder"] != encoder_id:
            raise ValueError("continuation needs the same actor and state encoder")
        network.load_state_dict(parent["state"])
        inherited_train.update(parent["train_seeds"])
        inherited_validation.update(parent["validation_seeds"])
    splits = ("train", "validation") if args.validation_only else ("train", "validation", "test")
    rows = {name: load_panel(args.data / f"{name}.jsonl.gz") for name in splits}
    seeds = {name: [r["seed"] for r in cases] for name, cases in rows.items()}
    if any(set(seeds[name]) & set(seeds[prior]) for i, name in enumerate(splits) for prior in splits[:i]):
        raise ValueError("hierarchy datasets overlap by map")
    test_seeds = set(seeds.get("test", ()))
    if (inherited_train & (set(seeds["validation"]) | test_seeds)
            or inherited_validation & (set(seeds["train"]) | test_seeds)):
        raise ValueError("warm-start data overlap a parent checkpoint's development splits")
    high = {name: high_panel(actor, encoder, cases) for name, cases in rows.items()}
    lower_params = list(network.lower.parameters())
    lower_ids = set(map(id, lower_params))
    high_params = [param for param in network.parameters() if id(param) not in lower_ids]
    high_history, high_step = fit(
        network, high_params, high["train"], high["validation"],
        lambda trained, panel: high_loss(trained, panel, args.separate_forecast_credit),
        lambda trained, panel: high_metrics(trained, panel, seeds["validation"]), args.high_updates,
        lambda result: (result["regret"], result["effect_mse"]),
    )
    lower = {name: lower_panel(actor, ranker, encoder, network, cases, high[name]) for name, cases in rows.items()}
    for param in high_params:
        param.requires_grad_(False)
    lower_history, lower_step = fit(
        network, lower_params, lower["train"], lower["validation"],
        lambda trained, panel: lower_loss(trained, panel, args.progress_weight, args.progress_on_ties),
        lower_metrics, args.lower_updates,
        lambda result: (result["conditioned"]["regret"], result["conditioned"]["distance_regret"]),
    )
    report = {"high": {name: high_metrics(network, high[name], seeds[name], intervals=True) for name in splits},
              "lower": {name: lower_metrics(network, lower[name]) for name in splits},
              "high_history": high_history, "lower_history": lower_history,
              "selected_high_update": high_step, "selected_lower_update": lower_step,
              "progress_weight": args.progress_weight, "progress_on_ties": args.progress_on_ties,
              "separate_forecast_credit": args.separate_forecast_credit,
              "seconds": time.monotonic() - started}
    output = args.output.with_suffix(".pt")
    torch.save({"state": network.state_dict(), "actor": provenance["actor"], "state_encoder": encoder_id,
                "train_seeds": sorted(inherited_train | set(seeds["train"])),
                "validation_seeds": sorted(inherited_validation | set(seeds["validation"])),
                "progress_weight": args.progress_weight, "progress_on_ties": args.progress_on_ties,
                "separate_forecast_credit": args.separate_forecast_credit}, output)
    log_json(args.output, report)
    print({"checkpoint": str(output), "high_update": high_step, "lower_update": lower_step}, flush=True)


if __name__ == "__main__":
    main()
