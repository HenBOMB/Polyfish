"""Fit the five-turn value head on exact, still-live goal alternatives."""

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from distill_portfolio_value_gaps import align_replies, gaps, gather, regret, save_checkpoint
from evaluate_portfolio_commitments import endpoint, load_panel
from portfolio_hierarchy import HORIZON, Hierarchy, goal_key, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_portfolio_hierarchy import high_panel, pairwise
from world_pilot_portfolio_train import load_portfolio

ARMS = {"ordinary": None, "catalog_pairs": "all", "live_pairs": "live"}


def select(values, indices):
    return torch.stack([side.gather(1, indices) for side in values.unbind(1)], dim=1)


@dataclass(frozen=True)
class Panel:
    seeds: list[int]
    exact: torch.Tensor
    predicted: torch.Tensor
    outcomes: torch.Tensor
    live: torch.Tensor
    valid: torch.Tensor
    indices: torch.Tensor

    @property
    def targets(self):
        return select(self.outcomes, self.indices)

    @property
    def live_shortlist(self):
        return select(self.live, self.indices)


def read_reply_rows(split, path, source, ranker, opponent):
    metadata = read_json(path / "collection.json")
    if (metadata["opponent"], metadata["actor"], metadata["ranker"]) != (opponent, source["actor"], ranker):
        raise ValueError(f"{path}: expected the named opponent and the frozen actor and lower prior")
    return load_panel(path / f"{split}.jsonl.gz")


def read_rows(split, directories, source, ranker):
    rows = [read_reply_rows(split, path, source, ranker, opponent)
            for path, opponent in zip(directories, ("strategist", "greedy"), strict=True)]
    return rows[0], align_replies(*rows)


@torch.no_grad()
def read_split(split, directories, source, ranker, network, actor, encoder):
    strategist, greedy = read_rows(split, directories, source, ranker)
    state, code, valid, exact_strategist, outcomes_strategist = high_panel(actor, encoder, strategist)
    _, _, _, exact_greedy, outcomes_greedy = high_panel(actor, encoder, greedy)
    indices, forecast, _ = network.plan(state, code, valid)
    for row, shortlist in zip(strategist, indices.tolist(), strict=True):
        actual = [goal_key(row["branches"][i]["spec"]) for i in shortlist]
        saved = [goal_key(spec) for spec in row["proposal"]["goals"]]
        if actual != saved:
            raise ValueError(f"{row['id']}: the frozen proposer changed the archived shortlist")

    def live_mask(rows):
        mask = torch.zeros_like(valid)
        mask[valid] = torch.tensor([endpoint(branch, HORIZON)["result"] is None
                                    for row in rows for branch in row["branches"]])
        return mask

    return Panel(
        [row["seed"] for row in strategist],
        torch.stack((exact_strategist, exact_greedy), dim=1), forecast,
        torch.stack((outcomes_strategist, outcomes_greedy), dim=1),
        torch.stack((live_mask(strategist), live_mask(greedy)), dim=1),
        valid, indices,
    )


def masks(panel):
    valid = panel.valid[:, None, :]
    unequal = gaps(panel.outcomes) > 0
    return {
        "all": unequal & valid.unsqueeze(-1) & valid.unsqueeze(-2),
        "live": unequal & panel.live.unsqueeze(-1) & panel.live.unsqueeze(-2),
    }


def objective(critic, panel, extra_pairs):
    logits = critic(panel.exact).squeeze(-1)
    shortlisted = select(logits, panel.indices)
    bce = F.binary_cross_entropy_with_logits(shortlisted, panel.targets)
    averaged = shortlisted.sigmoid().mean(dim=1).clamp(1e-6, 1 - 1e-6)
    pooled = pairwise(averaged.logit(), panel.targets.mean(dim=1), torch.ones_like(averaged, dtype=torch.bool))
    result = bce + pooled
    if extra_pairs is not None:
        # Both endpoints belong to the same starting board and continuation policy.
        contrast = (F.softplus(-gaps(logits)) * extra_pairs).sum() / extra_pairs.sum()
        result = result + contrast
    return result


@torch.no_grad()
def score(critic, panel, predicted=False):
    latent = panel.predicted
    if not predicted:
        latent = torch.stack([gather(side, panel.indices) for side in panel.exact.unbind(1)], dim=1)
    scores = critic(latent).squeeze(-1).sigmoid()
    return scores[:, None, :].expand_as(panel.targets) if predicted else scores


def decisions(scores, panel):
    targets = panel.targets
    live = panel.live_shortlist
    choice_regret = regret(scores.mean(dim=1), targets.mean(dim=1))
    decided = (gaps(targets) > 0).any(dim=(-1, -2))
    live_cases = live.all(dim=-1) & decided
    live_regret = regret(scores.flatten(0, 1), targets.flatten(0, 1)).reshape_as(live_cases)
    positive = gaps(targets) > 0
    live_pairs = positive & live.unsqueeze(-1) & live.unsqueeze(-2)
    difference = gaps(scores)
    pair_correct = (difference > 0).float() + 0.5 * (difference == 0).float()
    return choice_regret, live_cases, live_regret, live_pairs, pair_correct


def report_scores(scores, panel, *, from_logits=False):
    overall, cases, live_loss, pairs, correct = decisions(scores, panel)
    # Rank before sigmoid, which can round distinct high scores to the same float.
    probabilities = scores.sigmoid() if from_logits else scores
    return {
        "roots": len(overall), "maps": len(set(panel.seeds)), "regret": float(overall.mean()),
        "decisive_live_slates": int(cases.sum()),
        "live_regret": float(live_loss[cases].mean()) if cases.any() else None,
        "live_pairs": int(pairs.sum()),
        "live_pair_accuracy": float(correct[pairs].mean()) if pairs.any() else None,
        "brier": float(F.mse_loss(probabilities, panel.targets)),
    }


def compare(scores, reference, panel):
    overall, cases, live_loss, pairs, correct = decisions(scores, panel)
    old_overall, _, old_live, _, old_correct = decisions(reference, panel)
    numerators = torch.stack((overall - old_overall, ((live_loss - old_live) * cases).sum(1),
                              ((correct - old_correct) * pairs).sum(dim=(1, 2, 3))), dim=-1)
    denominators = torch.stack((torch.ones_like(overall), cases.sum(1), pairs.sum(dim=(1, 2, 3))), dim=-1)
    roots_by_map = {}
    for seed, row, count in zip(panel.seeds, numerators.tolist(), denominators.tolist(), strict=True):
        totals = roots_by_map.setdefault(seed, torch.zeros((2, 3), dtype=torch.float64))
        totals += torch.tensor((row, count), dtype=torch.float64)
    data = torch.stack(list(roots_by_map.values()))
    randomizer = random.Random(37)
    samples = torch.tensor([randomizer.choices(range(len(data)), k=len(data)) for _ in range(5000)])
    pooled = data[samples].sum(dim=1)
    result = {}
    for i, name in enumerate(("regret", "live_regret", "live_pair_accuracy")):
        valid = pooled[:, 1, i] > 0
        distribution = pooled[valid, 0, i] / pooled[valid, 1, i]
        count = denominators[:, i].sum()
        result[name] = {
            "delta": float(numerators[:, i].sum() / count) if count else None,
            "paired_95_interval": (torch.quantile(distribution, data.new_tensor([0.025, 0.975])).tolist()
                                   if distribution.numel() else None),
        }
    return result


def key(report):
    return report["live_regret"], -report["live_pair_accuracy"], report["brier"]


def fit(initial, train, valid, extra_pairs, updates, lr, regret_ceiling):
    critic = copy.deepcopy(initial).requires_grad_(True)
    optimizer = torch.optim.AdamW(critic.parameters(), lr=lr)
    history = []
    best = None
    for step in range(updates + 1):
        if step % 10 == 0 or step == updates:
            summary = report_scores(score(critic, valid), valid)
            history.append({"update": step, "validation": summary, "train": report_scores(score(critic, train), train),
                            "training_loss": float(objective(critic, train, extra_pairs).detach())})
            candidate = key(summary)
            if summary["regret"] <= regret_ceiling and (best is None or candidate < best[0]):
                best = (candidate, step, copy.deepcopy(critic.state_dict()))
        if step == updates:
            break
        loss = objective(critic, train, extra_pairs)
        if not loss.isfinite():
            raise ValueError("the head's loss became nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    critic.load_state_dict(best[2])
    return critic.eval().requires_grad_(False), best[1], history


def audit(heads, panel):
    exact = {name: score(critic, panel) for name, critic in heads.items()}
    forecast = {name: score(critic, panel, predicted=True) for name, critic in heads.items()}
    return {
        "exact": {name: report_scores(values, panel) for name, values in exact.items()},
        "predicted": {name: report_scores(values, panel) for name, values in forecast.items()},
        "exact_vs_ordinary": {name: compare(exact[name], exact["ordinary"], panel) for name in ARMS if name != "ordinary"},
        "exact_vs_original": {name: compare(exact[name], exact["original"], panel) for name in ARMS},
        "predicted_vs_original": {name: compare(forecast[name], forecast["original"], panel) for name in ARMS},
        "forecast_vs_exact": {name: compare(forecast[name], exact[name], panel) for name in heads},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("train", "validation", "test"):
        parser.add_argument(f"--{name}", type=Path, nargs=2, metavar=("STRATEGIST", "GREEDY"))
    parser.add_argument("--fitted", type=Path, help="directory of locked validation-selected checkpoints")
    parser.add_argument("--updates", type=int, default=240)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if args.fitted:
        if not args.test or args.train or args.validation:
            parser.error("--fitted requires only --test")
    elif not args.train or not args.validation or args.test:
        parser.error("fit on --train and --validation before running a separate --fitted evaluation")
    if args.updates < 1 or not 0 < args.lr < float("inf"):
        parser.error("updates and learning rate must be positive")

    started = time.monotonic()
    torch.set_num_threads(4)
    source = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    identity = checkpoint_identity(args.checkpoint)
    actor_path = Path(source["actor"]["base"]["path"])
    encoder_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(encoder_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("the frozen actor or exact endpoint encoder changed")
    actor, _ = load_portfolio(actor_path, torch.device("cpu"))
    encoder = load_state_encoder(encoder_path)
    network = Hierarchy(actor.core.latent)
    network.load_state_dict(source["state"])
    network.eval().requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=False)
    heads = {"original": network.value}

    if args.fitted:
        fit_report = read_json(args.fitted / "report.json")
        if fit_report["checkpoint"] != identity:
            raise ValueError("the original checkpoint changed between selection and evaluation")
        test = read_split("test", args.test, source, fit_report["ranker"], network, actor, encoder)
        if set(test.seeds) & set(fit_report["train_seeds"] + fit_report["validation_seeds"]):
            raise ValueError("test maps must be disjoint from training and validation")
        actor_seeds = torch.load(actor_path, weights_only=True, map_location="cpu")
        for key_name in ("train_seeds", "validation_seeds"):
            if set(test.seeds) & set(actor_seeds.get(key_name, ())):
                raise ValueError("test maps overlap the actor's data")
        for name in ARMS:
            path = args.fitted / f"{name}.pt"
            if checkpoint_identity(path) != fit_report["runs"][name]["checkpoint"]:
                raise ValueError(f"{name} changed after validation selection")
            state = torch.load(path, weights_only=True, map_location="cpu")["state"]
            if any(not torch.equal(value, state[n]) for n, value in source["state"].items() if not n.startswith("value.")):
                raise ValueError(f"{name} changed weights outside the value head")
            head = copy.deepcopy(network.value)
            head.load_state_dict({n.removeprefix("value."): v for n, v in state.items() if n.startswith("value.")})
            heads[name] = head
        report = {"checkpoint": identity, "selected_arm": fit_report["selected_arm"], "test": audit(heads, test)}
    else:
        ranker = read_json(args.train[0] / "collection.json")["ranker"]
        train = read_split("train", args.train, source, ranker, network, actor, encoder)
        valid = read_split("validation", args.validation, source, ranker, network, actor, encoder)
        train_seeds = sorted(set(train.seeds) | set(source["train_seeds"]))
        valid_seeds = sorted(set(valid.seeds) | set(source["validation_seeds"]))
        if set(train_seeds) & set(valid_seeds):
            raise ValueError("training and validation must use disjoint maps")
        initial = report_scores(score(network.value, valid), valid)
        pairs = masks(train)
        if not initial["decisive_live_slates"] or not pairs["live"].any():
            raise ValueError("the fit needs live goal comparisons with unequal outcomes")
        runs = {}
        for name, mode in ARMS.items():
            head, step, history = fit(network.value, train, valid, pairs.get(mode), args.updates, args.lr,
                                      initial["regret"] + 0.02)
            heads[name] = head
            path = args.output / f"{name}.pt"
            save_checkpoint(path, source, head, network.forecast, train_seeds, valid_seeds)
            runs[name] = {"selected_update": step, "history": history, "checkpoint": checkpoint_identity(path)}
        validation = audit(heads, valid)
        winner = min(heads, key=lambda name: key(validation["exact"][name]))
        report = {"checkpoint": identity, "ranker": ranker, "settings": {"updates": args.updates, "lr": args.lr},
                  "train_seeds": train_seeds, "validation_seeds": valid_seeds, "selected_arm": winner,
                  "training_pair_counts": {name: int(mask.sum()) for name, mask in pairs.items()},
                  "runs": runs, "validation": validation}
    report["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", report)
    section = "test" if args.fitted else "validation"
    print({"selected_arm": report["selected_arm"], "exact": report[section]["exact"],
           "predicted": report[section]["predicted"]}, flush=True)


if __name__ == "__main__":
    main()
