"""Test centered SIGReg while adapting exact endpoint embeddings and dynamics together."""

import copy
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_portfolio_commitments import FACT_SCALES
from run_portfolio_planner import checkpoint_identity, log_json
from train_live_portfolio_critic import compare, report_scores
from train_portfolio_latent_anticollapse import (
    Targets, assess, earlier_test_seeds, load_experiment, merge, parser_for_experiment,
)
from train_spatial_portfolio_endpoint import forecast_loss


class EndpointAdapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down = nn.Linear(width, 32)
        self.up = nn.Linear(32, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, exact):
        change = self.up(F.silu(self.down(exact))).tanh()
        return exact + 0.25 * (1 - exact.abs()) * change


@torch.no_grad()
def quality(adapter, dataset, critic, encoder):
    exact = adapter(dataset.exact)
    numeric = len(FACT_SCALES)
    facts = encoder.read_facts(exact)[..., :numeric]
    originals = dataset.exact.mean(1)
    adapted = exact.mean(1)
    old_effects = originals - originals.mean(1, keepdim=True)
    new_effects = adapted - adapted.mean(1, keepdim=True)
    live = dataset.live.all(1)
    spread = (new_effects[live].square().sum() / old_effects[live].square().sum()).sqrt()
    scores = critic(adapted).squeeze(-1).sigmoid()[:, None].expand_as(dataset.outcomes)
    return {"fact_mse": float(F.mse_loss(facts, dataset.facts)), "relative_exact_spread": float(spread),
            "exact_mean_rank": report_scores(scores, dataset)}, scores


def passes(metrics, initial):
    return (metrics["fact_mse"] <= 1.05 * initial["fact_mse"] and metrics["relative_exact_spread"] >= 0.90
            and metrics["exact_mean_rank"]["regret"] <= initial["exact_mean_rank"]["regret"] + 0.005)


def fit(name, initial, initial_adapter, train, valid, targets, critic, encoder, args):
    started = time.monotonic()
    model = copy.deepcopy(initial).requires_grad_(True)
    adapter = copy.deepcopy(initial_adapter).requires_grad_(True)
    optimizer = torch.optim.AdamW([{"params": model.parameters()},
                                   {"params": adapter.parameters(), "lr": args.lr / 3}], lr=args.lr)
    rng = torch.Generator().manual_seed(522)
    numeric = len(FACT_SCALES)
    mask = torch.ones(train.context.shape[:2], dtype=torch.bool)
    baseline, _ = quality(initial_adapter, valid, critic, encoder)
    history, best = [], None
    for update in range(args.steps + 1):
        if update % 40 == 0 or update == args.steps:
            forecast, _ = assess(model, train, valid, targets, critic, encoder)
            exact, _ = quality(adapter, valid, critic, encoder)
            usable = passes(exact, baseline)
            history.append({"update": update, "train_loss": float(loss.detach()) if update else None,
                            "forecast": forecast, "exact": exact, "preserved_exact": usable})
            key = forecast["rank"]["regret"], -forecast["geometry"]["r2_vs_zero"]
            if usable and (best is None or key < best[0]):
                best = (key, update, copy.deepcopy(model.state_dict()), copy.deepcopy(adapter.state_dict()))
        if update == args.steps:
            break
        roots = torch.randint(len(train.seeds), (64,), generator=rng)
        match = targets.matches[torch.randint(len(targets.matches), (32,), generator=rng)]
        original = train.exact[roots]
        encoded = adapter(original)
        forecast = model(train.context[roots], train.spatial[roots])
        dynamics = forecast_loss(forecast, critic, encoded, mask[roots], train.outcomes[roots].mean(1))
        reconstruction = F.mse_loss(encoder.read_facts(encoded)[..., :numeric], train.facts[roots])
        anchor = 2 * F.mse_loss(encoded, original) + 0.1 * F.mse_loss(critic(encoded), critic(original))
        loss = dynamics + 2 * reconstruction + anchor
        if name == "joint_centered_sigreg":
            predicted, actual = targets.paired_effects(model, train, match, targets.effect_projection, encode=adapter)
            loss = loss + 0.25 * (targets.sigreg(predicted) + targets.sigreg(actual))
        if not torch.isfinite(loss):
            raise ValueError(f"{name} loss became nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    path = args.output / f"{name}.pt"
    torch.save({"forecast": best[2], "adapter": best[3], "update": best[1]}, path)
    model.load_state_dict(best[2])
    adapter.load_state_dict(best[3])
    print({"arm": name, "update": best[1], "validation_regret": best[0][0], "validation_effect_r2": -best[0][1]},
          flush=True)
    return (model.requires_grad_(False), adapter.requires_grad_(False)), {
        "update": best[1], "checkpoint": checkpoint_identity(path), "history": history, "seconds": time.monotonic() - started,
    }


def main():
    parser = parser_for_experiment()
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    if not np.isfinite(args.lr) or args.lr <= 0 or args.steps <= 0:
        parser.error("training updates and learning rate must be positive")
    started = time.monotonic()
    torch.set_num_threads(4)
    snapshot, source, params, encoder, critic, initial, load = load_experiment(args.spatial_fit)
    train = merge(load("train", args.train), load("train", args.extra_train))
    valid = load("validation", args.validation)
    trained = set(train.seeds) | set(source["train_seeds"])
    validation = set(valid.seeds) | set(source["validation_seeds"])
    if trained & validation:
        raise ValueError("training and validation maps overlap")
    targets = Targets(train)
    torch.manual_seed(127)
    adapter = EndpointAdapter(train.exact.size(-1)).eval().requires_grad_(False)
    if not torch.equal(adapter(valid.exact), valid.exact):
        raise ValueError("the zero-initialized adapter changed exact embeddings")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"starting_checkpoint": checkpoint_identity(snapshot), "steps": args.steps,
              "train": {"roots": len(train.seeds), "maps": len(set(train.seeds)), "matched_pairs": len(targets.matches)},
              "training": {}}
    models = {"initial": (initial, adapter)}
    for arm in ("joint_anchored", "joint_centered_sigreg"):
        models[arm], report["training"][arm] = fit(arm, initial, adapter, train, valid, targets, critic, encoder, args)
    log_json(args.output / "locked_validation.json", report)

    used = trained | validation | earlier_test_seeds(args) | set(params["train_seeds"]) | set(params.get("validation_seeds", ()))
    test = load("test", args.test)
    if set(test.seeds) & used:
        raise ValueError("fresh test overlaps an earlier map pool")
    report["test"], values = {}, {}
    for arm, (model, endpoint_adapter) in models.items():
        forecast, values[arm] = assess(model, train, test, targets, critic, encoder)
        exact, _ = quality(endpoint_adapter, test, critic, encoder)
        report["test"][arm] = {"forecast": forecast, "exact": exact}
    report["paired"] = {f"{arm}_vs_{baseline}": compare(values[arm], values[baseline], test)
                        for arm, baseline in (("joint_anchored", "initial"), ("joint_centered_sigreg", "initial"),
                                              ("joint_centered_sigreg", "joint_anchored"))}
    report["seconds"] = time.monotonic() - started
    log_json(args.output / "report.json", report)
    print({name: row["forecast"]["rank"]["regret"] for name, row in report["test"].items()}, flush=True)


if __name__ == "__main__":
    main()
