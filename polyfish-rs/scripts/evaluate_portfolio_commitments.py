"""Compare exact multi-turn commitments and two endpoint representations."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

from run_portfolio_planner import checkpoint_identity, log_json
from world_pilot_common import mlp
from world_pilot_portfolio_model import TECHNOLOGY_COUNT
from world_pilot_portfolio_train import load_portfolio, unpack_frames


HORIZONS = (1, 3, 5)
FACT_SCALES = {
    "stars": 30, "income": 15, "cities": 6, "units": 12, "army": 40,
    "visible_enemy_cities": 6, "visible_enemy_units": 12, "visible_enemy_army": 40,
    "owned_tiles": 121, "known_tiles": 121, "capital_owned": 1, "capital_sieged": 1,
    "garrison_hp": 20, "nearest_enemy": 11, "nearest_support": 11,
}


def endpoint(branch, horizon):
    return branch["rounds"][min(horizon, len(branch["rounds"])) - 1]


def owned(branch, target, horizon):
    return target in endpoint(branch, horizon)["facts"]["tech"]


def paired_interval(records):
    by_seed = defaultdict(list)
    for seed, difference in records:
        by_seed[seed].append(difference)
    seeds = [mean(values) for values in by_seed.values()]
    rng = random.Random(37)
    samples = sorted(mean(rng.choices(seeds, k=len(seeds))) for _ in range(5000))
    return [samples[125], samples[4875]]


def opportunity_metrics(rows):
    by_keep = defaultdict(list)
    diffs = defaultdict(list)
    oracle = []
    decisive = 0
    for row in rows:
        branch = {(b["spec"]["target"], b["spec"]["keep"]): b for b in row["branches"]}
        baseline = branch[None, 0]
        best_short = max(b["value"] for (_, keep), b in branch.items() if keep <= 1)
        best_all = max(b["value"] for b in branch.values())
        oracle.append(best_all - best_short)
        decisive += len({b["value"] for b in branch.values()}) > 1
        for option in row["options"]:
            target = option["target"]
            for keep in (0, 1, 3, 5):
                chosen = baseline if not keep else branch[target, keep]
                by_keep[keep].append((target, chosen))
                if keep in (3, 5):
                    diffs[keep].append((row["seed"], chosen["value"] - branch[target, 1]["value"]))
    comparisons = {}
    for keep, pairs in by_keep.items():
        comparisons[keep] = {
            "targets": len(pairs),
            "acquired": {h: sum(owned(b, target, h) for target, b in pairs) for h in HORIZONS},
            "capital_sieged": {h: sum(endpoint(b, h)["facts"]["capital_sieged"] for _, b in pairs) for h in HORIZONS},
            "mean_income": {h: mean(endpoint(b, h)["facts"]["income"] for _, b in pairs) for h in HORIZONS},
            "mean_army_stars": {h: mean(endpoint(b, h)["facts"]["army"] for _, b in pairs) for h in HORIZONS},
            "game_score": mean(b["value"] for _, b in pairs),
            "results": Counter(b["value"] for _, b in pairs),
            "changes_vs_one_turn": Counter(delta for _, delta in diffs[keep]),
        }
        if keep in (3, 5):
            comparisons[keep].update(
                score_delta_vs_one_turn=mean(delta for _, delta in diffs[keep]),
                paired_interval=paired_interval(diffs[keep]),
            )
    return {"roots": len(rows), "decisive_roots": decisive, "oracle_delta": mean(oracle),
            "oracle_gains_roots": sum(x > 0 for x in oracle), "durations": comparisons}


def fact_vector(row):
    facts = row["facts"]
    tech = set(facts["tech"])
    return [facts[key] / denominator for key, denominator in FACT_SCALES.items()] + [
        float(i in tech) for i in range(TECHNOLOGY_COUNT)
    ]


@torch.no_grad()
def extract(model, rows, horizon):
    points = [endpoint(b, horizon) for row in rows for b in row["branches"]]
    packed = [point["packed"] for point in points]
    latents = torch.cat([
        model.core.encode_packed(unpack_frames(packed[i:i + 64], "cpu"))[1]
        for i in range(0, len(packed), 64)
    ])
    fact = torch.tensor([fact_vector(row) for row in points], dtype=torch.float32)
    terminal = torch.tensor([point["result"] if point["result"] is not None else -1 for point in points])
    target = torch.tensor([b["value"] for row in rows for b in row["branches"]], dtype=torch.float32)
    groups = []
    pairs = []
    offset = 0
    for row in rows:
        group = list(range(offset, offset + len(row["branches"])))
        pairs += [(i, j) for i in group for j in group if target[i] > target[j]
                  and terminal[i] < 0 and terminal[j] < 0]
        groups.append((row["seed"], group))
        offset += len(group)
    return latents, fact, terminal, target, groups, torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


class EndpointCritic(nn.Module):
    def __init__(self, width, embedding_width):
        super().__init__()
        self.encoder = nn.Sequential(mlp(width, max(64, embedding_width), embedding_width), nn.Tanh())
        self.value = mlp(embedding_width, 32, 1)
        self.readout = mlp(embedding_width, 64, len(FACT_SCALES) + TECHNOLOGY_COUNT)

    def forward(self, state):
        z = self.encoder(state)
        return self.value(z).squeeze(-1), self.readout(z)


@torch.no_grad()
def regret(critic, panel, arm):
    latent, fact, terminal, target, groups, _ = panel
    logits, decoded = critic(latent if arm == "current" else fact)
    scores = torch.where(terminal >= 0, terminal, logits.sigmoid())
    losses, baselines, selected, all_live = [], [], [], []
    for _, group in groups:
        pos = scores[group]
        chosen = target[group][torch.isclose(pos, pos.max())].mean().item()
        losses.append(target[group].max().item() - chosen)
        baselines.append(target[group[0]].item())
        selected.append(chosen)
        if (terminal[group] < 0).all():
            all_live.append(len(losses) - 1)
    physical = len(FACT_SCALES)
    error = (decoded[:, :physical] - fact[:, :physical]).abs().mean(dim=0)
    tech_guesses = decoded[:, physical:] > 0
    tech_known = fact[:, physical:].bool()
    common = (tech_guesses & tech_known).sum().item()
    return {"regrets": losses, "regret": mean(losses), "score": mean(selected),
            "all_live_roots": len(all_live),
            "all_live_regret": mean(losses[i] for i in all_live) if all_live else None,
            "all_live_score_delta": mean(selected[i] - baselines[i] for i in all_live) if all_live else None,
            "score_delta_interval": paired_interval([
                (seed, chosen - baseline)
                for (seed, _), chosen, baseline in zip(groups, selected, baselines, strict=True)
            ]),
            "baseline_score": mean(baselines),
            "fact_mae": {name: float(error[i]) * scale for i, (name, scale) in enumerate(FACT_SCALES.items())},
            "tech_precision": common / max(1, tech_guesses.sum().item()),
            "tech_recall": common / max(1, tech_known.sum().item())}


def train(arm, training, validation, steps, reconstruction_steps, embedding_width, seed):
    torch.manual_seed(seed)
    latent, fact, terminal, target, _, pairs = training
    features = latent if arm == "current" else fact
    critic = EndpointCritic(features.size(-1), embedding_width)
    optimizer = torch.optim.AdamW(critic.parameters(), lr=0.001)
    numeric = len(FACT_SCALES)
    frequency = fact[:, numeric:].mean(dim=0)
    weights = ((1 - frequency) / frequency.clamp_min(0.01)).clamp(1, 8)

    def reconstruction(readout):
        return (
            F.smooth_l1_loss(readout[:, :numeric], fact[:, :numeric])
            + F.binary_cross_entropy_with_logits(readout[:, numeric:], fact[:, numeric:], pos_weight=weights)
        )

    for _ in range(reconstruction_steps):
        _, readout = critic(features)
        optimizer.zero_grad(set_to_none=True)
        reconstruction(readout).backward()
        optimizer.step()

    optimizer = torch.optim.AdamW(critic.parameters(), lr=0.001)
    best_loss, best, best_step = float("inf"), None, None
    for step in range(1, steps + 1):
        logits, readout = critic(features)
        live = terminal < 0
        cost = F.binary_cross_entropy_with_logits(logits[live], target[live])
        if pairs.numel():
            good, bad = pairs.unbind(-1)
            cost = cost + F.softplus(logits[bad] - logits[good]).mean()
        cost = cost + 0.25 * reconstruction(readout)
        optimizer.zero_grad(set_to_none=True)
        cost.backward()
        optimizer.step()
        if step % 10 == 0:
            result = regret(critic, validation, arm)["regret"]
            if result < best_loss:
                best_loss = result
                best_step = step
                best = {k: v.detach().clone() for k, v in critic.state_dict().items()}
    critic.load_state_dict(best)
    return critic, best_step, best_loss


def load_panel(path):
    with gzip.open(path, "rt") as source:
        return [json.loads(row) for row in source]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--transfer-test", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--reconstruction-steps", type=int, default=150)
    parser.add_argument("--embedding-width", type=int, default=192)
    args = parser.parse_args()
    if args.steps < 10 or args.reconstruction_steps < 0:
        parser.error("at least ten ranking updates and a nonnegative reconstruction budget are required")
    if args.embedding_width < 1:
        parser.error("embedding width must be positive")
    torch.set_num_threads(4)
    primary = json.loads((args.data / "collection.json").read_text())
    base = primary["actor"]["base"]
    checkpoint = args.checkpoint or Path(base["path"])
    if checkpoint_identity(checkpoint)["sha256"] != base["sha256"]:
        raise ValueError("the current-embedding control needs the actor checkpoint used for collection")
    data = {split: load_panel(args.data / f"{split}.jsonl.gz") for split in ("train", "validation", "test")}
    if args.transfer_test:
        transfer_meta = json.loads((args.transfer_test.parent / "collection.json").read_text())
        if primary["opponent"] == transfer_meta["opponent"]:
            raise ValueError("the transfer panel must use a distinct reply policy")
        if primary["actor"] != transfer_meta["actor"]:
            raise ValueError("the transfer panel must match the frozen actor")
        shifted = load_panel(args.transfer_test)
        if [(r["id"], r["options"]) for r in shifted] != [(r["id"], r["options"]) for r in data["test"]]:
            raise ValueError("the transfer opponent did not use the same maps and funding targets")
        data["transfer_test"] = shifted
    model, _ = load_portfolio(checkpoint, torch.device("cpu"))
    report = {"opportunities": {split: opportunity_metrics(rows) for split, rows in data.items()}, "critics": {},
              "reconstruction_steps": args.reconstruction_steps, "ranking_steps": args.steps,
              "embedding_width": args.embedding_width}
    for horizon in HORIZONS:
        parts = [extract(model, data[name], horizon) for name in ("train", "validation", "test")]
        transfer = extract(model, data["transfer_test"], horizon) if args.transfer_test else None
        results = {}
        for name in ("current", "coarse"):
            critic, iteration, loss = train(
                name, *parts[:2], args.steps, args.reconstruction_steps, args.embedding_width, 3189
            )
            result = regret(critic, parts[2], name)
            results[name] = {**result, "validation_regret": loss, "selected_iteration": iteration}
            if transfer is not None:
                results[name]["transfer"] = regret(critic, transfer, name)
            torch.save({"state": critic.state_dict(), "arm": name, "horizon": horizon,
                        "fact_scales": FACT_SCALES, "input_width": critic.encoder[0][0].in_features,
                        "embedding_width": args.embedding_width},
                       args.output.with_name(f"{args.output.stem}_{horizon}_{name}.pt"))
        results["coarse_minus_current"] = paired_interval([
            (seed, coarse - current) for (seed, _), coarse, current in zip(
                parts[2][4], results["coarse"]["regrets"], results["current"]["regrets"], strict=True
            )
        ])
        report["critics"][horizon] = results
    log_json(args.output, report)


if __name__ == "__main__":
    main()
