"""Fit a city-loss probe and compare exact T+5 critics using archived fogged forks."""

import argparse
import copy
from dataclasses import replace
from pathlib import Path
from statistics import mean
import time

import torch
from torch import nn

from audit_exact_strategic_critic import SEEDS, STEPS, frozen_forecasts
from continue_strategic_forecast import combine
from distill_portfolio_value_gaps import regret
from evaluate_portfolio_commitments import paired_interval
from export_portfolio_latents import goal_name
from portfolio_hierarchy import HORIZON, goal_key
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from run_strategic_fresh_cycles import fresh_split
from strategic_portfolio_targets import NAMES, load_prepared_split
from strategic_site_features import (
    ARMY, EXPOSURE, PROBES, RISK, SITE, VALUE, clock, estimate, features, fit_probe, owned,
    summarize_sites, unit_table,
)
from sweep_strategic_decision_weights import read_checkpoint, training_data
from train_live_portfolio_critic import read_reply_rows
from train_portfolio_latent_anticollapse import pair_means, residual
from train_strategic_component_forecast import board_goal_only
from train_strategic_portfolio_forecast import WIDTH, pairs, train_critic
from world_pilot_common import mlp
from world_pilot_portfolio_train import unpack_frames


def shards(paths, data, manifest):
    offset = 0
    for folder, split in paths:
        archive = read_json(folder / "forks.json")
        if archive["checkpoint"] != manifest["hierarchy"]:
            raise ValueError("mismatched proposal checkpoint")
        for part in archive["shards"]:
            if part["split"] != split:
                continue
            rows = read_reply_rows(split, Path(part["labeled"]), manifest, manifest["ranker"], "strategist")
            branches = []
            for row in rows:
                lookup = {goal_key(branch["spec"]): branch for branch in row["branches"]}
                specs = row["proposal"]["goals"]
                picked = [lookup[goal_key(goal)] for goal in specs]
                if (row["id"] != data.ids[offset] or row["seed"] != data.seeds[offset]
                        or len(lookup) != len(row["branches"]) or len(set(map(goal_key, specs))) != 3
                        or [goal_name(b["spec"]) for b in picked] != data.goals[offset].tolist()
                        or [b["value"] for b in picked] != data.outcomes[offset, 0].tolist()):
                    raise ValueError(f"prepared fork mismatch at {row['id']}")
                for branch in picked:
                    rounds = branch["rounds"]
                    if (not 1 <= len(rounds) <= HORIZON or
                            (len(rounds) < HORIZON and rounds[-1]["result"] is None)):
                        raise ValueError("truncated fork")
                    branches.append(rounds)
                offset += 1
            yield rows, branches
    if offset != len(data.ids):
        raise ValueError("archive has missing turns")


def probe_observations(branches, table):
    # Two non-overlapping windows, ending early only at actual termination.
    windows = [rounds[t:t + 3] for rounds in branches for t in (0, 2) if t + 1 < len(rounds)]
    if not windows:
        return
    first = unpack_frames([w[0]["packed"] for w in windows], "cpu")
    cities = owned(first)
    _, sites = features(first, table)
    after_one = owned(unpack_frames([w[1]["packed"] for w in windows], "cpu"))
    after_two = owned(unpack_frames([w[-1]["packed"] for w in windows], "cpu"))
    yield sites[..., -len(RISK):][cities], (~(after_one & after_two))[cities].float()


def extract(data, paths, manifest, table, *, endpoints=True, probes=True):
    turns, armies, sites, observations = [], [], [], []
    for rows, branches in shards(paths, data, manifest):
        if probes:
            observations.extend(probe_observations(branches, table))
        if endpoints:
            turn = clock(unpack_frames([row["packed"] for row in rows], "cpu"))
            if turn.tolist() != [row["turn"] for row in rows]:
                raise ValueError("decision clock mismatch")
            turns.append(turn)
            army, tokens = features(unpack_frames([b[-1]["packed"] for b in branches], "cpu"), table)
            armies.append(army)
            sites.append(tokens)
    result = {}
    if probes:
        result["observations"] = tuple(torch.cat(parts) for parts in zip(*observations))
    if endpoints:
        result.update(turn=torch.cat(turns), army=torch.cat(armies), sites=torch.cat(sites))
    return result


def validate_probe(probes, observations):
    x, y = observations
    stats = {"city_windows": len(y), "losses": int(y.sum()), "brier": {}}
    for name, probe in probes.items():
        predicted = estimate(probe, x)
        stats["brier"][name] = float((predicted - y).square().mean())
    for label, mask in (("besieged", x[:, 1] > 0), ("nearby", (x[:, 1] == 0) & (x[:, 0] >= 0.25))):
        if mask.any():
            stats[label] = {"count": int(mask.sum()), "losses": int(y[mask].sum()),
                            "brier": {name: float((estimate(probe, x[mask]) - y[mask]).square().mean())
                                      for name, probe in probes.items()}}
    risk = estimate(probes["supported"], x)
    stats["risk_bands"] = []
    for low, high in ((0., .05), (.05, .25), (.25, .5), (.5, 1.01)):
        mask = (risk >= low) & (risk < high)
        if mask.any():
            stats["risk_bands"].append({"low": low, "count": int(mask.sum()),
                                        "predicted": float(risk[mask].mean()), "lost": float(y[mask].mean())})
    return stats


def relief_example(table, probe, enemy_tile=60, kind=10):
    from strategic_site_features import BOARD, MAP
    # Same city, adding one catapult three tiles away and two nearby riders.
    raw = torch.zeros((2, 70, BOARD))
    raw[:, 38] = 1.
    raw[:, 30:32, 60] = 1.
    for rows, tile, code, owner in ((slice(None), enemy_tile, kind, -1), (1, 57, 6, 1), (1, 62, 3, 1), (1, 82, 3, 1)):
        raw[rows, 25, tile] = owner
        raw[rows, 26, tile] = 1.
        raw[rows, 64:, tile] = (code >> torch.arange(6)) & 1
    _, sites = features(raw.reshape(2, MAP), table)
    return estimate(probe, sites[:, 60, -len(RISK):]).tolist()


def development(args):
    manifest, original = training_data(args.original / "prepared")
    valid = board_goal_only(load_prepared_split(args.original / "prepared", "validation", manifest))
    auxiliary = combine(*(fresh_split(args.cycles, n, "train", manifest) for n in (1, 2)))
    fit_maps = set(original.data.seeds) | set(valid.seeds)
    if set(original.data.seeds) & set(valid.seeds) or fit_maps & set(auxiliary.seeds):
        raise ValueError("probe, critic and validation maps must be disjoint")
    return manifest, original, valid, auxiliary


def prepare(args):
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest, original, valid, auxiliary = development(args)
    table = unit_table()
    paths = [(args.cycles / f"cycle_{n}/train", "train") for n in (1, 2)]
    x, y = extract(auxiliary, paths, manifest, table, endpoints=False)["observations"]
    probes = {name: fit_probe(x, y, width) for name, width in PROBES.items()}
    train_data = extract(original.data, [(args.original, "train")], manifest, table, probes=False)
    val_data = extract(valid, [(args.original, "validation")], manifest, table)
    report = {"train_observations": len(y), "train_losses": int(y.sum()),
              "validation": validate_probe(probes, val_data["observations"]),
              "example": relief_example(table, probes["supported"]),
              "probe_train_bce": {name: probe["train_bce"] for name, probe in probes.items()},
              "ids": [original.data.ids, valid.ids, auxiliary.ids], "seconds": time.monotonic() - started}
    torch.save({"table": table, "probes": probes, "train": train_data, "validation": val_data},
               args.output / "development.pt")
    log_json(args.output / "probe.json", report)
    print({k: v for k, v in report.items() if k != "ids"}, flush=True)


TURN = ("decision_turn",)
ARMS = {"control": (), "turn": TURN, "army": TURN + ARMY, "cities": TURN + VALUE + EXPOSURE,
        "value": TURN + ARMY + VALUE, "risk": TURN + ARMY + VALUE + EXPOSURE,
        "hybrid": TURN + ARMY + VALUE + EXPOSURE}


class SiteCritic(nn.Module):
    """Every arm starts with identical scores from the original 38 inputs."""
    def __init__(self, arm):
        super().__init__()
        self.base = mlp(WIDTH, 32, 1)
        self.count = len(ARMS[arm])
        self.site = nn.Linear(len(SITE) + 1, 8) if arm == "hybrid" else None
        if self.count:
            self.extra = nn.Linear(self.count + (8 if self.site else 0), 32, bias=False)
            nn.init.zeros_(self.extra.weight)

    def forward(self, x):
        h = self.base[0](x[..., :WIDTH])
        if self.count:
            extra = x[..., WIDTH:WIDTH + self.count]
            if self.site is not None:
                tokens = x[..., WIDTH + self.count:].unflatten(-1, (-1, len(SITE) + 1))
                mask = tokens[..., :3].sum(-1, keepdim=True) > 0
                pooled = (self.site(tokens).tanh() * mask).sum(-2)
                extra = torch.cat((extra, pooled), -1)
            h = h + self.extra(extra)
        return self.base[2](h.relu())


def prepare_features(extra, probe, norm=None):
    sites = extra["sites"]
    value, risk, prob = summarize_sites(sites, probe)
    turn = extra["turn"].repeat_interleave(3)[:, None]
    named = torch.cat((turn, extra["army"], value, risk), -1)
    present = sites[..., :3].sum(-1) > 0
    tokens = torch.cat((sites, prob[..., None]), dim=-1)[present]
    if norm is None:
        norm = (named.mean(0), named.std(0).clamp_min(.01), tokens.std(0).clamp_min(.2))
    center, scale, site_scale = norm
    grouped = torch.nn.utils.rnn.pad_sequence((tokens / site_scale).split(present.sum(1).tolist()), batch_first=True)
    columns = dict(zip(ARMS["risk"], ((named - center) / scale).split(1, dim=1), strict=True))
    return (columns, grouped.flatten(1)), norm


def augment(data, ref, extras, arm, replies=None):
    base = (data.replies if replies is None else replies) / ref.scale
    if arm == "control":
        return replace(data, replies=base)
    if replies is not None and arm != "turn":
        raise ValueError("only the decision turn is known alongside a frozen forecast")
    columns, tokens = extras
    inputs = [columns[key] for key in ARMS[arm]]
    if arm == "hybrid":
        inputs.append(tokens)
    side = torch.cat(inputs, dim=1).reshape(*base.shape[:-1], -1)
    return replace(data, replies=torch.cat((base, side), dim=-1))


@torch.no_grad()
def compare_arms(models, test, original, features_test, forecasts=None):
    results, costs, choices = {}, {}, {}
    targets = test.outcomes[:, 0]
    live = test.live[:, 0].all(-1) & (targets.amax(1) != targets.amin(1))
    for arm, variants in models.items():
        if forecasts is not None and arm not in ("control", "turn"):
            continue
        batches = [augment(test, original.ref, features_test, arm, x).replies for x in forecasts or [None]]
        scores = [model(batch)[:, 0, :, 0] for model in variants for batch in batches]
        costs[arm] = torch.stack([regret(row, targets) for row in scores])
        choices[arm] = torch.stack([row.argmax(1) for row in scores])
        results[arm] = {"regret": float(costs[arm].mean()), "per_run": costs[arm].mean(1).tolist(),
                        "live_regret": float(costs[arm][:, live].mean())}
    contrasts = [(arm, "control") for arm in costs if arm != "control"]
    if forecasts is None:
        contrasts.extend([("army", "turn"), ("cities", "turn"), ("value", "army"),
                          ("risk", "value"), ("hybrid", "risk")])
    for arm, reference in contrasts:
        delta = costs[arm] - costs[reference]
        results[f"{arm}_vs_{reference}"] = {
            "delta": float(delta.mean()),
            "map_paired_95_interval": paired_interval(list(zip(test.seeds, delta.mean(0).tolist(), strict=True))),
            "changed": int((choices[arm] != choices[reference]).sum()), "decisions": delta.numel(),
            "improved": int((delta < 0).sum()), "worsened": int((delta > 0).sum()),
        }
    return results


def fit(args):
    started = time.monotonic()
    output = args.output
    if (output / "locked_validation.json").exists():
        raise ValueError("this comparison is locked")
    manifest, original, valid, auxiliary = development(args)
    saved = torch.load(output / "development.pt", map_location="cpu", weights_only=True)
    if read_json(output / "probe.json")["ids"] != [original.data.ids, valid.ids, auxiliary.ids]:
        raise ValueError("development IDs changed")
    table, probes = saved["table"], saved["probes"]
    supported = probes["supported"]
    train_features, norm = prepare_features(saved["train"], supported)
    valid_features, _ = prepare_features(saved["validation"], supported, norm)
    models, fits = {}, {}
    for arm in ARMS:
        train = augment(original.data, original.ref, train_features, arm)
        validation = augment(valid, original.ref, valid_features, arm)
        models[arm], fits[arm] = [], []
        for seed in SEEDS:
            model, step, history = train_critic(train, validation, replace(original.ref, scale=1.),
                                               STEPS, seed=seed, model_factory=lambda: SiteCritic(arm))
            path = output / f"{arm}_{seed}.pt"
            torch.save({"model": model.state_dict(), "arm": arm, "fields": NAMES + ARMS[arm],
                        "scale": original.ref.scale, "norm": norm, "probe": supported, "unit_table": table,
                        "site_fields": (*SITE, "risk"), "step": step, "seed": seed}, path)
            models[arm].append(model)
            best = next(row["validation"] for row in history if row["update"] == step)
            fits[arm].append({"seed": seed, "step": step, "history": history,
                              "validation": best, "checkpoint": checkpoint_identity(path)})
        print(arm, [(row["step"], row["validation"]["regret"]) for row in fits[arm]], flush=True)

    selected = min(ARMS, key=lambda arm: tuple(mean(row["validation"][key] for row in fits[arm])
                                              for key in ("regret", "expected_regret")))
    locked = read_json(args.cycles / "locked_cycles.json")
    if checkpoint_identity(args.original / "prepared/prepared.json") != locked["original_corpus"]:
        raise ValueError("forecast training corpus changed")
    report = {"fits": fits, "selected": selected, "archived_test": True, "training": len(train.ids),
              "cycles": checkpoint_identity(args.cycles / "locked_cycles.json"),
              "validation": len(valid.ids), "probe_validation": validate_probe(probes, saved["validation"]["observations"]),
              "examples": {name: relief_example(table, supported, tile, kind) for name, tile, kind in
                           (("giant_on_city", 60, 10), ("giant_adjacent", 61, 10), ("warrior_on_city", 60, 2))}}
    log_json(output / "locked_validation.json", report)
    test = combine(*(fresh_split(args.cycles, n, "test", manifest) for n in (1, 2)))
    if set(test.seeds) & (set(auxiliary.seeds) | set(original.data.seeds) | set(valid.seeds)):
        raise ValueError("audit maps overlap training or validation")
    paths = [(args.cycles / f"cycle_{n}/test", "test") for n in (1, 2)]
    extra = extract(test, paths, manifest, table)
    test_features, _ = prepare_features(extra, supported, norm)
    exact = compare_arms(models, test, original, test_features)
    forecasts = list(frozen_forecasts(test, original, locked))
    predicted = compare_arms(models, test, original, test_features, forecasts)
    report.update(starts=len(test.ids), maps=len(set(test.seeds)), exact=exact, predicted=predicted,
                  probe_test=validate_probe(probes, extra["observations"]), seconds=time.monotonic() - started)
    log_json(output / "report.json", report)
    print({key: value for key, value in report.items() if key != "fits"}, flush=True)


def army_inputs(data, paths, manifest, table, ref):
    facts = []
    for rows, _ in shards(paths, data, manifest):
        packed = unpack_frames([row["packed"] for row in rows], "cpu")
        start_army, _ = features(packed, table)
        facts.append(torch.cat((clock(packed)[:, None], start_army), dim=1))
    start = torch.cat(facts)
    shared = torch.cat((data.start / ref.scale, data.opportunities / 5, start / 10), dim=1)
    inputs = torch.cat((data.contexts, shared[:, None].expand(-1, 3, -1)), -1)
    return inputs, start


def fit_army(x, y, vx, vy, seed):
    torch.manual_seed(seed)
    model = mlp(x.size(-1), 64, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scale = y.flatten(0, 1).std(0).clamp_min(1.)
    best, history = None, []
    for step in range(STEPS + 1):
        loss = (model(x) - y / scale).square().mean()
        if step % 20 == 0:
            with torch.no_grad():
                error = float((model(vx).clamp_min(0) - vy / scale).square().mean())
            history.append({"step": step, "train": float(loss.detach()), "validation": error})
            if best is None or error < best[0]:
                best = error, step, copy.deepcopy(model.state_dict())
        if step < STEPS:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.load_state_dict(best[2])
    return model.requires_grad_(False), scale, best[1], history


def army_transfer(args):
    started = time.monotonic()
    output = args.output
    if (output / "army_lock.json").exists():
        raise ValueError("military forecast already locked")
    manifest, original, valid, auxiliary = development(args)
    saved = torch.load(output / "development.pt", map_location="cpu", weights_only=True)
    if read_json(output / "probe.json")["ids"] != [original.data.ids, valid.ids, auxiliary.ids]:
        raise ValueError("development IDs changed")
    table = saved["table"]
    x, _ = army_inputs(original.data, [(args.original, "train")], manifest, table, original.ref)
    vx, _ = army_inputs(valid, [(args.original, "validation")], manifest, table, original.ref)
    y, vy = [saved[key]["army"][:, :2].reshape(-1, 3, 2) for key in ("train", "validation")]
    locked = read_json(args.cycles / "locked_cycles.json")
    previous = read_json(output / "locked_validation.json")
    if "cycles" in previous and checkpoint_identity(args.cycles / "locked_cycles.json") != previous["cycles"]:
        raise ValueError("frozen forecast lock changed")
    if checkpoint_identity(args.original / "prepared/prepared.json") != locked["original_corpus"]:
        raise ValueError("forecast training corpus changed")
    norm = None
    critics, heads, runs = {}, [], []
    for arm in ("control", "turn", "army"):
        critics[arm] = []
        for fit_record in previous["fits"][arm]:
            checkpoint = read_checkpoint(fit_record["checkpoint"])
            model = SiteCritic(arm)
            model.load_state_dict(checkpoint["model"])
            critics[arm].append(model.eval().requires_grad_(False))
            if norm is None:
                norm = checkpoint["norm"]
            elif any(not torch.equal(a, b) for a, b in zip(norm, checkpoint["norm"], strict=True)):
                raise ValueError("critic normalizations differ")
    for run in locked["arms"]["cycle2_cumulative"]["runs"]:
        seed = run["seed"]
        model, scale, step, history = fit_army(x, y, vx, vy, seed)
        path = output / f"military_forecast_{seed}.pt"
        torch.save({"model": model.state_dict(), "step": step, "scale": scale, "seed": seed}, path)
        heads.append((model, scale))
        runs.append({"seed": seed, "step": step, "history": history, "checkpoint": checkpoint_identity(path)})
    report = {"exploratory": True, "runs": runs, "critics": checkpoint_identity(output / "locked_validation.json"),
              "cycles": checkpoint_identity(args.cycles / "locked_cycles.json")}
    log_json(output / "army_lock.json", report)
    test = combine(*(fresh_split(args.cycles, n, "test", manifest) for n in (1, 2)))
    if set(test.seeds) & set(auxiliary.seeds + original.data.seeds + valid.seeds):
        raise ValueError("military transfer maps overlap development")
    paths = [(args.cycles / f"cycle_{n}/test", "test") for n in (1, 2)]
    tx, start = army_inputs(test, paths, manifest, table, original.ref)
    forecasts = list(frozen_forecasts(test, original, locked))
    estimates, decisions = [], {arm: [] for arm in critics}
    center, std, _ = norm
    for (head, scale), forecast in zip(heads, forecasts, strict=True):
        strength = head(tx).clamp_min(0) * scale
        estimates.append(strength)
        margin = strength[..., :1] - strength[..., 1:]
        current = start[:, None, :1].expand(-1, 3, -1)
        extra = (torch.cat((current, strength, margin), -1) - center[:4]) / std[:4]
        for arm, variants in critics.items():
            inputs = torch.cat((forecast[:, 0] / original.ref.scale, extra[..., :len(ARMS[arm])]), dim=-1)
            decisions[arm].extend(model(inputs).squeeze(-1) for model in variants)
    targets = test.outcomes[:, 0]
    costs = {name: torch.stack([regret(row, targets) for row in scores]) for name, scores in decisions.items()}
    delta = (costs["army"] - costs["turn"]).mean(0)
    actual = extract(test, paths, manifest, table, probes=False)["army"][:, :2].reshape(-1, 3, 2)
    prediction = torch.stack(estimates)
    true_delta = actual - actual.mean(1, keepdim=True)
    pred_delta = prediction - prediction.mean(2, keepdim=True)
    report.update(regret={key: float(cost.mean()) for key, cost in costs.items()},
                  vs_turn=float(delta.mean()), paired_95=paired_interval(list(zip(test.seeds, delta.tolist(), strict=True))),
                  forecast_mae=(prediction - actual).abs().mean((0, 1, 2)).tolist(),
                  persistence_mae=(start[:, None, 1:3] - actual).abs().mean((0, 1)).tolist(),
                  goal_effect_r2=(1 - (pred_delta - true_delta).square().mean((0, 1, 2))
                                  / true_delta.square().mean((0, 1))).tolist(), seconds=time.monotonic() - started)
    log_json(output / "army_transfer.json", report)
    print({name: value for name, value in report.items() if name != "runs"}, flush=True)


@torch.no_grad()
def verify(args):
    """Check board-dependent effects and cluster repeated city snapshots by map."""
    torch.set_num_threads(2)
    manifest, original, _, _ = development(args)
    saved = torch.load(args.output / "development.pt", map_location="cpu", weights_only=True)
    table, probes = saved["table"], saved["probes"]
    test = combine(*(fresh_split(args.cycles, n, "test", manifest) for n in (1, 2)))
    paths = [(args.cycles / f"cycle_{n}/test", "test") for n in (1, 2)]
    tx, _ = army_inputs(test, paths, manifest, table, original.ref)
    exact, error = [], {}
    for rows, branches in shards(paths, test, manifest):
        packed = unpack_frames([b[-1]["packed"] for b in branches], "cpu")
        exact.append(features(packed, table)[0][:, :2])
        for i, row in enumerate(rows):
            for x, y in probe_observations(branches[3*i:3*i+3], table):
                losses = [(estimate(probe, x) - y).square().sum() for probe in probes.values()]
                totals = error.setdefault(row["seed"], torch.zeros(4, dtype=torch.float64))
                totals += torch.tensor([len(y), *losses])
    values = torch.stack(list(error.values()))
    batch = torch.randint(len(values), (5000, len(values)), generator=torch.Generator().manual_seed(37))
    draw = values[batch].sum(1)
    intervals = {}
    for i, key in enumerate(("distance", "pressure"), start=1):
        change = (draw[:, 3] - draw[:, i]) / draw[:, 0]
        intervals[key] = torch.quantile(change, change.new_tensor([.025, .975])).tolist()
    train_pair, test_pair = pairs(original.data), pairs(test)
    prior = pair_means(train_pair.difference(saved["train"]["army"][:, :2].reshape(-1, 3, 2)), train_pair)
    known = torch.tensor([name in prior for name in test_pair.names]).reshape_as(test_pair.live)
    mask = test_pair.live & known
    truth = test_pair.difference(torch.cat(exact).reshape(-1, 3, 2))
    errors = []
    for run in read_json(args.output / "army_lock.json")["runs"]:
        head = mlp(tx.size(-1), 64, 2)
        state = read_checkpoint(run["checkpoint"])
        head.load_state_dict(state["model"])
        guesses = test_pair.difference(head(tx).clamp_min(0) * state["scale"])
        errors.append((guesses - truth)[mask].square().sum(0))
    mse = torch.stack(errors).mean(0)
    result = {"map_count": len(error), "city_windows": int(values[:, 0].sum()),
              "brier": (values[:, 1:].sum(0) / values[:, 0].sum()).tolist(),
              "supported_minus_control_map_paired_95": intervals, "live_goal_pairs": int(mask.sum()),
              "vs_zero": (1 - mse / truth[mask].square().sum(0)).tolist(),
              "vs_goal_pair_average": (1 - mse / residual(truth, test_pair, prior)[mask].square().sum(0)).tolist()}
    log_json(args.output / "verification.json", result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "army", "verify"))
    for name in ("original", "cycles", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    torch.set_num_threads(4)
    {"prepare": prepare, "fit": fit, "army": army_transfer, "verify": verify}[args.stage](args)


if __name__ == "__main__":
    main()
