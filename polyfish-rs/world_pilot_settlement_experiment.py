"""Fit settlement ownership transitions and compare raw fast forecasts."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from world_pilot_bottom_up import load_part, split_seeds, weighted_mean
from world_pilot_city_head import CITY_FIELD, load_city_refinement
from world_pilot_fast_experiment import ARM, Panel, Readout, SpatialRoutes, evaluate, load_checkpoint
from world_pilot_fast_experiment import load_fast, predict, summarize
from world_pilot_fast_star import mixed_batches
from world_pilot_graph_input import make_model
from world_pilot_graph_train import checked_loss_value
from world_pilot_settlements import SettlementTransition, encode_settlements, settlement_mask
from world_pilot_star_head import load_star_readout
from world_pilot_star_readout import directory_seeds


def verify_layout(panel):
    starting = panel.before.at(panel.owners)
    visible = (starting.flags[:, 3] > .5) & (panel.after.flags[:, 3] > .5)
    changes = (settlement_mask(starting) != settlement_mask(panel.after)) & visible.flatten(1)
    if changes.any():
        raise ValueError("observed settlement locations changed across a move")


def train_on_batch(transition, model, routes, train, picks):
    owners = train.owners[picks]
    moves = train.codes[picks]
    before = train.before.at(owners)
    after = train.after.at(picks)
    with torch.no_grad():
        h = train.start[0][owners]
        future, _ = predict(model, routes, h, train.start[1][owners], moves)
        state = encode_settlements(before)
    forecast = transition(state, h, future, moves)
    known = state.at_sites(after.flags[:, 3]) > .5
    target = state.at_sites(after.categories[CITY_FIELD])
    changed = target != state.owner_logits.argmax(1)
    error = F.cross_entropy(forecast.owner_logits, target, reduction="none")
    return weighted_mean(error, changed & known) + .25 * weighted_mean(error, ~changed & known)


def score(model, readout, routes, panel, star, city, transition):
    kwargs = {"city_refinement": city}
    keys, base = evaluate(model, readout, routes, panel, star, **kwargs)
    _, improved = evaluate(model, readout, routes, panel, star, settlement_transition=transition, **kwargs)
    unchanged = [j for j, name in enumerate(keys) if not name.startswith("city_")]
    np.testing.assert_allclose(improved[0][:, unchanged], base[0][:, unchanged], rtol=1e-5, atol=1e-6)
    report = {"panel": panel.count(), "baseline": summarize(keys, base, slice(None)),
              "candidate": summarize(keys, improved, slice(None)), "non_city_forecasts_match": True}
    moves = panel.codes.cpu().numpy()
    park = (moves[:, 0] == 7) & (moves[:, 3] == 19)
    if park.any():
        report["park_build_only"] = {"moves": int(park.sum()), "baseline": summarize(keys, base, park),
                                     "candidate": summarize(keys, improved, park)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forks", "fresh-forks", "split", "representation", "initial-fast", "star-readout",
                 "city-refinement", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--external", type=Path, nargs="+", required=True)
    parser.add_argument("--updates", type=int, default=800)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=100)
    args = parser.parse_args()
    if min(args.updates, args.eval_every) < 1 or args.batch < 4:
        parser.error("update intervals must be positive and batch must be at least four")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(75109)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, readout = make_model(ARM, "own").to(device).eval(), Readout().to(device).eval()
    routes = SpatialRoutes().to(device).eval()
    load_checkpoint(args.representation, model, readout, device)
    load_fast(args.initial_fast, model, readout, routes, device, allow_late_spatial=True)
    model.requires_grad_(False)
    readout.requires_grad_(False)
    routes.requires_grad_(False)
    city = load_city_refinement(args.city_refinement, device)
    star = load_star_readout(args.star_readout, model.economy_decoder, device)
    transition = SettlementTransition().to(device)

    seeds = split_seeds(args.split)
    fresh = directory_seeds(args.fresh_forks)
    used = set(itertools.chain.from_iterable(seeds.values()))
    if not fresh or used.intersection(fresh):
        raise ValueError("fresh training and original maps must be disjoint")
    used.update(fresh)
    manifest = json.loads((Path(__file__).parent / "tests/fixtures/eval_seeds.json").read_text())["seeds"]
    arena = {entry["seed"] if isinstance(entry, dict) else entry for entry in manifest}
    used.update(arena)
    tests = [(args.forks, seeds["test"], "original")]
    for path in args.external:
        sample = directory_seeds(path)
        if not sample or used.intersection(sample):
            raise ValueError("external tests must be nonempty and map-disjoint")
        used.update(sample)
        tests.append((path, sample, path.name))

    started = time.monotonic()
    train_roots = list(load_part(args.forks, seeds["train"]))
    original_moves = sum(len(root.codes) for root in train_roots)
    train_roots.extend(load_part(args.fresh_forks, fresh))
    train = Panel(model, train_roots, device, paired=False)
    del train_roots
    validation = Panel(model, load_part(args.forks, seeds["validation"]), device, paired=True)
    verify_layout(train)
    verify_layout(validation)
    report = {"train_panel": train.count(), "validation_panel": validation.count(), "device": device,
              "raw_forecasts": True, "initial_fast": str(args.initial_fast), "history": []}
    print(json.dumps({**report, "prepare_seconds": time.monotonic() - started}), flush=True)

    optimizer = torch.optim.AdamW(transition.parameters(), lr=.001)
    steps = mixed_batches(original_moves, len(train.codes), args.batch)
    best = None
    checkpoint = args.output / "settlement_transition.pt"
    for step in range(1, args.updates + 1):
        picks = torch.tensor(next(steps), device=device)
        loss = train_on_batch(transition, model, routes, train, picks)
        value = checked_loss_value(loss, step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % args.eval_every and step != args.updates:
            continue
        keys, rows = evaluate(model, readout, routes, validation, star, settlement_transition=transition)
        scores = summarize(keys, rows, slice(None))["forecast"]
        rank = (scores["city_correct"], -scores["city_false_edits"])
        clock = {"update": step, "loss": value, "city_correct": scores["city_correct"],
                 "city_false_edits": scores["city_false_edits"], "seconds": time.monotonic() - started}
        report["history"].append(clock)
        print(json.dumps(clock), flush=True)
        if best is None or rank > best:
            best = rank
            torch.save({"schema": "polyfish-settlement-transition-v1", "state": transition.state_dict(),
                        "initial_fast": str(args.initial_fast), "update": step}, checkpoint)
    del train, validation
    chosen = torch.load(checkpoint, map_location=device, weights_only=True)
    transition.load_state_dict(chosen["state"])
    transition.eval()
    report["selected_update"] = chosen["update"]
    report["checkpoint"] = str(checkpoint)
    report["test"] = {}
    for path, sample, name in tests:
        panel = Panel(model, load_part(path, sample), device, paired=True)
        verify_layout(panel)
        scores = score(model, readout, routes, panel, star, city, transition)
        report["test"][name] = scores
        candidate = scores["candidate"]["forecast"]
        print(name, scores["panel"], {key: candidate[key] for key in (
            "city_changed", "city_correct", "city_false_edits", "city_phantom_edits", "city_change_f1")}, flush=True)
        del panel
    report["seconds"] = time.monotonic() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
