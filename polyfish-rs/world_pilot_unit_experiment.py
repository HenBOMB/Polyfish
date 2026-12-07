"""Fit the unit transition and compare raw forecasts on the fixed move forks."""

import argparse
import copy
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from world_pilot_bottom_up import ARM, Root, batches, load_checkpoint, load_part, split_seeds
from world_pilot_fast_experiment import (ACTIONS, Panel, Readout, SpatialRoutes, collect_rows,
                                        decoded, load_fast, metrics, predict)
from world_pilot_graph_input import make_model
from world_pilot_graph_train import checked_loss_value
from world_pilot_settlements import SettlementTransition, encode_settlements
from world_pilot_star_head import load_star_readout
from world_pilot_star_readout import directory_seeds
from world_pilot_units import (ADVANCE, ATTACK, ATTACKER_LOST, DEFENDER_LOST, OWNER_FIELD, UNIT_FIELD,
                               UnitTransition, at_pair, attack_targets, eligible_attacks, encode_units,
                               forecast_attack_units, unit_context)


def attack_roots(path, seeds, *, paired):
    for root in load_part(path, seeds):
        if paired and len(root.codes) < 2:
            continue
        indices = [i for i, move in enumerate(root.codes) if move[0] == ATTACK]
        if indices:
            yield Root(root.seed, root.before, [root.codes[i] for i in indices], [root.after[i] for i in indices])


@torch.no_grad()
def attack_data(model, routes, panel, context):
    before = panel.before.at(panel.owners)
    eligible = eligible_attacks(before, panel.codes).nonzero().flatten()
    endpoints = panel.codes[eligible, 1:3]
    outcome, hp, supported = attack_targets(before.at(eligible), panel.after.at(eligible), endpoints)
    ids = eligible[supported]
    start = panel.start[0][panel.owners[ids]]
    forecast = []
    for rows in batches(ids, 128):
        owner = panel.owners[rows]
        h, _ = predict(model, routes, panel.start[0][owner], panel.start[1][owner], panel.codes[rows])
        forecast.append(h)
    inputs = (before.at(ids), context[panel.owners[ids]], start, torch.cat(forecast), panel.codes[ids, 1:3])
    return inputs, outcome[supported], hp[supported], len(eligible)


def forward(transition, inputs, rows):
    observed, context, start, future, endpoints = inputs
    before = observed.at(rows)
    return transition(encode_units(before), before.categories[0], context[rows], start[rows],
                      future[rows], endpoints[rows])


def fit(transition, model, routes, train, validation, args, starting_update):
    context = unit_context(train.start_frames, args.device)
    inputs, outcomes, hp, eligible = attack_data(model, routes, train, context)
    valid_context = unit_context(validation.start_frames, args.device)
    val_inputs, val_outcome, val_hp, val_eligible = attack_data(model, routes, validation, valid_context)
    print(json.dumps({"train_attacks": len(outcomes), "eligible": eligible,
                      "validation_attacks": len(val_outcome), "validation_eligible": val_eligible}), flush=True)
    val_rows = torch.arange(len(val_outcome), device=args.device)
    if args.hp_only:
        transition.requires_grad_(False)
        head = transition.resolve[-1].requires_grad_(True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=0.)
        fixed = {name: tensor.detach().cpu().clone() for name, tensor in transition.state_dict().items()}
    else:
        optimizer = torch.optim.AdamW(transition.parameters(), lr=args.learning_rate)
    generator = torch.Generator().manual_seed(48312)
    checkpoint = args.output / "unit_transition.pt"
    history = []
    best = None
    loss_window = []

    def select(additional_updates, mean_loss):
        nonlocal best
        update = starting_update + additional_updates
        with torch.no_grad():
            val_guess, val_health = forward(transition, val_inputs, val_rows)
            layout = (val_guess.argmax(1) == val_outcome).float().mean().item()
            survivors = val_hp > 0
            mae = (val_health.clamp(0, 1) - val_hp).abs()[survivors].mean().item()
        rank = (layout, -mae)
        record = {"update": update, "additional_updates": additional_updates, "loss": mean_loss,
                  "endpoint_accuracy": layout, "hp_mae": mae}
        history.append(record)
        print(json.dumps(record), flush=True)
        if best is None or rank > best:
            best = rank
            torch.save({"schema": "polyfish-unit-transition-v1", "update": update,
                        "initial_fast": str(args.initial_fast), "state": transition.state_dict()}, checkpoint)

    if args.initial_unit:
        select(0, None)
    for step in range(1, args.updates + 1):
        rows = torch.randint(len(outcomes), (args.batch,), generator=generator).to(args.device)
        outcome, health = forward(transition, inputs, rows)
        if args.hp_only:
            survive = hp[rows] > 0
            loss = F.smooth_l1_loss(health[survive], hp[rows][survive], beta=.05)
        else:
            damage_loss = F.smooth_l1_loss(health, hp[rows], beta=.05)
            loss = F.cross_entropy(outcome, outcomes[rows]) + 6 * damage_loss
        loss_window.append(checked_loss_value(loss, step))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.hp_only:
            # The first four output rows decide survival and advance.
            head.weight.grad[:4].zero_()
            head.bias.grad[:4].zero_()
        optimizer.step()
        if step % args.eval_every and step != args.updates:
            continue
        select(step, sum(loss_window) / len(loss_window))
        loss_window.clear()
    selected = torch.load(checkpoint, map_location=args.device, weights_only=True)
    transition.load_state_dict(selected["state"])
    if args.hp_only:
        head_prefix = f"resolve.{len(transition.resolve) - 1}."
        for name, tensor in transition.state_dict().items():
            saved = fixed[name]
            if name.startswith(head_prefix):
                tensor, saved = tensor[:4], saved[:4]
            if not torch.equal(tensor.detach().cpu(), saved):
                raise ValueError(f"HP-only continuation changed the frozen parameters in {name}")
    return {"train_attacks": len(outcomes), "train_eligible": eligible, "validation_attacks": len(val_outcome),
            "validation_eligible": val_eligible, "history": history, "selected_update": selected["update"],
            "checkpoint": str(checkpoint)}


def outcome_counts(before, successor, endpoints, outcome, expected_hp):
    atk = (outcome != ATTACKER_LOST)
    df = (outcome != ADVANCE) & (outcome != DEFENDER_LOST)
    advance = outcome == ADVANCE
    pred_kind, pred_owner = (at_pair(successor.categories[i].flatten(1), endpoints)
                             for i in (UNIT_FIELD, OWNER_FIELD))
    start_kind, start_owner = (at_pair(before.categories[i].flatten(1), endpoints)
                               for i in (UNIT_FIELD, OWNER_FIELD))
    same = (pred_kind == start_kind) & (pred_owner == start_owner)
    dest_is_attacker = (pred_kind[:, 1] == start_kind[:, 0]) & (pred_owner[:, 1] == start_owner[:, 0])
    predicted_advance = dest_is_attacker & ~same[:, 0]
    initial_hp = at_pair(before.hp.flatten(1), endpoints)
    endpoint_hp = at_pair(successor.hp.flatten(1), endpoints)
    predicted_hp = torch.stack((torch.where(advance, endpoint_hp[:, 1], endpoint_hp[:, 0]),
                                endpoint_hp[:, 1]), 1)
    survive = torch.stack((atk, df), 1)
    hp_change = survive & ((expected_hp - initial_hp).abs() > .002)
    empty = (pred_kind == 0) & (pred_owner == 0)
    source_correct = torch.where(atk & ~advance, same[:, 0], empty[:, 0])
    target_correct = torch.where(advance, dest_is_attacker, torch.where(df, same[:, 1], empty[:, 1]))
    values = {
        "attacker_survival_correct": (same[:, 0] | dest_is_attacker) == atk,
        "defender_survival_correct": same[:, 1] == df,
        "advance_correct": predicted_advance == advance,
        "advance_tp": predicted_advance & advance,
        "advance_actual": advance,
        "advance_predicted": predicted_advance,
        "endpoint_exact": source_correct & target_correct,
    }
    for i, label in enumerate(("attacker", "defender")):
        values[label + "_hp_changed"] = hp_change[:, i]
        values[label + "_hp_error"] = (predicted_hp[:, i] - expected_hp[:, i]).abs() * hp_change[:, i]
        values[label + "_surviving"] = survive[:, i]
        values[label + "_survivor_hp_error"] = (predicted_hp[:, i] - expected_hp[:, i]).abs() * survive[:, i]
    return {key: value.sum().item() for key, value in values.items()}


def combat_metrics(totals, rows):
    def ratio(a, b):
        return totals[a] / totals[b] if totals[b] else None
    return {
        **totals,
        "attacks": rows,
        "attacker_survival_accuracy": totals["attacker_survival_correct"] / rows,
        "defender_survival_accuracy": totals["defender_survival_correct"] / rows,
        "advance_accuracy": totals["advance_correct"] / rows,
        "advance_precision": ratio("advance_tp", "advance_predicted"),
        "advance_recall": ratio("advance_tp", "advance_actual"),
        "endpoint_accuracy": totals["endpoint_exact"] / rows,
        **{side + "_changed_hp_mae": ratio(side + "_hp_error", side + "_hp_changed")
           for side in ("attacker", "defender")},
        **{side + "_survivor_hp_mae": ratio(side + "_survivor_hp_error", side + "_surviving")
           for side in ("attacker", "defender")},
    }


def check_frozen_outputs(base, variant, unchanged):
    for field in ("flags", "economy", "tech"):
        torch.testing.assert_close(getattr(base, field), getattr(variant, field), rtol=0, atol=1e-6)
    for i, (a, b) in enumerate(zip(base.categories, variant.categories, strict=True)):
        if i in (UNIT_FIELD, OWNER_FIELD):
            a, b = a[unchanged], b[unchanged]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(base.hp[unchanged], variant.hp[unchanged], rtol=0, atol=1e-6)


@torch.no_grad()
def evaluate(model, routes, readout, star, settlements, transition, panel, context, *,
             starting_transition=None, verify_unit_layout=False):
    forecasts = {"baseline": [], "unit_tokens": []}
    if starting_transition is not None:
        forecasts["starting_tokens"] = []
    combat = {name: {} for name in forecasts}
    scored = applied = 0
    bystander_unit_edits = bystander_hp_edits = 0
    for rows in batches(torch.arange(len(panel.codes), device=panel.codes.device), 64):
        groups = panel.owners[rows]
        moves = panel.codes[rows]
        before, actual = panel.before.at(groups), panel.after.at(rows)
        h = panel.start[0][groups]
        future, z = predict(model, routes, h, panel.start[1][groups], moves)
        city_state = settlements(encode_settlements(before), h, future, moves)
        tokens = forecast_attack_units(transition, before, context[groups], h, future, moves)
        base = decoded(model, readout, future, z, star, settlements=city_state)
        variant = decoded(model, readout, future, z, star, settlements=city_state, units=tokens)
        eligible = eligible_attacks(before, moves)
        check_frozen_outputs(base, variant, ~eligible)
        predictions = {"baseline": base, "unit_tokens": variant}
        if starting_transition is not None:
            start_units = forecast_attack_units(starting_transition, before, context[groups], h, future, moves)
            reference = decoded(model, readout, future, z, star, settlements=city_state, units=start_units)
            check_frozen_outputs(base, reference, ~eligible)
            if verify_unit_layout:
                for field in (UNIT_FIELD, OWNER_FIELD):
                    torch.testing.assert_close(variant.categories[field], reference.categories[field], rtol=0, atol=0)
            predictions["starting_tokens"] = reference
        valid = torch.empty(0, dtype=torch.long, device=moves.device)
        if tokens is not None:
            applied += len(tokens.rows)
            attack_start, attack_end = before.at(tokens.rows), actual.at(tokens.rows)
            endpoints = moves[tokens.rows, 1:3]
            outcome, hp, supported = attack_targets(attack_start, attack_end, endpoints)
            bystanders = ((attack_start.flags[:, 3] > .5) & (attack_end.flags[:, 3] > .5)).flatten(1)
            bystanders.scatter_(1, endpoints, False)
            changed = ((attack_start.categories[UNIT_FIELD] != attack_end.categories[UNIT_FIELD])
                       | (attack_start.categories[OWNER_FIELD] != attack_end.categories[OWNER_FIELD]))
            bystander_unit_edits += int((bystanders & changed.flatten(1)).sum())
            bystander_hp_edits += int((bystanders & (~changed).flatten(1) & (attack_end.categories[UNIT_FIELD] != 0).flatten(1)
                                       & ((attack_start.hp - attack_end.hp).abs() > .002).flatten(1)).sum())
            valid = tokens.rows[supported]
            scored += len(valid)
        for name, result in predictions.items():
            keys, changes = collect_rows(before, actual, result, moves)
            known = (before.flags[:, 3] > .5) & (actual.flags[:, 3] > .5)
            same = (result.categories[UNIT_FIELD] == actual.categories[UNIT_FIELD])
            same &= result.categories[OWNER_FIELD] == actual.categories[OWNER_FIELD]
            layouts = (same | ~known).flatten(1).all(1).cpu().numpy()
            forecasts[name].append((changes, layouts))
            if len(valid):
                stats = outcome_counts(before.at(valid), result.at(valid), moves[valid, 1:3],
                                       outcome[supported], hp[supported])
                for key, value in stats.items():
                    combat[name][key] = combat[name].get(key, 0) + value
    codes = panel.codes[:, 0].cpu().numpy()
    output = {"panel": panel.count(), "eligible": applied, "supported": scored,
              "bystander_unit_edits": bystander_unit_edits, "bystander_hp_edits": bystander_hp_edits,
              "unchanged_fields_verified": True, "starting_unit_layout_verified": verify_unit_layout}
    for name, chunks in forecasts.items():
        counts, layouts = (np.concatenate(part) for part in zip(*chunks))

        def summarize(mask):
            selected = counts[mask]
            return {**metrics(keys, selected.sum(0), len(selected)), "unit_layout_exact": float(layouts[mask].mean())}

        output[name] = {"overall": summarize(slice(None)),
                        "by_action": {action: summarize(codes == code) for code, action in enumerate(ACTIONS)
                                      if (codes == code).any()},
                        "combat": combat_metrics(combat[name], scored) if scored else None}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forks", "fresh-forks", "split", "representation", "initial-fast", "star-readout",
                 "settlement-checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--external", type=Path, nargs="+", required=True)
    parser.add_argument("--updates", type=int, default=1800)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--initial-unit", type=Path, help="continue from an existing unit transition")
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--extra-training", type=Path, nargs="*", default=[])
    parser.add_argument("--hp-only", action="store_true", help="fit only the existing HP output rows")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.updates, args.eval_every, args.batch) < 1:
        parser.error("updates, evaluation interval, and batch must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")
    if args.hp_only and args.initial_unit is None:
        parser.error("--hp-only requires a trained --initial-unit")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(64912)
    started = time.monotonic()
    model, readout = make_model(ARM, "own").to(args.device).eval(), Readout().to(args.device).eval()
    routes = SpatialRoutes().to(args.device).eval()
    load_checkpoint(args.representation, model, readout, args.device)
    load_fast(args.initial_fast, model, readout, routes, args.device, allow_late_spatial=True)
    star = load_star_readout(args.star_readout, model.economy_decoder, args.device)
    settlements = SettlementTransition().to(args.device).eval()
    checkpoint = torch.load(args.settlement_checkpoint, map_location=args.device, weights_only=True)
    if checkpoint["initial_fast"] != str(args.initial_fast):
        raise ValueError("the settlement checkpoint was trained with a different fast predictor")
    settlements.load_state_dict(checkpoint["state"])
    frozen = (model, readout, routes, star, settlements)
    for module in frozen:
        module.requires_grad_(False)
    snapshot = [{k: v.detach().cpu().clone() for k, v in module.state_dict().items()} for module in frozen]
    transition = UnitTransition().to(args.device)
    starting_transition = None
    starting_update = 0
    if args.initial_unit:
        initial_unit = torch.load(args.initial_unit, map_location=args.device, weights_only=True)
        if (initial_unit.get("schema") != "polyfish-unit-transition-v1"
                or initial_unit.get("initial_fast", str(args.initial_fast)) != str(args.initial_fast)):
            raise ValueError("the unit checkpoint does not match the unit model and frozen predictor")
        transition.load_state_dict(initial_unit["state"])
        starting_update = initial_unit["update"]
        starting_transition = copy.deepcopy(transition).eval().requires_grad_(False)

    seeds = split_seeds(args.split)
    fresh = directory_seeds(args.fresh_forks)
    reserved = set(itertools.chain.from_iterable(seeds.values()))
    if not fresh or reserved.intersection(fresh):
        raise ValueError("fresh training maps must be disjoint")
    reserved.update(fresh)
    training = [attack_roots(args.forks, seeds["train"], paired=False),
                attack_roots(args.fresh_forks, fresh, paired=False)]
    for path in args.extra_training:
        additional = directory_seeds(path)
        if not additional or reserved.intersection(additional):
            raise ValueError("additional training maps must be disjoint")
        reserved.update(additional)
        training.append(attack_roots(path, additional, paired=False))
    panels = [(args.forks, seeds["test"], "original")]
    for path in args.external:
        external = directory_seeds(path)
        if not external or reserved.intersection(external):
            raise ValueError("external maps must be disjoint")
        panels.append((path, external, path.name))
        reserved.update(external)
    train = Panel(model, itertools.chain.from_iterable(training), args.device, paired=False, keep_frames=True)
    validation = Panel(model, attack_roots(args.forks, seeds["validation"], paired=True),
                       args.device, paired=False, keep_frames=True)
    report = {"initial_fast": str(args.initial_fast), "settlement_checkpoint": str(args.settlement_checkpoint),
              "device": args.device, "batch": args.batch, "prepare_seconds": time.monotonic() - started,
              "initial_unit": str(args.initial_unit) if args.initial_unit else None,
              "starting_update": starting_update, "learning_rate": args.learning_rate,
              "hp_only": args.hp_only,
              "extra_training": [str(path) for path in args.extra_training],
              "train_panel": train.count(), "validation_panel": validation.count()}
    report.update(fit(transition, model, routes, train, validation, args, starting_update))
    del train, validation
    report["test"] = {}
    for path, sample, name in panels:
        test = Panel(model, load_part(path, sample), args.device, paired=True, keep_frames=True)
        result = evaluate(model, routes, readout, star, settlements, transition.eval(),
                          test, unit_context(test.start_frames, args.device), starting_transition=starting_transition,
                          verify_unit_layout=args.hp_only)
        report["test"][name] = result
        prediction_names = ("baseline", "starting_tokens", "unit_tokens") if starting_transition is not None else ("baseline", "unit_tokens")
        print(name, json.dumps({k: result[k]["combat"] for k in prediction_names}), flush=True)
        del test
    for module, initial in zip(frozen, snapshot, strict=True):
        if any(not torch.equal(p.detach().cpu(), initial[name]) for name, p in module.state_dict().items()):
            raise ValueError("frozen checkpoint changed")
    report["frozen_checkpoint_verified"] = True
    report["seconds"] = time.monotonic() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
