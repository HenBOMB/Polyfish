"""Retrain fast dynamics through frozen readouts on exact move forks."""

import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path

import torch

from world_pilot_city_head import load_city_refinement
from world_pilot_fast_experiment import (
    ACTIONS, ARM, Panel, Readout, SpatialRoutes, evaluate, fit, load_checkpoint, load_fast,
    load_part, make_model, map_intervals, sampler, split_seeds, summarize,
)
from world_pilot_star_head import load_star_readout
from world_pilot_star_readout import directory_seeds


def mixed_batches(original_moves, moves, batch, *, rare_start=None):
    if rare_start is not None:
        rare = sampler(range(rare_start, moves), batch // 16, random.Random(65321))
        core = mixed_batches(original_moves, rare_start, batch - batch // 16)
        for typical, targeted in zip(core, rare):
            yield typical + targeted
        return
    original = sampler(range(original_moves), batch // 4, random.Random(32849))
    fresh = sampler(range(original_moves, moves), batch - batch // 4, random.Random(53841))
    for old, new in zip(original, fresh):
        yield old + new


def score_test(keys, rows, test, warm_rows, control_rows, *, preservation=False, city_preservation=False):
    codes = test.codes[:, 0].cpu().numpy()
    compared = map_intervals(keys, rows, test, control_rows, "control")
    report = {
        "summary": summarize(keys, rows, slice(None)),
        "by_action": {name: summarize(keys, rows, codes == i) for i, name in enumerate(ACTIONS)
                      if (codes == i).any()},
        "map_paired_95_forecast_minus_warm": map_intervals(keys, rows, test, warm_rows, "warm")["stars_mae"]["warm"],
        "map_paired_95_forecast_minus_control": compared["stars_mae"]["control"],
    }
    if preservation:
        report["field_delta_95_vs_control"] = {
            key: value["control"] for key, value in compared.items()
            if key.startswith(("resource_", "tech_"))}
    if city_preservation:
        report["city_delta_95_vs_control"] = {
            key: value["control"] for key, value in compared.items() if key.startswith("city_")}
    return report


def preservation_rank(forecast, reference):
    shortfall = sum(max(0, reference[f"{field}_correct"] - forecast[f"{field}_correct"])
                    for field in ("resource", "tech"))
    false_edits = forecast["resource_false_edits"] + forecast["tech_false_edits"]
    return -shortfall, -false_edits, -forecast["stars_mae"]


def city_site_rank(forecast, reference):
    floors = {"unit_change_f1": .003, "structure_change_f1": .02, "resource_change_f1": .02}
    shortfall = sum(max(0., reference[k] - delta - forecast[k]) / delta for k, delta in floors.items())
    shortfall += max(0., forecast["hp_changed_mae"] - reference["hp_changed_mae"] - .01) / .01
    return (forecast["city_correct"], -shortfall, -forecast["city_phantom_edits"],
            -forecast["city_false_edits"], forecast["structure_change_f1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--fresh-forks", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--representation", type=Path, required=True)
    parser.add_argument("--initial-fast", type=Path, required=True)
    parser.add_argument("--star-readout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=float, nargs="+", default=[.2, .6])
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--consume-ruins", action="store_true",
                             help="compare full engine labels against leaving ruin rewards unresolved")
    experiments.add_argument("--preserve-resource-tech", action="store_true",
                             help="compare preservation losses on resource and research predictions")
    experiments.add_argument("--defer-research-resources", action="store_true",
                             help="compare exact research labels with leaving newly revealed resources unresolved")
    experiments.add_argument("--city-refinement", type=Path,
                             help="compare city preservation weights through this frozen correction")
    parser.add_argument("--tough-city", action="store_true",
                        help="train with a margin on all unchanged city tiles and score raw forecasts")
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--city-frozen-report", type=Path,
                        help="match the selected frozen city run and tune the last spatial encoder block")
    parser.add_argument("--encoder-learning-rate", type=float, default=.00003)
    parser.add_argument("--city-site-weights", type=float, nargs="+",
                        help="fine-tune the spatial predictor using separate city-site preservation losses")
    parser.add_argument("--city-capture-weight", type=float, default=0.,
                        help="train candidate ownership at the source of both city and non-city captures")
    parser.add_argument("--city-rare-forks", type=Path,
                        help="sample extra targeted examples from this disjoint collector dataset")
    parser.add_argument("--field-weight", type=float, default=.6, help="weight of each extra preservation loss")
    parser.add_argument("--resource-recall-weights", type=float, nargs="+", default=[],
                        help="test preservation on all unchanged entries while upweighting real resource changes")
    parser.add_argument("--saved-control", type=Path, help="reuse a matched resource and tech control")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--updates", type=int, default=1800)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.updates, args.eval_every) < 1 or args.batch < 4:
        parser.error("update intervals must be positive and batch must be at least four")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be positive and finite")
    if args.tough_city and not args.city_refinement:
        parser.error("--tough-city requires --city-refinement")
    if args.city_frozen_report and not args.tough_city:
        parser.error("--city-frozen-report requires --tough-city")
    if args.city_site_weights:
        if not args.tough_city or args.city_frozen_report:
            parser.error("--city-site-weights requires --tough-city without --city-frozen-report")
        if any(not math.isfinite(w) or w <= 0 for w in args.city_site_weights) or (
                len(set(args.city_site_weights)) != len(args.city_site_weights)):
            parser.error("city-site weights must be distinct, positive, and finite")
    if not math.isfinite(args.city_capture_weight) or args.city_capture_weight < 0:
        parser.error("city capture weight must be finite and nonnegative")
    if (args.city_capture_weight or args.city_rare_forks) and not args.city_site_weights:
        parser.error("capture supervision and targeted forks require --city-site-weights")
    if args.city_rare_forks and args.batch < 16:
        parser.error("targeted forks require batch size at least 16")
    prior_city = None
    if args.city_frozen_report:
        if not math.isfinite(args.encoder_learning_rate) or not 0 < args.encoder_learning_rate < args.learning_rate:
            parser.error("encoder learning rate must be positive and below the fast learning rate")
        prior = json.loads(args.city_frozen_report.read_text())
        expected = {"raw_forecasts": True, "initial_fast": str(args.initial_fast),
                    "batch": args.batch, "updates": args.updates, "learning_rate": args.learning_rate,
                    "city_refinement_sha256": hashlib.sha256(args.city_refinement.read_bytes()).hexdigest(),
                    "star_readout_sha256": hashlib.sha256(args.star_readout.read_bytes()).hexdigest()}
        if any(prior.get(key) != value for key, value in expected.items()):
            parser.error("the chosen frozen city report must use matching training settings")
        prior_city = prior["arms"][prior["selected"]]
        if prior_city["city_preservation_margin"] is None:
            parser.error("the frozen city run must use the tougher loss")
    if any(not math.isfinite(w) or w <= 0 for w in args.weights) or len(set(args.weights)) != len(args.weights):
        parser.error("star loss weights must be positive, finite, and distinct")
    if not math.isfinite(args.field_weight) or args.field_weight <= 0:
        parser.error("field preservation weight must be positive and finite")
    if any(not math.isfinite(w) or w <= 0 for w in args.resource_recall_weights):
        parser.error("resource recall weights must be positive and finite")
    if len(set(args.resource_recall_weights)) != len(args.resource_recall_weights):
        parser.error("resource recall weights must be distinct")
    if (args.resource_recall_weights or args.saved_control) and not args.preserve_resource_tech:
        parser.error("resource recall weights and saved controls require --preserve-resource-tech")
    seeds = split_seeds(args.split)
    fresh_seeds = directory_seeds(args.fresh_forks)
    if not fresh_seeds or set(fresh_seeds) & set(itertools.chain.from_iterable(seeds.values())):
        raise ValueError("fresh maps must be nonempty and disjoint from the original split")
    rare_seeds = directory_seeds(args.city_rare_forks) if args.city_rare_forks else []
    if set(rare_seeds).intersection(itertools.chain(fresh_seeds, *seeds.values())):
        raise ValueError("targeted maps must be disjoint from the other data")
    rare_validation_seeds = rare_seeds[::8]
    rare_train_seeds = sorted(set(rare_seeds) - set(rare_validation_seeds))

    args.output.mkdir(parents=True, exist_ok=False)
    model, readout = make_model(ARM, "own").to(args.device).eval(), Readout().to(args.device).eval()
    routes = SpatialRoutes().to(args.device).eval()
    load_checkpoint(args.representation, model, readout, args.device)
    initial = load_fast(args.initial_fast, model, readout, routes, args.device,
                        allow_late_spatial=bool(args.city_site_weights))
    inherit_ruins = initial.get("ruin_consumption_only", False)
    cache_ruins = args.consume_ruins or inherit_ruins
    inherit_research = initial.get("research_resources_deferred", False)
    cache_research = args.defer_research_resources or inherit_research
    inherited_fields = (initial.get("resource_tech_preservation_weight", 0.),
                        initial.get("preserve_on_changed_moves", False),
                        initial.get("resource_recall_weight", 0.))
    args.known_tiles_only = initial.get("known_tiles_only", False)
    args.structure_preservation_weight = initial.get("structure_preservation_weight", 0)
    args.preservation_weight = initial.get("preservation_weight", 0)
    if not args.known_tiles_only or not args.structure_preservation_weight:
        raise ValueError("initial fast checkpoint must use the fog mask and structure preservation loss")
    args.structure_reference = None
    args.arm = initial["arm"]
    star = load_star_readout(args.star_readout, model.economy_decoder, args.device)
    if star.kind != "discrete":
        raise ValueError("this experiment requires the discrete star readout")
    star_before = {name: t.detach().cpu().clone() for name, t in star.state_dict().items()}
    city_refinement = load_city_refinement(args.city_refinement, args.device) if args.city_refinement else None
    city_weights = {"matched_control": 0., "city_0.3": .3, "city_1.0": 1.} if city_refinement is not None else {}
    site_weights = {}
    if args.tough_city:
        if args.city_site_weights:
            site_weights = {"matched_control": initial.get("city_site_weight", 0.),
                            **{f"site_{w}": w for w in args.city_site_weights}}
            city_weights = dict.fromkeys(site_weights, initial["city_preservation_weight"])
        elif prior_city:
            city_weights = dict.fromkeys(("matched_control", "late_spatial"), prior_city["city_preservation_weight"])
        else:
            city_weights = {"matched_control": initial["city_preservation_weight"], "city_0.3": .3,
                            "city_1.0": 1., "city_2.0": 2.}
    city_before = ({name: t.detach().cpu().clone() for name, t in city_refinement.state_dict().items()}
                   if city_refinement is not None else {})
    started = time.monotonic()

    roots = list(load_part(args.forks, seeds["train"]))
    original_maps = {root.seed for root in roots}
    original_moves = sum(len(root.codes) for root in roots)
    roots.extend(load_part(args.fresh_forks, fresh_seeds))
    rare_start = None
    if args.city_rare_forks:
        rare_start = sum(len(root.codes) for root in roots)
        roots.extend(load_part(args.city_rare_forks, rare_train_seeds))
        if rare_start == sum(len(root.codes) for root in roots):
            raise ValueError("targeted fork dataset contains zero moves")
    train = Panel(model, roots, args.device, paired=False, cache_ruins=cache_ruins, cache_research=cache_research,
                  keep_frames=bool(prior_city))
    del roots
    validation_roots = load_part(args.forks, seeds["validation"])
    if args.city_rare_forks:
        validation_roots = itertools.chain(validation_roots, load_part(args.city_rare_forks, rare_validation_seeds))
    validation = Panel(model, validation_roots, args.device,
                       paired=True, cache_ruins=cache_ruins and not args.tough_city,
                       cache_research=cache_research and not args.tough_city, keep_frames=bool(prior_city))
    if inherit_ruins and not args.consume_ruins:
        train.consume_ruins()
        if not args.tough_city:
            validation.consume_ruins()
    if inherit_research and not args.defer_research_resources:
        train.defer_research_resources()
        if not args.tough_city:
            validation.defer_research_resources()
    metadata = {"train": train.count(), "original_maps": len(original_maps), "original_moves": original_moves,
                "fresh_maps": len(fresh_seeds), "validation": validation.count(), "device": args.device,
                "batch": args.batch, "updates": args.updates, "cache_seconds": time.monotonic() - started,
                "learning_rate": args.learning_rate, "raw_forecasts": args.tough_city,
                "rare_forks": str(args.city_rare_forks) if args.city_rare_forks else None,
                "rare_training_moves": len(train.codes) - rare_start if rare_start is not None else 0,
                "rare_validation_map_seeds": rare_validation_seeds,
                "initial_fast": str(args.initial_fast), "star_readout": str(args.star_readout),
                "star_readout_sha256": hashlib.sha256(args.star_readout.read_bytes()).hexdigest(),
                "known_tiles_only": args.known_tiles_only,
                "structure_preservation_weight": args.structure_preservation_weight,
                "train_ruin_captures": int(train.ruin_mask.sum()),
                "validation_ruin_captures": int(validation.ruin_mask.sum()),
                "train_research_targets_with_reveals": len(train.research_targets[0]) if train.research_targets else 0}
    if city_refinement is not None:
        metadata["city_refinement"] = str(args.city_refinement)
        metadata["city_refinement_sha256"] = hashlib.sha256(args.city_refinement.read_bytes()).hexdigest()
    if prior_city:
        metadata["city_frozen_report"] = str(args.city_frozen_report)
        metadata["encoder_learning_rate"] = args.encoder_learning_rate
        if any(prior[key] != metadata[key] for key in ("train", "validation")):
            raise ValueError("the frozen comparison used different panels")
    print(json.dumps(metadata), flush=True)
    keys, warm_validation = evaluate(model, readout, routes, validation, star,
                                     deterministic_ruins=validation.consumption_targets,
                                     city_refinement=city_refinement)
    validation_reference = summarize(keys, warm_validation, slice(None))["forecast"]
    field_settings = {}
    rank_validation = None
    if args.consume_ruins:
        specs = [(f"{prefix}_{weight}", weight, consume) for prefix, consume in
                 (("full_rewards", False), ("consumption_only", True)) for weight in args.weights]
        selection_mask = ~validation.ruin_mask
    elif args.preserve_resource_tech:
        field_settings = {"matched_control": (0., False, 0.)}
        if args.resource_recall_weights:
            field_settings.update({f"resource_recall_{w}": (args.field_weight, True, w)
                                   for w in args.resource_recall_weights})
        else:
            field_settings.update({"stable_moves": (args.field_weight, False, 0.),
                                   "unchanged_entries": (args.field_weight, True, 0.)})
        specs = [(name, initial.get("star_loss_weight", 0.), inherit_ruins) for name in field_settings]
        selection_mask = slice(None)

        def rank_validation(forecast):
            return preservation_rank(forecast, validation_reference)
    elif args.defer_research_resources:
        specs = [(name, initial.get("star_loss_weight", 0.), inherit_ruins)
                 for name in ("matched_control", "deferred_research")]
        selection_mask = slice(None)
    elif city_weights:
        specs = [(name, initial.get("star_loss_weight", 0.), inherit_ruins) for name in city_weights]
        selection_mask = slice(None)

        def rank_validation(forecast):
            if site_weights:
                return city_site_rank(forecast, validation_reference)
            return forecast["city_correct"], -forecast["city_false_edits"], -forecast["stars_mae"]
    else:
        specs = [("matched_control", 0., inherit_ruins),
                 *((f"star_{w}", w, inherit_ruins) for w in args.weights)]
        selection_mask = slice(None)
    arms = {}
    for name, weight, consume in specs:
        if consume and not train.consumption_targets:
            train.consume_ruins()
            validation.consume_ruins()
        if name == "deferred_research":
            train.defer_research_resources()
            validation.defer_research_resources()
        config = copy.copy(args)
        config.output = args.output / name
        arm_model, arm_routes = copy.deepcopy(model), copy.deepcopy(routes)
        field_weight, include_changed, resource_recall = field_settings.get(name, inherited_fields)
        city_margin = 1. if args.tough_city and name != "matched_control" else None
        encoder_lr = args.encoder_learning_rate if name == "late_spatial" else None
        if prior_city:
            city_margin = prior_city["city_preservation_margin"]
        if site_weights:
            city_margin = initial["city_preservation_margin"]
        if name == "matched_control" and prior_city:
            path = Path(prior_city["checkpoint"])
        elif name == "matched_control" and args.saved_control:
            path = args.saved_control
        else:
            config.output.mkdir()
            path = config.output / "fast.pt"
            minibatches = mixed_batches(original_moves, len(train.codes), args.batch, rare_start=rare_start)
            spatial = {"fast_modules": ("fast_map",)} if site_weights else {}
            fit(config, arm_model, readout, arm_routes, train, validation,
                star_readout=star, star_weight=weight, minibatches=minibatches, selection_mask=selection_mask,
                field_preserve=field_weight, include_changed_moves=include_changed, rank_validation=rank_validation,
                resource_recall_weight=resource_recall, city_refinement=city_refinement,
                city_preserve=city_weights.get(name, 0.), city_margin=city_margin,
                learning_rate=args.learning_rate, encoder_learning_rate=encoder_lr,
                city_site_weight=site_weights.get(name, 0.),
                city_capture_weight=args.city_capture_weight if name != "matched_control" else 0., **spatial)
        checkpoint = load_fast(path, arm_model, readout, arm_routes, args.device, allow_late_spatial=encoder_lr is not None)
        if encoder_lr is not None:
            if not any(not torch.equal(before, after) for before, after in
                       zip(model.blocks[1].parameters(), arm_model.blocks[1].parameters(), strict=True)):
                raise ValueError("the selected checkpoint did not update the last spatial block")
        if name == "matched_control" and args.saved_control:
            settings = {"known_tiles_only": args.known_tiles_only, "ruin_consumption_only": consume,
                        "star_loss_weight": weight, "structure_preservation_weight": args.structure_preservation_weight,
                        "preservation_weight": args.preservation_weight, "resource_tech_preservation_weight": 0.}
            if any(checkpoint.get(setting) != value for setting, value in settings.items()):
                raise ValueError("saved control does not match the current settings")
        keys, validation_rows = evaluate(arm_model, readout, arm_routes, validation, star,
                                         deterministic_ruins=(args.preserve_resource_tech or bool(city_weights))
                                         and consume and not args.tough_city,
                                         city_refinement=city_refinement, reencode=encoder_lr is not None)
        arms[name] = {"weight": weight, "selected_updates": checkpoint["updates"], "consumption_only": consume,
                      "research_resources_deferred": checkpoint.get("research_resources_deferred", False),
                      "field_weight": field_weight, "preserve_on_changed_moves": include_changed,
                      "resource_recall_weight": resource_recall,
                      "city_preservation_weight": checkpoint.get("city_preservation_weight", 0.),
                      "city_preservation_margin": checkpoint.get("city_preservation_margin"),
                      "city_site_weight": checkpoint.get("city_site_weight", 0.),
                      "city_capture_weight": checkpoint.get("city_capture_weight", 0.),
                      "encoder_learning_rate": encoder_lr,
                      "validation": summarize(keys, validation_rows, slice(None)),
                      "validation_selection_mae": summarize(keys, validation_rows, selection_mask)["forecast"]["stars_mae"],
                      "checkpoint": str(path)}
        del arm_model, arm_routes, checkpoint
    candidates = [name for name, _, consume in specs if name != "matched_control" and (not args.consume_ruins or consume)]
    if rank_validation is None:
        winner = min(candidates, key=lambda name: arms[name]["validation_selection_mae"])
    else:
        winner = max(candidates, key=lambda name: rank_validation(arms[name]["validation"]["forecast"]))
    for name, current in star.state_dict().items():
        if not torch.equal(star_before[name], current.detach().cpu()):
            raise ValueError("the frozen star readout changed")
    if city_refinement is not None:
        for name, current in city_refinement.state_dict().items():
            if not torch.equal(city_before[name], current.detach().cpu()):
                raise ValueError("the frozen city correction changed")

    del train, validation
    test = Panel(model, load_part(args.forks, seeds["test"]), args.device, paired=True,
                 cache_ruins=cache_ruins and not args.tough_city,
                 cache_research=cache_research and not args.tough_city, keep_frames=bool(prior_city))
    if prior_city and prior["test_panel"] != test.count():
        raise ValueError("the frozen comparison used a different test panel")
    if cache_ruins and not args.tough_city:
        test.consume_ruins()
    if cache_research and not args.tough_city:
        test.defer_research_resources()
    apply_ruin_rule = inherit_ruins and not (args.consume_ruins or args.tough_city)
    if city_refinement is not None:
        keys, uncorrected = evaluate(model, readout, routes, test, star, deterministic_ruins=apply_ruin_rule)
        metadata["warm_test_uncorrected"] = summarize(keys, uncorrected, slice(None))
    keys, warm_rows = evaluate(model, readout, routes, test, star, deterministic_ruins=apply_ruin_rule,
                               city_refinement=city_refinement)
    test_rows = {}
    for name, row in arms.items():
        unfreeze = row["encoder_learning_rate"] is not None
        load_fast(row["checkpoint"], model, readout, routes, args.device, allow_late_spatial=unfreeze)
        _, test_rows[name] = evaluate(model, readout, routes, test, star, deterministic_ruins=apply_ruin_rule,
                                      city_refinement=city_refinement, reencode=unfreeze)
        if row["consumption_only"] and not (apply_ruin_rule or args.tough_city):
            _, safe = evaluate(model, readout, routes, test, star, deterministic_ruins=True)
            row["deterministic_ruins"] = summarize(keys, safe, test.ruin_mask)
    for name, row in arms.items():
        ref = f"full_rewards_{row['weight']}" if args.consume_ruins else "matched_control"
        control = test_rows[ref]
        row["test"] = score_test(keys, test_rows[name], test, warm_rows, control,
                                 preservation=args.preserve_resource_tech or args.defer_research_resources,
                                 city_preservation=bool(city_weights))
        if cache_research:
            row["test"]["non_research"] = summarize(keys, test_rows[name], ~test.research_mask)
        if args.consume_ruins:
            row["test"]["non_ruin"] = summarize(keys, test_rows[name], ~test.ruin_mask)
            row["test"]["learned_ruins"] = summarize(keys, test_rows[name], test.ruin_mask)
            row["test"]["non_ruin_star_mae_delta_95"] = map_intervals(
                keys, test_rows[name], test, control, "control", ~test.ruin_mask)["stars_mae"]["control"]
    report = {**metadata, "selected": winner, "test_panel": test.count(),
              "frozen_readouts_verified": True, "warm_validation": summarize(keys, warm_validation, slice(None)),
              "warm_test": summarize(keys, warm_rows, slice(None)),
              "warm_test_non_ruin": summarize(keys, warm_rows, ~test.ruin_mask) if args.consume_ruins else None,
              "test_ruin_captures": int(test.ruin_mask.sum()), "test_research_moves": int(test.research_mask.sum()),
              "test_research_targets_with_reveals": len(test.research_targets[0]) if test.research_targets else 0,
              "arms": arms,
              "seconds": time.monotonic() - started}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    result = arms[winner]["test"]
    fields = ("stars_mae", "stars_changed_mae", "stars_integer_accuracy", "unit_change_f1",
              "structure_correct", "structure_false_edits", "hp_changed_mae")
    if args.preserve_resource_tech:
        fields += ("resource_correct", "resource_false_edits", "resource_change_f1",
                   "tech_correct", "tech_false_edits", "tech_change_f1")
    if city_weights:
        fields += ("city_changed", "city_correct", "city_false_edits", "city_change_f1",
                   "city_phantom_edits", "city_premature_captures")
    summary = result["non_ruin"] if args.consume_ruins else result["summary"]
    interval = (result["non_ruin_star_mae_delta_95"] if args.consume_ruins
                else result["map_paired_95_forecast_minus_control"])
    print(json.dumps({"selected": winner, "test_panel": test.count(),
                      "metrics": {k: summary["forecast"][k] for k in fields},
                      "paired_95_vs_matched": interval}), flush=True)


if __name__ == "__main__":
    main()
