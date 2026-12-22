"""Compare follow-up EndTurn treatments with the same frozen latent actor."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from run_action_sequence_experiment import (
    BASELINE, DIAG, ENGINE_DIR, EXPERIMENT, MODEL_ENV, ac_power, clean_env,
    compare_fixed_batches, identity, mac_hardware, read_json, run_arena_process, write_json,
)
from world_pilot_latent_arena import (
    DEFER_END_TURN_ENV, END_TURN_SLOT_COUNTS, MASK_END_TURN_ENV, end_turn_summary,
)
from world_pilot_sequence_metrics import GOAL_NAMES, goal_panels, paired_arenas, paired_audit, paired_rate


ARMS = ("A1", "B", "defer", "mask")
GENERATOR = EXPERIMENT / "trained/adapted_b/snapshots/step_01500/generator.safetensors"
AUTOREGRESSIVE = EXPERIMENT / "trained/supervised_a1/proposals.safetensors"
PROPOSAL = DIAG / "latent_actor_search_20261207/learned_proposals/proposals.safetensors"
PARTS = ("exact", "balanced", "arena")


def verify_drafts(control, deferred):
    max_value_error = 0.
    paths = 0
    for before, after in zip(control["rows"], deferred["rows"], strict=True):
        keys = ("id", "seed", "turn", "seat", "goal")
        if any(before[key] != after[key] for key in keys):
            raise ValueError("execution-only arm changed the audited board or goal")
        for old, new in zip(before["paths"], after["paths"], strict=True):
            keys = ("root_index", "moves", "progress", "legal_prefix", "end_progress", "fulfilled")
            if any(old[key] != new[key] for key in keys):
                raise ValueError("execution-only arm changed a draft or pre-execution selection")
            max_value_error = max(max_value_error, abs(old["value"] - new["value"]))
            paths += 1
    if max_value_error > 1e-6:
        raise ValueError("execution-only arm changed a latent endpoint score")
    return {"matched_roots": len(control["rows"]), "matched_drafts": paths,
            "max_endpoint_value_difference": max_value_error}


def played_rates(rows):
    achieved, offered, actions, replans = (defaultdict(Counter) for _ in range(4))
    for row in rows:
        seed = row["seed"]
        turn = row["played_turn"]
        actor = turn["actor"]
        achieved[seed].update({"positive": int(turn["achieved"]), "eligible": 1})
        offered[seed].update({"positive": int(any(path["fulfilled"] for path in row["paths"])), "eligible": 1})
        actions[seed].update({"positive": actor["non_end_actions"], "eligible": 1})
        replans[seed].update({"positive": actor["root_end_turn_on_replan"], "eligible": actor["mid_turn_replans"]})
    return {label: {seed: (x["positive"], x["eligible"]) for seed, x in counts.items()}
            for label, counts in (("whole_turn_completion", achieved), ("initial_legal_completion_offered", offered),
                                  ("non_end_actions_per_turn", actions), ("root_end_on_replan", replans))}


def summarize_played_turns(rows):
    result = {}
    for goal, group in goal_panels(rows).items():
        if not group:
            continue
        turns = [row["played_turn"] for row in group]
        actor = Counter()
        for turn in turns:
            actor.update(turn["actor"])
        result[goal] = {**end_turn_summary(turns, actor), "actor": actor, "starts": len(group),
                        "whole_turn_achieved": sum(turn["achieved"] for turn in turns),
                        "initial_draft_offered": sum(any(path["fulfilled"] for path in row["paths"])
                                                    for row in group)}
    return result


def compare_own_turns(control, contender):
    left, right = goal_panels(control), goal_panels(contender)
    results = {}
    for goal, rows in left.items():
        if rows:
            rates = played_rates(right[goal])
            results[goal] = {label: paired_rate(before, rates[label])
                             for label, before in played_rates(rows).items()}
    return results


def check_treatment(report, arm, part):
    mode = {"defer_execution": arm == "defer", "mask_followups": arm == "mask"}
    if report.get("end_turn_treatment") != mode:
        raise ValueError("captured treatment differs from requested EndTurn arm")
    if part != "arena":
        base = report["whole_turn_metrics"]["all"]
        if base["actor"]["goal_turns_finished"] != report["roots"]:
            raise ValueError("some saved own turns did not finish with a goal outcome")
        static = report["sequence_metrics"]["all"]["all"]
        if arm == "mask" and any(static["end_turn_proposed"][1:]):
            raise ValueError("masked follow-up generated EndTurn on a saved root")
        reports = [base]
    else:
        reports = [{**run["end_turn"], "actor": run["actor"]} for run in report["timed_runs"]]
    for counts in reports:
        if arm == "defer" and any(counts["end_turn_executed"][1:]):
            raise ValueError("execution-only arm committed a deferred EndTurn")
        if arm == "mask" and any(any(counts[key][1:]) for key in END_TURN_SLOT_COUNTS):
            raise ValueError("masked arm retained a follow-up EndTurn")
        if part == "arena" and not counts["end_turn_executed"][0]:
            raise ValueError("root EndTurn was unavailable in the treated arena")


def run_arm(args, arm, part, panel):
    models = {"proposal": AUTOREGRESSIVE if arm == "A1" else PROPOSAL}
    if arm != "A1":
        models["sequence_generator"] = args.generator
        if args.refiner is not None:
            models["sequence_refiner"] = args.refiner
    options = {DEFER_END_TURN_ENV: str(int(arm == "defer")), MASK_END_TURN_ENV: str(int(arm == "mask"))}
    identities = {"engine": identity(args.engine), "checkpoint": identity(args.checkpoint),
                  "metal_manifest": identity(args.metal_weights / "metal_manifest.json"),
                  **{role: identity(asset) for role, asset in models.items()}, "treatment": options}
    if part != "arena":
        identities["seed_manifest"] = identity(args.seed_file)
        identities["audit_panel"] = identity(panel if part == "balanced" else args.audit_reference)
    path = args.output_dir / f"{arm}_{part}.json"
    if path.exists():
        expected = read_json(path)
        if expected["experiment"] != identities:
            raise ValueError(f"benchmark inputs changed at {path}")
        check_treatment(expected, arm, part)
        return
    env = {**clean_env(), **options, "PYTORCH_ENABLE_MPS_FALLBACK": "0",
           **{MODEL_ENV[role]: str(path) for role, path in models.items()}}
    print(f"Running {arm} {part}", flush=True)
    hardware = mac_hardware()
    power_before = ac_power()
    report = run_arena_process(args, part, path, panel, env, audit_turn=True)
    report["hardware"] = {**hardware, "power_before": power_before, "power_after": ac_power()}
    report["experiment"] = identities
    if part != "arena":
        report["whole_turn_metrics"] = summarize_played_turns(report["rows"])
    check_treatment(report, arm, part)
    write_json(path, report)


def compare(output):
    summary = {}
    for part in PARTS:
        control_file = output / f"B_{part}.json"
        if not control_file.exists():
            continue
        control = read_json(control_file)
        pairs = {}
        for arm in ("A1", "defer", "mask"):
            path = output / f"{arm}_{part}.json"
            if not path.exists():
                continue
            contender = read_json(path)
            inputs = ("engine", "checkpoint", "metal_manifest", "seed_manifest", "audit_panel")
            if arm != "A1":
                inputs += ("proposal", "sequence_generator", "sequence_refiner")
            if any(control["experiment"].get(key) != contender["experiment"].get(key) for key in inputs):
                raise ValueError(f"{arm} and control use different benchmark inputs")
            if part == "arena":
                if control["hardware"] != contender["hardware"]:
                    raise ValueError("matched arena hardware or power differs")
                pairs[arm] = paired_arenas(control, contender)
            else:
                pairs[arm] = {"drafts": paired_audit(control["rows"], contender["rows"]),
                              "played_turns": compare_own_turns(control["rows"], contender["rows"])}
                if arm == "defer":
                    pairs[arm]["preserved_drafts"] = verify_drafts(control, contender)
                if part == "exact":
                    pairs[arm]["fixed_batch_latency"] = compare_fixed_batches(control, contender)
        summary[part] = pairs
    write_json(output / "paired_comparisons.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "audit", "arena", "compare"), default="all")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT / "endturn")
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=DIAG / "slow_joint_sigreg_20261121/run400/ema.pt")
    parser.add_argument("--generator", type=Path, default=GENERATOR)
    parser.add_argument("--refiner", type=Path, help="optional refiner paired with the supplied generator")
    parser.add_argument("--metal-weights", type=Path, default=BASELINE / "metal_base")
    parser.add_argument("--replay-input", type=Path, default=DIAG / "strategist_20261207/fresh_training_panel")
    parser.add_argument("--seed-file", type=Path, default=DIAG / "goal_execution_20261207/test_seeds.json")
    parser.add_argument("--audit-reference", type=Path, default=EXPERIMENT / "experiment/B_exact.json")
    parser.add_argument("--panel", type=Path, default=EXPERIMENT / "experiment/balanced_panel.json")
    args = parser.parse_args()
    if args.refiner is not None and "mask" in args.arms:
        parser.error("the follow-up mask is defined for the generator without refinement")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    args.test_maps = len(read_json(args.seed_file)["seeds"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parts = {"all": PARTS, "audit": PARTS[:2], "arena": ("arena",), "compare": ()}[args.part]
    for part in parts:
        for arm in dict.fromkeys(args.arms):
            run_arm(args, arm, part, args.panel)
    compare(args.output_dir)


if __name__ == "__main__":
    main()
