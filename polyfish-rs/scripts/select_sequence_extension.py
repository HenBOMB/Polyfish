"""Select longer-sequence checkpoints on the locked 38-map validation archive."""

import argparse
from pathlib import Path
import subprocess
import sys


EXTENSION_METRIC = "legal_five_action_drafts_per_candidate"
COMPLETION_METRIC = "selected_fully_legal_goal_completion"
CONDITIONAL_METRIC = "legal_five_action_drafts_per_five_action_draft"
MAP_COUNT = 38
REACH = 0
DEPTH = 5
THREADS = 12
BATCH = 64
MAX_TURNS = 30
OPPONENT = "strategist"


def metrics(rows):
    from world_pilot_sequence_metrics import audit_rates

    reach = audit_rates((row for row in rows if row["goal"]["kind"] == REACH), DEPTH)
    return {EXTENSION_METRIC: reach[f"all_{EXTENSION_METRIC}"],
            CONDITIONAL_METRIC: reach["all_full_length_fully_legal"],
            COMPLETION_METRIC: reach["chosen_completion"]}


def summarized(rates):
    result = {}
    for name, counts in rates.items():
        numerator, denominator = map(sum, zip(*counts.values(), strict=True))
        result[name] = {"count": numerator, "denominator": denominator,
                        "rate": numerator / denominator if denominator else None}
    return result


def paired_rows(reference, contender, *, exact):
    from world_pilot_sequence_metrics import start_key

    if [start_key(row) for row in reference] != [start_key(row) for row in contender]:
        raise ValueError("audit starts or assigned goals differ from the locked validation report")
    for before, after in zip(reference, contender, strict=True):
        first_actions = [{(draft["root_index"], tuple(draft["moves"][0])) for draft in row["paths"]}
                         for row in (before, after)]
        if first_actions[0] != first_actions[1] or any(
                len(actions) != len(row["paths"]) for actions, row in zip(first_actions, (before, after))):
            raise ValueError(f"legal first-action candidate sets differ at root {before['id']}")
        start_progress = [{draft["start_progress"] for draft in row["paths"]} for row in (before, after)]
        if start_progress[0] != start_progress[1] or len(start_progress[0]) != 1:
            raise ValueError(f"start progress differs at root {before['id']}")
        if exact and replay_signature(before) != replay_signature(after):
            raise ValueError(f"the locked checkpoint no longer reproduces replay outcomes at root {before['id']}")


def replay_signature(row):
    fields = ("moves", "length", "legal_prefix", "position_status", "end_progress", "fulfilled",
              "reply_start", "reply_progress")
    drafts = row["paths"]
    return drafts[0]["root_index"], {draft["root_index"]: [draft[key] for key in fields] for draft in drafts}


def verify_audit(report, expected_artifacts, seeds, *, historical=False):
    from world_pilot_actor_search import fulfilled

    if report["variant"] != "audit" or not report["audit_reply"] or report["metal_timings"]["backend"] != "metal":
        raise ValueError("validation requires a native Metal audit with one verified Strategist reply")
    actual = report["artifacts"]
    if historical:
        actual = {role: entry["sha256"] for role, entry in actual.items()}
        expected_artifacts = {role: entry["sha256"] for role, entry in expected_artifacts.items()}
    if actual != expected_artifacts:
        raise ValueError("the audit did not use the expected engine, seed manifest, or model inputs")
    rows = report["rows"]
    if (report["roots"] != len(rows) or len({row["id"] for row in rows}) != len(rows)
            or {row["seed"] for row in rows} != seeds):
        raise ValueError("audit does not cover exactly the locked 38 validation maps")
    for row in rows:
        if not row["paths"]:
            raise ValueError(f"root {row['id']} has no selected path")
        for draft in row["paths"]:
            length = draft["length"]
            prefix = draft["legal_prefix"]
            completion = length == prefix and fulfilled(row["goal"]["kind"], draft["end_progress"])
            if (not 1 <= prefix <= length <= DEPTH or length != len(draft["moves"])
                    or len(draft["position_status"]) != length or draft["fulfilled"] != completion):
                raise ValueError(f"invalid exact replay result at root {row['id']}")
    return rows


def train_snapshots(train_dir, locked_weights, frozen_generator, backbone, seeds):
    from run_action_sequence_experiment import ENGINE_DIR, identity, read_json

    report_path = train_dir / "training.json"
    report = read_json(report_path)
    config = report["configuration"]
    split_path = ENGINE_DIR / config["split"]
    split = read_json(split_path)
    train = set(split["train"])
    validation = set(split["validation"])
    if validation != seeds or train & (validation | set(split["test"])):
        raise ValueError("training did not use the locked disjoint validation split")
    expected = list(range(config["eval_every"], config["steps"], config["eval_every"])) + [config["steps"]]
    steps = [row["step"] for row in report["history"]]
    kind = locked_weights.stem
    if (not config["checkpoint_snapshots"] or steps != expected or report["arm"] != kind
            or report["backbone_sha256"] != backbone["sha256"]
            or report["initial_checkpoint_sha256"] != identity(locked_weights.with_suffix(".pt"))["sha256"]
            or report["generator_sha256"] != (frozen_generator["sha256"] if kind == "refiner" else "")):
        raise ValueError(f"training is incomplete or its provenance differs from the locked {kind}")
    return {"report": identity(report_path), "split": identity(split_path)}, [
        (step, train_dir / "snapshots" / f"step_{step:05}" / locked_weights.name) for step in steps]


def run_audit(path, models, fixed, source, reference, refinement_passes):
    from run_action_sequence_experiment import ENGINE_DIR, MODEL_ENV, PASS_ENV, clean_env, identity, read_json, write_json

    artifacts = {**fixed, **{role: identity(asset) for role, asset in models.items()},
                 "audit_reference": identity(reference)}
    provenance = {"source": source, "refinement_passes": refinement_passes, "artifacts": artifacts}
    if path.exists():
        report = read_json(path)
        if report["validation"] != provenance:
            raise ValueError(f"saved audit inputs changed for {path}; use a separate --output-dir")
        return report, artifacts

    env = {**clean_env(), "PYTORCH_ENABLE_MPS_FALLBACK": "0",
           **{MODEL_ENV[role]: str(asset.resolve()) for role, asset in models.items()}}
    if refinement_passes:
        env[PASS_ENV] = str(refinement_passes)
    stage = path.with_suffix(".run.json")
    command = [sys.executable, "-X", "faulthandler", source["audit_script"]["path"],
               "--engine", fixed["engine"]["path"], "--checkpoint", fixed["checkpoint"]["path"],
               "--metal-weights", Path(fixed["metal_manifest"]["path"]).parent,
               "--output", stage, "--variant", "audit", "--maps", str(MAP_COUNT),
               "--replay-input", source["replay_archive"], "--seed-file", fixed["seed_manifest"]["path"],
               "--audit-reference", reference, "--audit-reply", "--threads", str(THREADS), "--batch", str(BATCH),
               "--opponent", OPPONENT, "--max-turns", str(MAX_TURNS)]
    print(f"Auditing {path.parent.name} {path.stem}", flush=True)
    subprocess.run(command, cwd=ENGINE_DIR, env=env, check=True)
    report = read_json(stage)
    report["validation"] = provenance
    write_json(path, report)
    stage.unlink()
    return report, artifacts


def select_arm(arm, args, fixed, source, seeds):
    from run_action_sequence_experiment import DIAG, EXPERIMENT, identity, read_json, write_json
    from world_pilot_sequence_metrics import BOOTSTRAP_DRAWS, DRAW_SEED, paired_rate

    development = EXPERIMENT / "development"
    original_audit = development / {"B": "select_B_2.json", "C": "select_C_1.json"}[arm]
    original_selection = development / f"selection_{arm}.json"
    generator = EXPERIMENT / "trained/adapted_b/snapshots/step_01500/generator.safetensors"
    refiner = EXPERIMENT / "trained/refiner/snapshots/step_02250/refiner.safetensors"
    proposal = DIAG / "latent_actor_search_20261207/learned_proposals/proposals.safetensors"
    locked_models = {"proposal": proposal, "sequence_generator": generator}
    role = "sequence_generator"
    if arm == "C":
        role = "sequence_refiner"
        locked_models[role] = refiner
    locked_weights = locked_models[role]
    passes = 1 if arm == "C" else 0
    original = verify_audit(read_json(original_audit),
                            {**fixed, **{key: identity(asset) for key, asset in locked_models.items()}}, seeds,
                            historical=True)
    original_rates = metrics(original)
    if original_rates[EXTENSION_METRIC].keys() != seeds:
        raise ValueError("original Reach starts do not cover every validation map")
    original_summary = summarized(original_rates)
    if args.check_inputs:
        print(f"{arm} locked validation on {MAP_COUNT} maps: {original_summary}", flush=True)
        return

    training, snapshots = train_snapshots(EXPERIMENT / "extension" / f"train_{arm}", locked_weights,
                                         identity(generator), fixed["checkpoint"], seeds)
    output = args.output_dir / arm
    output.mkdir(parents=True, exist_ok=True)
    locked_audit = output / "locked.json"
    report, artifacts = run_audit(locked_audit, locked_models, fixed, source, original_audit, passes)
    baseline = verify_audit(report, artifacts, seeds)
    paired_rows(original, baseline, exact=True)
    base_rates = metrics(baseline)
    baseline_metrics = summarized(base_rates)
    base_long = baseline_metrics[EXTENSION_METRIC]["count"]
    base_completion = baseline_metrics[COMPLETION_METRIC]["count"]
    candidates = []
    for step, asset in snapshots:
        path = output / f"step_{step:05}.json"
        report, artifacts = run_audit(path, {**locked_models, role: asset}, fixed, source, original_audit, passes)
        contender = verify_audit(report, artifacts, seeds)
        paired_rows(baseline, contender, exact=False)
        rates = metrics(contender)
        results = summarized(rates)
        longs = results[EXTENSION_METRIC]["count"]
        completions = results[COMPLETION_METRIC]["count"]
        candidates.append({"step": step, "asset": artifacts[role], "audit": identity(path), "reach": results,
                           "completion_guard_passed": completions >= base_completion,
                           "passes_arena_gate": (longs >= base_long and completions >= base_completion
                                                 and (longs > base_long or completions > base_completion)),
                           "paired_map_intervals": {name: paired_rate(base_rates[name], values)
                                                    for name, values in rates.items()}})

    anchored = {"asset": identity(locked_weights), "audit": identity(locked_audit), "reach": baseline_metrics,
                "original_audit": identity(original_audit), "original_selection": identity(original_selection)}
    best = max((candidate for candidate in candidates if candidate["completion_guard_passed"]), default=None,
               key=lambda candidate: (candidate["reach"][EXTENSION_METRIC]["count"],
                                      candidate["reach"][COMPLETION_METRIC]["count"], -candidate["step"]))
    advances = best is not None and best["passes_arena_gate"]
    result = {"arm": arm, "validation_maps": MAP_COUNT, "source": source, "fixed_inputs": fixed,
              "training": training, "locked": anchored, "candidates": candidates,
              "frozen_generator": identity(generator) if arm == "C" else None, "refinement_passes": passes,
              "criterion": {"rank_by": [EXTENSION_METRIC, COMPLETION_METRIC, "earliest extension step"],
                            "goal": "reach", "depth": DEPTH, "guard": "selected completions >= locked count",
                            "arena_gate": "at least one metric improves and both are at least the locked value",
                            "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": DRAW_SEED, "unit": "paired map"}},
              "best_guarded_candidate": best, "advances_to_arena": advances,
              "selected": best if advances else anchored}
    summary_path = args.output_dir / f"selection_{arm}.json"
    write_json(summary_path, result)
    print(f"{arm} {'advances' if advances else 'keeps locked checkpoint'} ({summary_path})", flush=True)


def main():
    engine_dir = Path(__file__).resolve().parents[1]
    diagnostics = engine_dir / "diagnostics"
    experiment = diagnostics / "latent_sequence_generation_20261207"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=("B", "C"), default=("B", "C"))
    parser.add_argument("--engine", type=Path, default=engine_dir / "target/profiling/world_pilot",
                        help="original profiling binary or a byte-identical copy")
    parser.add_argument("--output-dir", type=Path, default=experiment / "extension/validation")
    parser.add_argument("--check-inputs", action="store_true", help="verify locked inputs without invoking Metal")
    args = parser.parse_args()

    from run_action_sequence_experiment import identity, read_json

    seed_file = diagnostics / "goal_execution_20261207/validation_seeds.json"
    seeds = {row["seed"] for row in read_json(seed_file)["seeds"]}
    if len(seeds) != MAP_COUNT:
        raise ValueError(f"expected {MAP_COUNT} distinct validation seeds")
    replay = diagnostics / "strategist_20261207/fresh_training_panel"
    metal = diagnostics / "latent_only_20261207/metal_base"
    fixed = {"engine": identity(args.engine), "seed_manifest": identity(seed_file),
             "checkpoint": identity(diagnostics / "slow_joint_sigreg_20261121/run400/ema.pt"),
             "metal_manifest": identity(metal / "metal_manifest.json")}
    metal_weights = identity(metal / "metal_weights.safetensors")
    manifest = read_json(metal / "metal_manifest.json")
    if (manifest["weights_sha256"] != metal_weights["sha256"]
            or manifest["source_sha256"] != fixed["checkpoint"]["sha256"]):
        raise ValueError("Metal weights or frozen backbone do not match the validated manifest")
    source = {"replay_archive": str(replay), "replay_files": [identity(replay / f"{seed}.jsonl.gz") for seed in sorted(seeds)],
              "metal_weights": metal_weights, "audit_script": identity(engine_dir / "world_pilot_latent_arena.py"),
              "threads": THREADS, "batch": BATCH, "max_turns": MAX_TURNS, "opponent": OPPONENT,
              "verify_opponent_reply": True}
    args.output_dir = args.output_dir.resolve()
    for arm in dict.fromkeys(args.arms):
        select_arm(arm, args, fixed, source, seeds)


if __name__ == "__main__":
    main()
