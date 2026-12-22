"""Run matched legality, Metal timing, and arena comparisons for action sequences."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_DIR))

from world_pilot_actor_search import END_TURN, engine_session, fulfilled
from world_pilot_latent_arena import BALANCED_SCHEMA, MASK_END_TURN_ENV, validate_balanced_panel
from world_pilot_sequence_metrics import GOAL_NAMES, paired_arenas, paired_audit, paired_routine_arena, repair_transitions

DIAG = ENGINE_DIR / "diagnostics"
EXPERIMENT = DIAG / "latent_sequence_generation_20261207"
BASELINE = DIAG / "latent_only_20261207"
MODEL_ENV = {
    "proposal": "POLYFISH_LATENT_PROPOSAL",
    "sequence_generator": "POLYFISH_LATENT_SEQUENCE_GENERATOR",
    "sequence_refiner": "POLYFISH_LATENT_SEQUENCE_REFINER",
}
PASS_ENV = "POLYFISH_LATENT_SEQUENCE_REFINEMENT_PASSES"
ARM_PAIRS = (("A0", "A1"), ("A0", "B"), ("A1", "B"), ("B", "C"), ("A1", "C"),
             ("C", "D"), ("C", "E"), ("D", "E"), ("B", "D"), ("B", "E"))
PANEL_SEED = 670452


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    working = path.with_suffix(".partial.json")
    working.write_text(json.dumps(data, indent=2) + "\n")
    working.replace(path)


def identity(path):
    with path.open("rb") as file:
        return {"path": str(path.resolve()), "sha256": hashlib.file_digest(file, "sha256").hexdigest()}


def clean_env():
    excluded = {*MODEL_ENV.values(), PASS_ENV, MASK_END_TURN_ENV, "POLYFISH_LATENT_SEQUENCE_RANKED_FOLLOWUPS"}
    return {name: value for name, value in os.environ.items()
            if name not in excluded and not name.startswith("POLYFISH_PILOT_")}


def launch_probe(args):
    return engine_session([str(args.engine.resolve()), "graph-actor-search-probe", "--games", str(args.test_maps),
                           "--max-turns", "30", "--native-workers", "12", "--native-batch-size", "64",
                           "--replay-input", str(args.replay_input.resolve()),
                           "--seed-file", str(args.seed_file.resolve())])


def round_robin_maps(rows, rng):
    by_map = defaultdict(list)
    for row in rows:
        by_map[row["seed"]].append(row)
    seeds = sorted(by_map)
    rng.shuffle(seeds)
    for group in by_map.values():
        rng.shuffle(group)
    for index in range(max(map(len, by_map.values()), default=0)):
        for seed in seeds:
            if index < len(by_map[seed]):
                yield by_map[seed][index]


def select_balanced(available, per_goal):
    used = set()
    selected = []
    rng = random.Random(PANEL_SEED)
    for kind in (1, 0, 2):
        groups = defaultdict(list)
        for row in available:
            if row["goal"]["kind"] == kind and row["id"] not in used:
                groups[fulfilled(kind, row["start_progress"])].append(row)
        chosen = []
        for satisfied in (False, True):
            for row in round_robin_maps(groups[satisfied], rng):
                if row["id"] not in used and len(chosen) < per_goal:
                    used.add(row["id"])
                    chosen.append(row)
        if len(chosen) != per_goal:
            raise ValueError(f"only {len(chosen)} usable {GOAL_NAMES[kind]} starts for the balanced audit")
        selected.extend(chosen)
    return sorted(selected, key=lambda row: row["id"])


def balanced_panel(args, path, test_seeds):
    reference = read_json(args.audit_reference)
    exact_roots = [{key: row[key] for key in ("id", "seed", "turn", "seat")} for row in reference["rows"]]
    source_identity = {"seeds": identity(args.seed_file), "audit_reference": identity(args.audit_reference),
                       "archives": [identity(args.replay_input / f"{seed}.jsonl.gz") for seed in sorted(test_seeds)]}
    if path.exists():
        saved = read_json(path)
        if saved["source"] != source_identity or saved["per_goal"] != args.per_goal:
            raise ValueError(f"balanced panel source or settings changed in {path}")
        return
    available = []
    with launch_probe(args) as (request, archived):
        if archived != exact_roots:
            raise ValueError("source archive does not reproduce the 144 saved starts")
        roots = request("dense_roots")
        archived_positions = {(row["seed"], row["turn"], row["seat"]) for row in archived}
        if any((row["seed"], row["turn"], row["seat"]) in archived_positions for row in roots):
            raise ValueError("balanced panel overlaps the original replay starts")
        for offset in range(0, len(roots), 64):
            block = roots[offset:offset + 64]
            boards = request("begin", roots=[row["id"] for row in block])
            for row, board in zip(block, boards, strict=True):
                if not any(code[0] != END_TURN for code in board["moves"]):
                    continue
                for index, (goal, progress) in enumerate(zip(board["goals"], board["goal_progress"], strict=True)):
                    available.append({**row, "goal": goal, "goal_index": index, "start_progress": progress})
    selected = select_balanced(available, args.per_goal)
    inventory = {}
    for kind, name in enumerate(GOAL_NAMES):
        rows = [row for row in available if row["goal"]["kind"] == kind]
        chosen = [row for row in selected if row["goal"]["kind"] == kind]
        inventory[name] = {"candidate_goals": len(rows), "candidate_maps": len({row["seed"] for row in rows}),
                           "initially_unsatisfied_candidates": sum(not fulfilled(kind, row["start_progress"]) for row in rows),
                           "selected_maps": len({row["seed"] for row in chosen}),
                           "initially_unsatisfied_selected": sum(not fulfilled(kind, row["start_progress"]) for row in chosen)}
    panel = {"schema": BALANCED_SCHEMA, "per_goal": args.per_goal, "selection_seed": PANEL_SEED,
             "source": source_identity, "inventory": inventory, "rows": selected}
    validate_balanced_panel(panel, roots)
    write_json(path, panel)
    print(json.dumps(inventory), flush=True)


def arm_models(args, arm):
    files = {"proposal": args.a1_proposal if arm == "A1" else args.a0_proposal}
    if arm in ("B", "C", "D", "E"):
        files["sequence_generator"] = args.generator
    if arm in ("C", "D", "E"):
        files["sequence_refiner"] = args.refiner
    for role, path in files.items():
        if path is None or not path.is_file():
            raise ValueError(f"{arm} requires a readable {role} checkpoint")
    return files


def revision(args, files, arm, part, panel):
    paths = {**files, "engine": args.engine, "checkpoint": args.checkpoint,
             "metal_manifest": args.metal_weights / "metal_manifest.json"}
    if part in ("exact", "balanced"):
        paths["seed_manifest"] = args.seed_file
        paths["audit_reference" if part == "exact" else "audit_panel"] = args.audit_reference if part == "exact" else panel
    return {"arm": arm, "part": part, "refinement_passes": {"C": 1, "D": 2, "E": 4}.get(arm, 0),
            "inputs": {role: identity(path) for role, path in paths.items()}}


def mac_hardware():
    data = subprocess.check_output(["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"], text=True)
    hardware = json.loads(data)["SPHardwareDataType"][0]
    return {key: hardware[key] for key in ("machine_model", "chip_type")}


def ac_power():
    source = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True).splitlines()[0]
    if "AC Power" not in source:
        raise RuntimeError(f"Metal timing requires connected AC power ({source})")
    return source


def run_arm(args, arm, part, panel):
    files = arm_models(args, arm)
    inputs = revision(args, files, arm, part, panel)
    path = args.output_dir / f"{arm}_{part}.json"
    routine = part == "arena" and args.arena_mode == "routine"
    previous = None
    if path.exists():
        previous = read_json(path)
        if not args.refresh and not routine:
            if previous["experiment"] != inputs:
                raise ValueError(f"benchmark inputs changed for {path}; rerun with --refresh")
            if part == "arena" and len(previous.get("timed_runs", ())) != args.arena_repetitions:
                raise ValueError(f"requested warmed repetitions changed for {path}; rerun with --refresh")
            print(f"Using saved {path.name}", flush=True)
            return
    env = {**clean_env(), "PYTORCH_ENABLE_MPS_FALLBACK": "0",
           **{MODEL_ENV[role]: str(file.resolve()) for role, file in files.items()}}
    if inputs["refinement_passes"]:
        env[PASS_ENV] = str(inputs["refinement_passes"])
    print(f"Running {path.name}", flush=True)
    if routine:
        baseline = path if previous is not None and not args.refresh else None
        report = run_arena_process(args, part, path, panel, env, baseline=baseline)
    else:
        hardware = mac_hardware()
        power_before = ac_power() if part != "balanced" else None
        report = run_profile(args, env) if part == "profile" else run_arena_process(args, part, path, panel, env)
        power_after = ac_power() if power_before is not None else None
        report["hardware"] = {**hardware, "power_before": power_before, "power_after": power_after}
    report["experiment"] = inputs
    if previous is not None and report.get("arena_execution", {}).get("source") != "cached":
        suffix = identity(path)["sha256"][:12]
        write_json(path.with_suffix(f".previous-{suffix}.json"), previous)
    write_json(path, report)


def run_arena_process(args, part, path, panel, env, *, audit_turn=False, baseline=None):
    stage = path.with_suffix(".run.json")
    command = [sys.executable, "-X", "faulthandler", ENGINE_DIR / "world_pilot_latent_arena.py",
               "--engine", args.engine, "--checkpoint", args.checkpoint, "--metal-weights", args.metal_weights,
               "--output", stage, "--threads", "12", "--batch", "64", "--opponent", "strategist",
               "--max-turns", "30"]
    command += ["--search-width", str(getattr(args, "search_width", 5))]
    if part == "arena":
        command += ["--variant", "latent", "--maps", "256", "--base-seed", "92370000"]
        if getattr(args, "arena_mode", "throughput") == "routine":
            if baseline is not None:
                command += ["--reuse-routine-arena", baseline]
        else:
            command += ["--warmup", "1", "--repetitions", str(getattr(args, "arena_repetitions", 3)), "--require-warmed"]
    else:
        command += ["--variant", "audit", "--maps", str(args.test_maps), "--replay-input", args.replay_input,
                    "--seed-file", args.seed_file, "--audit-reply"]
        if audit_turn:
            command.append("--audit-turn")
        if part == "exact":
            command += ["--audit-reference", args.audit_reference, "--profile-saved-batches"]
        else:
            command += ["--audit-panel", panel]
    subprocess.run(command, cwd=ENGINE_DIR, env=env, check=True)
    result = read_json(stage)
    stage.unlink()
    return result


def run_profile(args, env):
    env = {**env, "POLYFISH_LATENT_SEQUENCE_PROFILE_BACKBONE": str(args.checkpoint.resolve()),
           "POLYFISH_LATENT_SEQUENCE_PROFILE_METAL": str(args.metal_weights.resolve())}
    call = ["cargo", "test", "--locked", "--profile", "profiling", "--no-default-features",
            "--features", "world-pilot,metal-eval", "--bin", "world_pilot", "sequence_stage_gpu_profile",
            "--", "--ignored", "--nocapture"]
    output = subprocess.run(call, cwd=ENGINE_DIR, env=env, text=True, stdout=subprocess.PIPE, check=True).stdout
    profiles = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    if sorted(row["boards"] for row in profiles) != [8, 16, 64]:
        raise ValueError(f"missing stage profile records in {output}")
    return {"profiles": profiles}


def compare(output_dir, arms):
    summary = {}
    for part in ("exact", "balanced", "arena", "profile"):
        files = {arm: output_dir / f"{arm}_{part}.json" for arm in arms}
        reports = {arm: read_json(path) for arm, path in files.items() if path.exists()}
        if not reports:
            continue
        result = {}
        for left, right in ARM_PAIRS:
            if left not in reports or right not in reports:
                continue
            before, after = reports[left], reports[right]
            common_inputs = ["engine", "checkpoint", "metal_manifest", "seed_manifest", "audit_panel", "audit_reference"]
            if left in ("B", "C", "D") and right in ("C", "D", "E"):
                common_inputs += ["proposal", "sequence_generator"]
            if left in ("C", "D") and right in ("D", "E"):
                common_inputs.append("sequence_refiner")
            for role in common_inputs:
                if before["experiment"]["inputs"].get(role) != after["experiment"]["inputs"].get(role):
                    raise ValueError(f"{left} and {right} {part} benchmarks use different {role} inputs")
            routine = part == "arena" and any(report.get("arena_execution", {}).get("mode") == "routine"
                                              for report in (before, after))
            if not routine and before["hardware"] != after["hardware"]:
                raise ValueError(f"{left} and {right} {part} benchmarks use different hardware or power")
            if part == "arena":
                data = ({"routine": paired_routine_arena(before, after)} if routine else
                        {"timed_repetitions": paired_arenas(before, after)})
            elif part == "profile":
                data = {"stage_timings": compare_gpu_profiles(before, after)}
            else:
                data = {"paired_map_intervals": paired_audit(before["rows"], after["rows"])}
                if part == "exact":
                    data["fixed_batch_paired_profile"] = compare_fixed_batches(before, after)
                if left in ("B", "C", "D") and right in ("C", "D", "E"):
                    data["repairs"] = repair_transitions(before["rows"], after["rows"], draft_energy=left == "B")
            result[f"{right}_minus_{left}"] = data
        summary[part] = result
    if summary:
        write_json(output_dir / "paired_comparisons.json", summary)


def compare_fixed_batches(control, contender):
    left, right = (row["fixed_batch_profile"] for row in (control, contender))
    if left["root_ids"] != right["root_ids"]:
        raise ValueError("fixed batch profile starts differ")
    results = []
    for before, after in zip(left["batches"], right["batches"], strict=True):
        if any(before[key] != after[key] for key in ("boards", "samples")):
            raise ValueError("fixed batch timing configurations differ")
        fields = ("median_wall_ms", "p90_wall_ms", "mean_native_wait_ms")
        results.append({"boards": before["boards"], "samples": before["samples"],
                        "timings": {name: {"control": before[name], "contender": after[name],
                                           "contender_over_control": after[name] / before[name]} for name in fields}})
    return results


def compare_gpu_profiles(control, contender):
    stages = ("root_selection_gpu_ms", "followup_generation_gpu_ms", "refinement_gpu_ms", "rollout_gpu_ms")
    results = []
    for before, after in zip(control["profiles"], contender["profiles"], strict=True):
        if before["boards"] != after["boards"]:
            raise ValueError("GPU stage timing batch sizes differ")
        timings = {}
        for stage in stages:
            a, b = before[stage], after[stage]
            timings[stage] = {"control": a, "contender": b,
                              "median_delta_ms": b["median"] - a["median"] if a and b else None}
        results.append({"boards": before["boards"], **timings})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT / "experiment")
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--checkpoint", type=Path, default=DIAG / "slow_joint_sigreg_20261121/run400/ema.pt")
    parser.add_argument("--metal-weights", type=Path, default=BASELINE / "metal_base")
    parser.add_argument("--replay-input", type=Path, default=DIAG / "strategist_20261207/fresh_training_panel")
    parser.add_argument("--seed-file", type=Path, default=DIAG / "goal_execution_20261207/test_seeds.json")
    parser.add_argument("--audit-reference", type=Path, default=EXPERIMENT / "phase0/fixed/baseline_audit_mps.json")
    parser.add_argument("--a0-proposal", type=Path, default=DIAG / "latent_actor_search_20261207/learned_proposals/proposals.safetensors")
    parser.add_argument("--a1-proposal", type=Path)
    parser.add_argument("--generator", type=Path)
    parser.add_argument("--refiner", type=Path)
    parser.add_argument("--per-goal", type=int, default=48)
    parser.add_argument("--arms", nargs="+", choices=("A0", "A1", "B", "C", "D", "E"), default=("A0", "A1", "B", "C"))
    parser.add_argument("--part", choices=("all", "panel", "audit", "arena", "profile", "compare"), default="all")
    parser.add_argument("--arena-mode", choices=("throughput", "routine"), default="throughput",
                        help="measure warmed throughput or run one cold pass per arm")
    parser.add_argument("--arena-repetitions", type=int, default=3, help="timed repetitions in throughput mode")
    parser.add_argument("--refresh", action="store_true", help="rerun requested arms and archive previous reports")
    args = parser.parse_args()
    if min(args.per_goal, args.arena_repetitions) < 1:
        parser.error("--per-goal and --arena-repetitions must be positive")
    for role, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, role, path.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel = args.output_dir / "balanced_panel.json"
    if args.part in ("all", "panel", "audit"):
        seeds = [row["seed"] for row in read_json(args.seed_file)["seeds"]]
        args.test_maps = len(seeds)
        balanced_panel(args, panel, seeds)
    cases = {"all": ("exact", "balanced", "arena", "profile"), "audit": ("exact", "balanced"),
             "arena": ("arena",), "profile": ("profile",)}
    for part in cases.get(args.part, ()):
        for arm in args.arms:
            run_arm(args, arm, part, panel)
    if args.part != "panel":
        compare(args.output_dir, args.arms)


if __name__ == "__main__":
    main()
