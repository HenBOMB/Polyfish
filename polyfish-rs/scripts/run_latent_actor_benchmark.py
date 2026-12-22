"""Run the three matched 512-game arms and the held-out exact replay audit."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_dir", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, help="use a new results directory for a fresh run")
    parser.add_argument("--part", choices=("smoke", "full", "postflight", "baseline"), required=True)
    parser.add_argument("--exact-device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--search-width", type=int, default=12, help="legal roots per native search")
    parser.add_argument("--search-depth", type=int, default=5, help="imagined actions per native path")
    parser.add_argument("--only", choices=("strategist", "plain-strategist", "exact", "latent",
                                          "audit", "audit-exact"))
    args = parser.parse_args()
    p = args.engine_dir.resolve()
    diag = p / "diagnostics"
    benchmark = diag / "latent_only_20261207"
    out = args.output_dir.resolve() if args.output_dir is not None else benchmark
    proposal = diag / "latent_actor_search_20261207/learned_proposals/proposals.safetensors"
    common = [
        sys.executable, "-X", "faulthandler", p / "world_pilot_latent_arena.py",
        "--engine", p / "target/profiling/world_pilot",
        "--checkpoint", diag / "slow_joint_sigreg_20261121/run400/ema.pt",
        "--metal-weights", benchmark / "metal_base", "--opponent", "strategist",
        "--batch", "64", "--threads", "12",
    ]
    cases = {
        "smoke": ("exact", "latent", "strategist"),
        "full": ("audit", "strategist", "latent", "exact"),
        "postflight": ("plain-strategist", "audit-exact", "exact"),
        "baseline": ("audit", "latent"),
    }[args.part]
    if args.only is not None and args.only not in cases:
        parser.error(f"--only {args.only} is unavailable for --part {args.part}")
    custom_search = (args.search_width, args.search_depth) != (12, 5)
    if custom_search and args.only not in (None, "latent", "audit"):
        parser.error("search width and depth apply to the latent and native audit arms")
    base_env = os.environ.copy()
    base_env.pop("POLYFISH_LATENT_PROPOSAL", None)
    for variant in cases:
        if args.only is not None and variant != args.only:
            continue
        env = {**base_env, "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
        if variant in ("latent", "audit"):
            env["POLYFISH_LATENT_PROPOSAL"] = str(proposal)
        prefix = args.part if args.part in ("smoke", "baseline") else "full"
        suffix = args.exact_device if variant == "exact" else "mps"
        if variant in ("latent", "audit"):
            suffix += f"_k{args.search_width}_d{args.search_depth}"
        target = out / f"{prefix}_{variant}_{suffix}.json"
        command = [*common, "--variant", variant, "--output", target]
        if custom_search and variant in ("latent", "audit"):
            command += ["--search-width", str(args.search_width), "--search-depth", str(args.search_depth)]
        if args.part == "smoke":
            command += ["--maps", "4", "--max-turns", "8"]
        elif variant in ("audit", "audit-exact"):
            command += ["--maps", "38", "--replay-input", diag / "strategist_20261207/fresh_training_panel",
                        "--seed-file", diag / "goal_execution_20261207/test_seeds.json"]
        if variant in ("exact", "audit-exact"):
            bucket = "0" if args.exact_device == "cpu" else "4096" if args.part == "full" else "512"
            command += ["--device", args.exact_device, "--tensor-bucket", bucket]
        if args.part == "baseline":
            if variant == "audit":
                command += ["--audit-reply", "--profile-saved-batches"]
            else:
                command += ["--warmup", "1", "--repetitions", "3"]
        if target.exists():
            saved = json.loads(target.read_text())
            print(f"Found {target.name}, seconds {saved['seconds']:.2f}", flush=True)
            continue
        print(f"Running {target.name}", flush=True)
        subprocess.run(command, cwd=p, env=env, check=True)


if __name__ == "__main__":
    main()
