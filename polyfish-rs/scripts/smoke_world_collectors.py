"""Exercise both production collectors with disposable weights and games."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from safetensors.torch import load_file, save_file

from train import PLAYER_STATE_DIM, SPATIAL_CHANNELS, PolyZeroNet
from world_pilot_graph import SCHEMA
from world_pilot_graph_data import Corpus
from world_pilot_graph_eval import export_metal
from world_pilot_graph_input import INPUT_SCHEMA, make_model
from world_pilot_ppo import read_game


def run(program, *args):
    env = os.environ.copy()
    if sys.platform == "darwin" and program != sys.executable:
        lib = Path(torch.__file__).resolve().parent / "lib"
        previous = env.get("DYLD_LIBRARY_PATH")
        env["DYLD_LIBRARY_PATH"] = f"{lib}{os.pathsep}{previous}" if previous else str(lib)
    return subprocess.run([str(program), *map(str, args)], cwd=ROOT, check=True,
                          capture_output=True, text=True, env=env).stdout


def python(script, *args):
    return run(sys.executable, ROOT / script, *args)


def json_rows(output):
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


def start_weights(work):
    torch.manual_seed(31602)
    graph = make_model("units256", "own")
    world = work / "world.pt"
    torch.save({
        "schema": SCHEMA, "input_schema": INPUT_SCHEMA, "arm": "units256",
        "horizon": "own", "latent": 256, "updates": 0,
        "state": graph.state_dict(), "ema": graph.state_dict(),
        "optimizer": torch.optim.AdamW(graph.parameters()).state_dict(),
    }, world)
    policy = PolyZeroNet(SPATIAL_CHANNELS, PLAYER_STATE_DIM, 11, 11)
    with torch.no_grad():
        # Exercise more move types than a random policy that frequently passes.
        policy.pi_action.bias[10] -= 5
    ppo = work / "ppo.safetensors"
    save_file(policy.state_dict(), ppo)
    return world, ppo


def smoke(args, work):
    collector = args.collector
    world, ppo = start_weights(work)
    seeds = (90000040, 90000052, 90000064, 90000072, 90000084)
    bootstrap, replayed, imitation = (work / name for name in ("strategist", "replayed", "imitation"))
    run(collector, "strategist-replay", "--games", 2, "--base-seed", seeds[4],
        "--max-turns", 8, "--output", bootstrap)
    run(collector, "graph-replay", "--replay-input", bootstrap, "--output", replayed)
    imported = run(args.importer, "export-training", "--input", bootstrap,
                   "--output", imitation, "--fail-fast")
    imported = json.loads(imported[imported.index("\n{") + 1:])
    replay_corpus = Corpus(sorted(replayed.glob("*.jsonl.gz")), train_only=True)
    if imported["validFiles"] != 2 or imported["trainingSamples"] != len(replay_corpus.moves):
        raise RuntimeError("the bootstrap consumers disagree on the two smoke replays")

    metal = work / "metal"
    export_metal(world, metal)
    model_flags = ("--model", world, "--native-model", metal)
    fixtures = run(collector, "graph-parity", *model_flags, "--games", 2, "--base-seed", seeds[0])
    parity = work / "graph-parity.jsonl"
    parity.write_text(fixtures)
    graph_parity, = json_rows(python("world_pilot_graph_eval.py", "--model", world,
                                    "--parity", parity, "--device", "cpu"))
    game_flags = ("--max-turns", 8, "--native-workers", 4, "--native-batch-size", 8)
    graph_data = work / "graph-games"
    dispatch = json_rows(run(collector, "graph-mirror", *model_flags, *game_flags,
                             "--games", 4, "--base-seed", seeds[0], "--goal-choice", "slow-only",
                             "--output", graph_data))[-1]["evaluation"]
    paths = sorted(graph_data.glob("*.jsonl.gz"))
    corpus = Corpus(paths, train_only=True)
    _, moves, forks = corpus.parts("train")
    if len(paths) != 4 or not forks or len(moves) <= len(corpus.turns):
        raise RuntimeError("graph smoke needs full games, non-pass moves, and exact goal forks")
    if (any(turn.get("goal_executor") != "strategist" for turn in corpus.turns)
            or not dispatch["plan_requests"] or dispatch["actor_requests"]):
        raise RuntimeError("graph smoke needs JEPA plans executed by Strategist")
    updated = work / "world-updated.pt"
    graph_metrics = json_rows(python(
        "world_pilot_graph_online.py", "--resume", world, "--data", graph_data,
        "--output", updated, "--batch", 2, "--chunk-games", 4, "--max-updates", 2,
        "--device", args.device,
    ))[-1]
    new_world = torch.load(updated, map_location="cpu", weights_only=True)
    old_world = torch.load(world, map_location="cpu", weights_only=True)
    if new_world["updates"] != 2 or all(torch.equal(v, old_world["state"][k])
                                        for k, v in new_world["state"].items()):
        raise RuntimeError("the world-model update did not change the checkpoint")
    refreshed = work / "refreshed"
    new_metal = work / "metal-updated"
    export_metal(updated, new_metal)
    run(collector, "graph-mirror", "--model", updated, "--native-model", new_metal,
        *game_flags, "--base-seed", seeds[2], "--output", refreshed)
    refreshed_corpus = Corpus(sorted(refreshed.glob("*.jsonl.gz")), train_only=True)

    def ppo_cycle(model, seed, games, label, optimizer=None):
        data, output = work / f"{label}-games", work / label
        counts = json_rows(run(collector, "ppo-collect", "--comparison-ppo", model, *game_flags,
                               "--base-seed", seed, "--games", games, "--comparison-eval-servers", 1,
                               "--ppo-verify-shapes", "--output", data))[-1]["counts"]
        paths = sorted(data.glob("*.ppo.gz"))
        if (len(paths) != games or counts["verified"] != games or counts["moves"] <= counts["turns"]
                or counts["decisions"] != sum(len(read_game(path).decisions) for path in paths)):
            raise RuntimeError("PPO smoke needs complete verified games with sampled moves")
        flags = ("--optimizer", optimizer) if optimizer else ()
        metrics = json_rows(python("world_pilot_ppo.py", "--model", model, "--data", data,
                                   "--output", output, "--device", args.device, "--epochs", 1,
                                   "--batch", 64, "--parity-rows", 96, "--lr", .00001, *flags))[-1]
        next_model = output / "model.safetensors"
        old_weights = load_file(model)
        if (metrics["updates"] <= 0 or metrics["optimizer_resumed"] != bool(optimizer)
                or all(torch.equal(v, old_weights[k]) for k, v in load_file(next_model).items())):
            raise RuntimeError("PPO update or optimizer resume failed")
        return counts, metrics, output

    ppo_counts, ppo_metrics, output = ppo_cycle(ppo, seeds[1], 4, "ppo-update")
    resumed_counts, resumed_metrics, _ = ppo_cycle(output / "model.safetensors", seeds[3], 2,
                                                   "ppo-resumed", output / "optimizer.pt")
    return {
        "strategist_replays": imported["validFiles"], "strategist_moves": imported["trainingSamples"],
        "world": {"games": len(paths), "turns": len(corpus.turns), "moves": len(moves),
                  "forks": len(forks), "plan_requests": dispatch["plan_requests"],
                  "actor_requests": dispatch["actor_requests"], "mixed_batches": dispatch["mixed_dispatches"],
                  "parity": graph_parity, "training": graph_metrics,
                  "refreshed_moves": len(refreshed_corpus.moves)},
        "ppo": {"counts": ppo_counts, "parity": ppo_metrics["behavior_parity"],
                "updates": ppo_metrics["updates"], "resumed_counts": resumed_counts,
                "resumed_parity": resumed_metrics["behavior_parity"],
                "resumed_updates": resumed_metrics["updates"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collector", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--importer", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--scratch", type=Path, help="Keep the smoke artifacts in this new directory")
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        if args.scratch:
            args.scratch = args.scratch.resolve()
            args.scratch.mkdir(parents=True)
            result = smoke(args, args.scratch)
        else:
            with tempfile.TemporaryDirectory(prefix="polyfish-collector-smoke-") as work:
                result = smoke(args, Path(work))
    except subprocess.CalledProcessError as error:
        print(error.stdout, file=sys.stderr)
        print(error.stderr, file=sys.stderr)
        raise
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
