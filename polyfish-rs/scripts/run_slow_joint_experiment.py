"""Compare EMA and joint slow-encoder supervision on a fixed exact-fork corpus."""

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from world_pilot_graph import SCHEMA
from world_pilot_graph_data import Corpus
from world_pilot_graph_input import INPUT_SCHEMA, make_model
from world_pilot_graph_train import (
    binary_mask, checked_loss_value, proposal_loss, round_loss, sample_cycle, update_ema,
)
from world_pilot_sigreg import SlowObjective
from world_pilot_slow_eval import evaluate, paired_interval

ARMS = ("ema", "ema_sigreg", "joint_sigreg")


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def announce(data):
    print(json.dumps(data, allow_nan=False), flush=True)


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def save_model(path, model, ema, optimizer, updates):
    torch.save({
        "schema": SCHEMA, "input_schema": INPUT_SCHEMA, "arm": "units256",
        "horizon": "own", "latent": model.latent, "updates": updates,
        "state": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
    }, path)


def data_stats(parts):
    turns, moves, groups = parts
    return {
        "maps": len({row["seed"] for row in turns}),
        "turn_records": len(turns),
        "move_records": len(moves),
        "fork_roots": len(groups),
        "distinct_outcome_roots": sum(len({r["result"] for r in group}) > 1 for group in groups),
    }


def fit(model, train, args, device, *, arm=None):
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train_turns, train_moves, train_groups = train
    groups = [g for g in train_groups if len({r["result"] for r in g}) > 1]
    batch_count = args.warmup if arm is None else args.updates
    sampler_base = args.seed + (100 if arm is None else 200)
    turns = sample_cycle(train_turns, args.batch, random.Random(sampler_base + 1))
    moves = sample_cycle(train_moves, args.batch * 2, random.Random(sampler_base + 2))
    forks = sample_cycle(groups, max(1, args.batch // 2), random.Random(sampler_base + 3))
    objective = None
    if arm in ("ema_sigreg", "joint_sigreg"):
        objective = SlowObjective(arm == "joint_sigreg", args.sigreg_weight,
                                  args.seed + 300, args.sigreg_slices)
    components = {}
    window = []
    history = []
    mask = binary_mask(device)
    model.train()
    sync(device)
    start = time.monotonic()
    for step in range(1, batch_count + 1):
        loss = round_loss(model, ema, next(turns), next(moves), mask, device,
                          arm is None, 0.0, train_action_forks=True,
                          slow_objective=objective, metrics=components)
        if arm is not None and groups:
            loss = loss + .25 * proposal_loss(model, next(forks), device)
        checked_loss_value(loss, f"{arm or 'warmup'}/{step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
        optimizer.step()
        update_ema(ema, model, decay=.95)
        window.append(torch.stack((loss.detach(), *components.values())))
        if step % 50 == 0 or step == batch_count:
            sync(device)
            means = torch.stack(window).mean(0).cpu().tolist()
            row = dict(zip(("loss", *components), means))
            row.update({"arm": arm or "warmup", "update": step, "seconds": time.monotonic() - start})
            announce(row)
            history.append(row)
            window.clear()
    sync(device)
    return ema, optimizer, {"seconds": time.monotonic() - start, "updates": batch_count, "losses": history}


def run(args):
    device = torch.device(args.device)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    paths = sorted(args.fork_data.glob("*.jsonl.gz"))
    corpus = Corpus(paths)
    stats = {part: data_stats(corpus.parts(part)) for part in corpus.split}
    # Refuse to run a planning comparison with no observed outcome discrimination.
    if min(stats[part]["distinct_outcome_roots"] for part in corpus.split) < 5:
        raise ValueError(f"too few distinct-outcome forks in a split: {stats}")
    announce({"data": stats, "updates_per_arm": args.updates, "warmup": args.warmup})
    write_json(args.output / "split.json", corpus.split)
    report = {
        "corpus": str(args.fork_data), "data": stats, "fixed_outcome_labels": "terminal W/D/L",
        "device": str(device), "seed": args.seed, "batch": args.batch,
        "learning_rate": args.lr, "sigreg_weight": args.sigreg_weight,
        "sigreg_slices": args.sigreg_slices, "arms": {},
    }
    args.output.joinpath("corpus_sha256.txt").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in paths))
    torch.manual_seed(args.seed)
    train = corpus.parts("train")
    base = make_model("units256", "own").to(device)
    _, _, report["warmup"] = fit(base, train, args, device)
    starting = copy.deepcopy(base.state_dict())
    torch.save(starting, args.output / "shared_initial_state.pt")

    for arm in ARMS:
        model = make_model("units256", "own").to(device)
        model.load_state_dict(starting)
        ema, optimizer, training = fit(model, train, args, device, arm=arm)
        save_model(args.output / f"{arm}.pt", model, ema, optimizer, args.updates)
        report["arms"][arm] = {
            "training": training,
            "validation": evaluate(model, corpus.parts("validation")[2], device),
        }
        write_json(args.output / "report.json", report)
        announce({arm: {k: v for k, v in report["arms"][arm]["validation"].items() if k != "roots_data"}})

    for arm in ARMS:
        model = make_model("units256", "own").to(device)
        state = torch.load(args.output / f"{arm}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["state"])
        report["arms"][arm]["test"] = evaluate(model, corpus.parts("test")[2], device)
    report["comparisons"] = {}
    for arm, control in (("ema_sigreg", "ema"), ("joint_sigreg", "ema"), ("joint_sigreg", "ema_sigreg")):
        test, base = (report["arms"][name]["test"] for name in (arm, control))
        report["comparisons"][f"{arm}_vs_{control}"] = {
            f"{key}{suffix}": paired_interval(test, base, key, distinct=bool(suffix))
            for key in ("predicted_regret", "exact_regret") for suffix in ("", "_distinct")
        }
    write_json(args.output / "report.json", report)
    announce({"test": {arm: {k: v for k, v in report["arms"][arm]["test"].items() if k != "roots_data"}
                       for arm in ARMS}, "comparisons": report["comparisons"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fork-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--sigreg-weight", type=float, default=.1)
    parser.add_argument("--sigreg-slices", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.0007)
    parser.add_argument("--seed", type=int, default=31602)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if min(args.updates, args.batch, args.sigreg_slices) <= 0 or args.warmup < 0:
        parser.error("expected positive budget and a nonnegative warmup")
    run(args)


if __name__ == "__main__":
    main()
