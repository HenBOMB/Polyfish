"""Compare padded and legal-only scoring on the same saved A1 training batches."""

import argparse
import copy
import json
import random
import sys
import time
from collections import defaultdict
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import world_pilot_graph_train as trainer
from world_pilot_graph import BOARD, NODES
from world_pilot_graph_data import Corpus
from world_pilot_graph_input import make_model
from world_pilot_graph_online import ARM, HORIZON, configure_graph


class Profile:
    def __init__(self, device, enabled):
        self.synchronize = torch.mps.synchronize if device.type == "mps" else lambda: None
        self.enabled = enabled
        self.seconds = defaultdict(float)

    @contextmanager
    def stage(self, name):
        if self.enabled:
            self.synchronize()
            begin = time.monotonic()
            yield
            self.synchronize()
            self.seconds[name] += time.monotonic() - begin
        else:
            yield

    def wrap(self, obj, method, name):
        original = getattr(obj, method)

        def timed(*args, **kwargs):
            with self.stage(name):
                return original(*args, **kwargs)

        return patch.object(obj, method, timed)


def load_batches(args, total_updates):
    paths = sorted(args.data.glob("*.jsonl.gz"))
    rng = random.Random(args.seed + total_updates)
    rng.shuffle(paths)
    start = time.monotonic()
    corpus = Corpus(paths[:args.chunk_games], train_only=True, compact_graph=args.graph_comparison)
    parse_seconds = time.monotonic() - start
    turns, moves, groups = corpus.parts("train")
    groups = [group for group in groups if len({row["result"] for row in group}) > 1]
    rng.shuffle(moves)
    turn_batches = trainer.sample_cycle(turns, args.batch, random.Random(rng.getrandbits(64)))
    rng.getrandbits(64)  # The resumed online driver reserves a stream for reconstruction batches.
    group_batches = trainer.sample_cycle(groups, max(1, args.batch // 2), random.Random(rng.getrandbits(64))) if groups else None
    batches = []
    for begin in range(0, len(moves), 2 * args.batch):
        batches.append((next(turn_batches), moves[begin:begin + 2 * args.batch],
                        next(group_batches) if group_batches is not None else []))
        if len(batches) == args.steps + args.warmup:
            break
    if len(batches) < args.steps + args.warmup:
        raise ValueError(f"first chunk has only {len(batches)} updates")
    return batches, parse_seconds, len(turns), len(moves), corpus.graph_limits()


def run(state, batches, device, warmup, compact, detailed, graph_limits, spread_missing_edges,
        policy_alignment=0):
    model = make_model(ARM, HORIZON).to(device)
    model.load_state_dict(state["state"])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema.load_state_dict(state["ema"])
    configure_graph(model, ema, graph_limits, spread_missing_edges)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007)
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    masks = trainer.binary_mask(device)
    profile = Profile(device, detailed)
    with ExitStack() as stack:
        for obj, method, name in (
            (trainer, "turn_batch", "turn_batch"), (trainer, "move_batch", "move_batch"),
            (model, "encode_packed", "online_encode"), (ema, "encode_packed", "ema_encode"),
            (model, "score_actors", "actor_scores"), (model, "slow", "slow"),
            (model, "fast_state", "fast_state"), (trainer, "decoder_loss", "decoder"),
        ):
            if detailed:
                stack.enter_context(profile.wrap(obj, method, name))
        losses = []
        for i, (turns, moves, groups) in enumerate(batches):
            if i == warmup:
                profile.synchronize()
                start = time.monotonic()
                profile.seconds.clear()
            with profile.stage("forward"):
                loss = trainer.round_loss(model, ema, turns, moves, masks, device, False, 0.0,
                                          train_action_forks=True, compact_policy=compact,
                                          policy_alignment=policy_alignment)
                if groups:
                    loss = loss + 0.25 * trainer.proposal_loss(model, groups, device)
                loss_value = trainer.checked_loss_value(loss, i + 1)
            with profile.stage("backward"):
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
            if i == 0:
                grads = {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters()
                         if p.grad is not None}
            with profile.stage("clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            with profile.stage("optimizer"):
                optimizer.step()
            with profile.stage("ema_update"):
                trainer.update_ema(ema, model, decay=.95)
            losses.append(loss_value)
        profile.synchronize()
    count = len(batches) - warmup
    return {"seconds_per_update": (time.monotonic() - start) / count,
            "stage_seconds_per_update": {name: value / count for name, value in profile.seconds.items()},
            "first_loss": losses[0], "last_loss": losses[-1]}, grads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--chunk-games", type=int, default=8)
    parser.add_argument("--seed", type=int, default=31602)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--detailed", action="store_true", help="Synchronize named forward and update stages")
    parser.add_argument("--graph-comparison", action="store_true", help="Also measure compact graphs and spread missing edges")
    parser.add_argument("--policy-alignment", type=int, default=0,
                        help="Also test this compact score alignment when comparing graph modes")
    args = parser.parse_args()
    if min(args.batch, args.chunk_games, args.steps, args.warmup) < 1 or args.policy_alignment < 0:
        parser.error("batch, chunk games, steps and warmup must be positive and alignment nonnegative")
    if args.policy_alignment and not args.graph_comparison:
        parser.error("--policy-alignment requires --graph-comparison")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    state = torch.load(args.resume, map_location="cpu", weights_only=True)
    batches, corpus_seconds, turns, moves, limits = load_batches(args, state["updates"])
    lengths = [[len(row["plies"][index]["legal"]) for row, index in batch] for _, batch, _ in batches[args.warmup:]]
    report = {"device": args.device, "corpus_seconds": corpus_seconds, "chunk_turns": turns, "chunk_moves": moves,
              "updates": args.steps, "legal_codes": sum(map(sum, lengths)),
              "padded_codes": sum(len(batch) * max(batch) for batch in lengths)}
    modes = [("padded", False, (NODES, BOARD), False), ("compact", True, (NODES, BOARD), False)]
    if args.graph_comparison:
        modes.extend([("spread_edges", True, (NODES, BOARD), True), ("compact_graph", True, limits, True)])
        if args.policy_alignment:
            modes.append(("aligned_graph", True, limits, True))
        report["chunk_graph_limits"] = limits
    for name, compact, graph_limits, spread_missing_edges in modes:
        alignment = args.policy_alignment if name == "aligned_graph" else 0
        gross, grads = run(state, batches, device, args.warmup, compact, False, graph_limits,
                           spread_missing_edges, alignment)
        report[name] = gross
        if args.detailed:
            stages, _ = run(state, batches, device, args.warmup, compact, True, graph_limits,
                            spread_missing_edges, alignment)
            report[name]["stage_seconds_per_update"] = stages["stage_seconds_per_update"]
        if name == "padded":
            expected = grads
            continue
        assert expected.keys() == grads.keys()
        for parameter in expected:
            torch.testing.assert_close(grads[parameter], expected[parameter], atol=1e-5, rtol=2e-4,
                                       msg=lambda message: f"{name}/{parameter}: {message}")
        gross["first_gradient_max_abs"] = max((value - grads[key]).abs().max().item() for key, value in expected.items())
        gross["first_loss_abs_delta"] = abs(report["padded"]["first_loss"] - gross["first_loss"])
        if gross["first_loss_abs_delta"] > 1e-5:
            raise AssertionError(f"{name}: first loss changed by {gross['first_loss_abs_delta']}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
