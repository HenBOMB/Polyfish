"""Train the structured world model once over an online collection round."""

import argparse
import copy
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from world_pilot_graph import SCHEMA
from world_pilot_graph_data import Corpus
from world_pilot_graph_input import INPUT_SCHEMA, make_model
from world_pilot_graph_train import binary_mask, checked_loss_value, proposal_loss, round_loss, sample_cycle, update_ema
from world_pilot_root_online import ROOT, data_identity, fit_round, sha256


ARM = "units256"
HORIZON = "own"


def root_config(args, previous):
    settings = previous.get("root_training") or {}
    if args.root_proposal is None and settings.get("proposal"):
        args.root_proposal = Path(settings["proposal"])
    if args.root_engine is None:
        args.root_engine = Path(settings.get("engine", ROOT / "target/profiling/world_pilot"))
    if args.root_epochs is None:
        args.root_epochs = settings.get("epochs", 4)
    if args.root_proposal is not None:
        args.root_proposal = args.root_proposal.resolve()
        args.root_engine = args.root_engine.resolve()
        for path in (args.root_proposal, args.root_engine):
            if not path.is_file():
                raise FileNotFoundError(f"root ranking round needs {path}")


def report_ranking(args, paths, inputs, previous_digest):
    report = fit_round(args, paths, inputs, previous_digest)
    print(json.dumps({"root_training": report["status"], "root_output": report["output"],
                      **{key: report[key] for key in ("train_pairs", "selected_epoch", "reason") if key in report}}),
          flush=True)


def load_chunks(paths, chunk_games, prefetch, compact_graph):
    def read(chunk):
        start = time.monotonic()
        corpus = Corpus(chunk, train_only=True, compact_graph=compact_graph)
        return corpus, time.monotonic() - start

    def take(pending):
        start = time.monotonic()
        corpus, parse_seconds = pending.result()
        return corpus, parse_seconds, time.monotonic() - start

    chunks = iter(paths[begin:begin + chunk_games] for begin in range(0, len(paths), chunk_games))
    if not prefetch:
        for chunk in chunks:
            corpus, seconds = read(chunk)
            yield corpus, seconds, seconds
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(read, next(chunks))
        for chunk in chunks:
            loaded = take(pending)
            pending = pool.submit(read, chunk)
            yield loaded
            del loaded
        yield take(pending)


def configure_graph(model, ema, limits, spread_missing_edges):
    for encoder in (model, ema):
        encoder.graph_node_limit, encoder.unit_node_limit = limits
        for layer in encoder.graph_layers:
            layer.spread_missing_edges = spread_missing_edges


def train(args):
    start = time.monotonic()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = make_model(ARM, HORIZON).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007)
    total_updates = 0
    paths = sorted(args.data.glob("*.jsonl.gz"))
    if not paths:
        raise ValueError(f"no complete graph games in {args.data}")
    state = {}
    previous_digest = None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (state["schema"], state["input_schema"], state["arm"], state["horizon"], state["latent"]) != (
                SCHEMA, INPUT_SCHEMA, ARM, HORIZON, model.latent):
            raise ValueError("incompatible online graph checkpoint")
        model.load_state_dict(state["state"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        total_updates = state["updates"]
        previous_digest = sha256(args.resume)
    root_config(args, state)

    masks = binary_mask(device)
    rng = random.Random(args.seed + total_updates)
    inputs = data_identity(paths) if args.root_proposal else None
    rng.shuffle(paths)
    metrics = dict(games=len(paths), moves=0, turns=0, ranking_roots=0, updates=0,
                   corpus_parse_seconds=0., corpus_wait_seconds=0.)
    pretrain = 30 if args.resume is None else 0
    def stream_rng():
        return random.Random(rng.getrandbits(64)) if args.independent_sampling else rng

    training_paths = paths[:args.chunk_games] if args.max_updates else paths
    for corpus, parse_seconds, wait_seconds in load_chunks(
            training_paths, args.chunk_games, not args.no_corpus_prefetch, not args.padded_graph):
        metrics["corpus_parse_seconds"] += parse_seconds
        metrics["corpus_wait_seconds"] += wait_seconds
        limits = corpus.graph_limits()
        configure_graph(model, ema, limits, not args.padded_graph)
        turns, moves, groups = corpus.parts("train")
        if args.root_proposal is None and any(row.get("goal_executor") == "a1" for row in turns):
            raise ValueError("A1 self-play requires --root-proposal or POLYFISH_LATENT_PROPOSAL for root ranking")
        groups = [group for group in groups if len({row["result"] for row in group}) > 1]
        metrics["turns"] += len(turns)
        metrics["ranking_roots"] += len(groups)
        rng.shuffle(moves)
        turn_batches = sample_cycle(turns, args.batch, stream_rng())
        reconstruction_batches = sample_cycle(moves, args.batch * 2, stream_rng())
        group_batches = sample_cycle(groups, max(1, args.batch // 2), stream_rng()) if groups else None
        before = metrics["updates"]
        batch_indices = [(True, 0)] * pretrain + [
            (False, begin) for begin in range(0, len(moves), 2 * args.batch)
        ]
        for is_pretraining, begin in batch_indices:
            batch = next(reconstruction_batches) if is_pretraining else moves[begin:begin + 2 * args.batch]
            loss = round_loss(model, ema, next(turn_batches), batch, masks, device,
                              is_pretraining, 0.0, train_action_forks=True,
                              compact_policy=not (args.padded_policy or is_pretraining),
                              policy_alignment=args.policy_alignment)
            if group_batches is not None and not is_pretraining:
                loss = loss + 0.25 * proposal_loss(model, next(group_batches), device)
            loss_value = checked_loss_value(loss, total_updates + metrics["updates"] + 1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            update_ema(ema, model, decay=.95)
            metrics["updates"] += 1
            if not is_pretraining:
                metrics["moves"] += len(batch)
            if args.max_updates and metrics["updates"] - before >= args.max_updates:
                break
        pretrain = 0
        print(json.dumps({**metrics, "loss": loss_value, "seconds": time.monotonic() - start}), flush=True)
        del corpus, turns, moves, groups, turn_batches, reconstruction_batches, group_batches, batch
        if args.max_updates:
            break

    checkpoint = {"schema": SCHEMA, "input_schema": INPUT_SCHEMA, "arm": ARM,
                  "horizon": HORIZON, "latent": model.latent, "state": model.cpu().state_dict(),
                  "ema": ema.cpu().state_dict(), "optimizer": optimizer.state_dict(),
                  "updates": total_updates + metrics["updates"]}
    if inputs is not None:
        checkpoint["root_training"] = {"games": inputs, "parent_sha256": previous_digest,
                                       "parent": str(args.resume.resolve()) if args.resume else None,
                                       "engine": str(args.root_engine), "proposal": str(args.root_proposal),
                                       "epochs": args.root_epochs, "seed": args.seed}
    temp = args.output.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    temp.replace(args.output)
    if inputs is not None:
        report_ranking(args, paths, inputs, previous_digest)


def finish_root_round(args):
    checkpoint = torch.load(args.output, map_location="cpu", weights_only=True)
    settings = checkpoint.get("root_training")
    if settings is None:
        raise ValueError("checkpoint has no recorded online root round")
    root_config(args, checkpoint)
    args.seed = settings.get("seed", args.seed)
    args.resume = Path(settings["parent"]) if settings["parent"] else None
    paths = sorted(args.data.glob("*.jsonl.gz"))
    inputs = data_identity(paths)
    if inputs != settings["games"]:
        raise ValueError("root-only retry needs the original complete round shards")
    report_ranking(args, paths, inputs, settings["parent_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--root-engine", type=Path, help="Metal world_pilot binary for exact A1 replays")
    parser.add_argument("--root-proposal", type=Path, default=os.environ.get("POLYFISH_LATENT_PROPOSAL"),
                        help="native A1 proposal safetensors, inherited by later rounds")
    parser.add_argument("--root-epochs", type=int, help="ranking epochs per round (default: 4)")
    parser.add_argument("--root-only", action="store_true", help="finish root fitting for an existing round checkpoint")
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--independent-sampling", action="store_true")
    parser.add_argument("--chunk-games", type=int, default=8)
    parser.add_argument("--no-corpus-prefetch", action="store_true", help="Load each training chunk in order on the main thread")
    parser.add_argument("--padded-policy", action="store_true", help="Include padding in policy scoring for comparison")
    parser.add_argument("--policy-alignment", type=int,
                        help="Round compact actor work to this many lanes (512 on MPS, 0 on CPU)")
    parser.add_argument("--padded-graph", action="store_true", help="Use the full graph shapes for comparison")
    parser.add_argument("--max-updates", type=int, default=0, help="Limit one chunk for a smoke test")
    parser.add_argument("--seed", type=int, default=31602)
    args = parser.parse_args()
    if args.policy_alignment is None:
        args.policy_alignment = 512 if args.device == "mps" else 0
    if min(args.batch, args.chunk_games) < 1 or min(args.max_updates, args.policy_alignment) < 0 or (
            args.root_epochs is not None and args.root_epochs < 1):
        parser.error("invalid training batch or budget")
    (finish_root_round if args.root_only else train)(args)


if __name__ == "__main__":
    main()
