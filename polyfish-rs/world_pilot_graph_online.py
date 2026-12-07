"""Train the structured world model once over an online collection round."""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch

from world_pilot_graph import SCHEMA
from world_pilot_graph_data import Corpus
from world_pilot_graph_input import INPUT_SCHEMA, make_model
from world_pilot_graph_train import binary_mask, checked_loss_value, proposal_loss, round_loss, sample_cycle, update_ema


ARM = "units256"
HORIZON = "own"


def train(args):
    start = time.monotonic()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = make_model(ARM, HORIZON).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007)
    total_updates = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (state["schema"], state["input_schema"], state["arm"], state["horizon"], state["latent"]) != (
                SCHEMA, INPUT_SCHEMA, ARM, HORIZON, model.latent):
            raise ValueError("incompatible online graph checkpoint")
        model.load_state_dict(state["state"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        total_updates = state["updates"]

    masks = binary_mask(device)
    rng = random.Random(args.seed + total_updates)
    paths = sorted(args.data.glob("*.jsonl.gz"))
    if not paths:
        raise ValueError(f"no complete graph games in {args.data}")
    rng.shuffle(paths)
    metrics = dict(games=len(paths), moves=0, turns=0, ranking_roots=0, updates=0)
    pretrain = 30 if args.resume is None else 0
    def stream_rng():
        return random.Random(rng.getrandbits(64)) if args.independent_sampling else rng

    for start_index in range(0, len(paths), args.chunk_games):
        corpus = Corpus(paths[start_index:start_index + args.chunk_games], train_only=True)
        turns, moves, groups = corpus.parts("train")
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
                              is_pretraining, 0.0, train_action_forks=True)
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
    temp = args.output.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    temp.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--independent-sampling", action="store_true")
    parser.add_argument("--chunk-games", type=int, default=8)
    parser.add_argument("--max-updates", type=int, default=0, help="Limit one chunk for a smoke test")
    parser.add_argument("--seed", type=int, default=31602)
    args = parser.parse_args()
    if min(args.batch, args.chunk_games) < 1 or args.max_updates < 0:
        parser.error("invalid training batch or budget")
    train(args)


if __name__ == "__main__":
    main()
