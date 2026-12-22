"""Compare all orders with just the first on held-out moves serving later spatial orders."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch

from world_pilot_graph_train import grouped_nll
from world_pilot_portfolio_model import MAX_ORDERS, SAVE_FOR_TECH
from world_pilot_portfolio_train import game_turns, load_portfolio, policy_scores, trace_paths, unpack_frames
from world_pilot_sequence_metrics import paired_rate


@torch.inference_mode()
def evaluate(model, heldout, device, limit):
    examples = []
    rng = random.Random(901)
    for seed, path in trace_paths(heldout):
        eligible = []
        for row in game_turns(path, seed):
            selected = row["selected"]
            if len(selected) < 2:
                continue
            orders = [row["candidates"][idx] for idx in selected]
            for move in row["moves"]:
                served = move["served"]
                if (served is not None and served > 0 and orders[served][0] != SAVE_FOR_TECH
                        and move["active"][served] and row["completed"][served]):
                    eligible.append((seed, row["start"], orders, move))
        examples.extend(rng.sample(eligible, min(len(eligible), limit)))
    if not examples:
        raise ValueError("the panel has no moves serving a completed non-first spatial order")

    scores = {"first_only": defaultdict(lambda: [0, 0]), "all_orders": defaultdict(lambda: [0, 0])}
    nll = {variant: 0. for variant in scores}
    for begin in range(0, len(examples), 16):
        group = examples[begin:begin + 16]
        start = unpack_frames([root for _, root, _, _ in group], device)
        current = unpack_frames([move["before"] for _, _, _, move in group], device)
        h, z, _ = model.core.encode_packed(torch.cat((start, current)))
        start_h, move_h = h.split(len(group))
        start_z, move_z = z.split(len(group))
        orders = torch.tensor([orders + [[0, 0, 0]] * (MAX_ORDERS - len(orders))
                               for _, _, orders, _ in group], dtype=torch.long, device=device)
        slots = torch.arange(MAX_ORDERS, device=device).unsqueeze(0)
        sizes = torch.tensor([len(orders) for _, _, orders, _ in group], device=device)
        valid = slots < sizes.unsqueeze(1)
        active = torch.tensor([move["active"] + [False] * (MAX_ORDERS - len(move["active"]))
                               for _, _, _, move in group], dtype=torch.bool, device=device)
        samples = [(i, move, move["legal"][move["chosen"]], None) for i, (_, _, _, move) in enumerate(group)]
        for variant in scores:
            mask = valid if variant == "all_orders" else valid & (slots == 0)
            _, targets, _, _ = model.forecast(start_h, start_z, orders, mask)
            logits, legal, targets_rows = policy_scores(
                model, move_h, move_z, orders, mask & active, targets, samples, device)
            best = logits.masked_fill(~legal, -torch.inf).argmax(1, keepdim=True)
            correct = targets_rows.gather(1, best).flatten().tolist()
            nll[variant] += float(grouped_nll(logits, legal, targets_rows).sum())
            for (seed, _, _, _), hit in zip(group, correct, strict=True):
                counts = scores[variant][seed]
                counts[0] += int(hit)
                counts[1] += 1
    witnessed_slots = Counter(move["served"] + 1 for _, _, _, move in examples)
    return {"moves": len(examples), "moves_by_spatial_order_slot": dict(sorted(witnessed_slots.items())),
            "paired_top1": paired_rate(scores["first_only"], scores["all_orders"]),
            "mean_nll": {variant: value / len(examples) for variant, value in nll.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--moves-per-map", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, _ = load_portfolio(args.checkpoint, args.device)
    result = evaluate(model, args.validation_data, torch.device(args.device), args.moves_per_map)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
