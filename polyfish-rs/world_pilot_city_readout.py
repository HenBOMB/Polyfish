"""Improve the city forecast readout on real successor embeddings."""

import argparse
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from world_pilot_bottom_up import ARM, Readout, batches, load_checkpoint, load_part, split_seeds
from world_pilot_city_head import CityRefinement, SCHEMA, city_logits as logits
from world_pilot_fast_experiment import focus, preserve_unchanged_loss
from world_pilot_fast_star import mixed_batches
from world_pilot_graph import MAP, VISIBILITY
from world_pilot_graph_data import stack
from world_pilot_graph_input import make_model
from world_pilot_graph_train import board, checked_loss_value
from world_pilot_star_readout import directory_seeds

@dataclass
class CityStates:
    h: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    known: torch.Tensor

    def at(self, indices):
        return CityStates(self.h[indices], self.before[indices], self.after[indices], self.known[indices])


@torch.no_grad()
def cache(model, roots, device, *, paired=False):
    states = []
    boards = 0

    def transitions():
        nonlocal boards
        for root in roots:
            if len(root.after) < (2 if paired else 1):
                continue
            boards += 1
            yield from ((root.before, after) for after in root.after)

    source = transitions()
    while chunk := tuple(itertools.islice(source, 64)):
        before, after = zip(*chunk)
        x, _, _ = stack(after, device)
        h, _, _ = model.encode_packed(x)
        start_obs = torch.from_numpy(np.stack([frame[0][:MAP] for frame in before])).to(device)
        start = board(start_obs)
        target = board(x)
        known = (start[:, VISIBILITY] > .5) & (target[:, VISIBILITY] > .5)
        states.append((h, start[:, 31].long().remainder(3), target[:, 31].long().remainder(3), known))
    if not states:
        raise ValueError("no eligible city training samples")
    return CityStates(*(torch.cat(parts) for parts in zip(*states))), boards


@torch.no_grad()
def measure(readout, adapter, panel):
    totals = {"real_changes": 0, "correct_changes": 0, "false_edits": 0, "predicted_edits": 0,
              "real_cities": 0, "correct_city_owners": 0, "predicted_cities": 0,
              "false_empty_to_city": 0, "known_tiles": 0}
    for ids in batches(torch.arange(len(panel.h), device=panel.h.device), 128):
        data = panel.at(ids)
        guessed = logits(readout, adapter, data.h).argmax(1)
        changed = (data.before != data.after) & data.known
        edited = (guessed != data.before) & data.known
        correct = guessed == data.after
        actual_city = (data.after != 0) & data.known
        false = edited & ~changed
        values = (changed, changed & correct, false, edited, actual_city, actual_city & correct,
                  (guessed != 0) & data.known, false & (data.after == 0), data.known)
        for key, mask in zip(totals, values):
            totals[key] += int(mask.sum().item())
    tp, actual, predicted = (totals[k] for k in ("correct_changes", "real_changes", "predicted_edits"))
    owners = totals["correct_city_owners"]
    return {**totals, "moves": len(panel.h), "city_change_f1": 2 * tp / max(1, actual + predicted),
            "city_owner_precision": owners / max(1, totals["predicted_cities"]),
            "city_owner_recall": owners / max(1, totals["real_cities"])}


def rank(metrics):
    return metrics["correct_changes"], -metrics["false_edits"], metrics["city_owner_precision"]


def fit(readout, train, original_moves, validation, args, weight):
    adapter = CityRefinement(train.h.size(1)).to(args.device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=.0001)
    samples = mixed_batches(original_moves, len(train.h), args.batch)
    best, selected, history, window = None, None, [], []
    started = time.monotonic()
    for step in range(1, args.updates + 1):
        ids = torch.as_tensor(next(samples), device=args.device)
        data = train.at(ids)
        error = F.cross_entropy(logits(readout, adapter, data.h), data.after, reduction="none")
        loss = .35 * focus(error, data.before != data.after, data.known, preserve=4.)
        if weight:
            loss = loss + weight * preserve_unchanged_loss(error, data.before, data.after, data.known)
        window.append(checked_loss_value(loss, step))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % args.eval_every and step != args.updates:
            continue
        metrics = measure(readout, adapter, validation)
        history.append({"updates": step, "training_loss": sum(window) / len(window), "validation": metrics,
                        "seconds": time.monotonic() - started})
        window.clear()
        score = rank(metrics)
        if best is None or score > best:
            best = score
            selected = {"updates": step, "state": {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}}
        print(json.dumps({"preservation_weight": weight, **history[-1]}), flush=True)
    adapter.load_state_dict(selected["state"])
    name = f"preservation_{weight}" if weight else "matched_control"
    path = args.output / f"{name}.pt"
    torch.save({"schema": SCHEMA, "channels": train.h.size(1),
                "encoder_checkpoint": str(args.representation), "preservation_weight": weight, **selected}, path)
    return name, adapter, {"training_curve": history, "selected_updates": selected["updates"],
                           "validation": measure(readout, adapter, validation), "checkpoint": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--fresh-forks", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--representation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=float, nargs="+", default=[.3, 1.])
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch < 4 or min(args.updates, args.eval_every) < 1:
        parser.error("require positive update and evaluation intervals and a batch of at least four")
    if any(not math.isfinite(w) or w <= 0 for w in args.weights) or len(set(args.weights)) != len(args.weights):
        parser.error("preservation weights must be distinct positive numbers")
    seeds = split_seeds(args.split)
    fresh = directory_seeds(args.fresh_forks)
    if not fresh or set(fresh) & set(itertools.chain.from_iterable(seeds.values())):
        raise ValueError("fresh maps must be disjoint from the original split")

    args.output.mkdir(parents=True, exist_ok=False)
    model = make_model(ARM, "own").to(args.device).eval().requires_grad_(False)
    readout = Readout().to(args.device).eval().requires_grad_(False)
    load_checkpoint(args.representation, model, readout, args.device)
    frozen = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in (model, readout)]
    started = time.monotonic()
    original_moves = 0

    def training_roots():
        nonlocal original_moves
        for row in load_part(args.forks, seeds["train"]):
            original_moves += len(row.after)
            yield row
        yield from load_part(args.fresh_forks, fresh)

    train, train_boards = cache(model, training_roots(), args.device)
    validation, val_boards = cache(model, load_part(args.forks, seeds["validation"]), args.device, paired=True)
    print(json.dumps({"train_moves": len(train.h), "train_boards": train_boards,
                      "validation_boards": val_boards, "validation": measure(readout, None, validation),
                      "cache_seconds": time.monotonic() - started}), flush=True)
    adapters = {}
    arms = {}
    for weight in (0., *args.weights):
        name, adapter, report = fit(readout, train, original_moves, validation, args, weight)
        adapters[name], arms[name] = adapter, report
    winner = max((name for name in arms if name != "matched_control"), key=lambda n: rank(arms[n]["validation"]))
    train_moves = len(train.h)
    del train, validation
    test, test_boards = cache(model, load_part(args.forks, seeds["test"]), args.device, paired=True)
    for name, adapter in adapters.items():
        arms[name]["test"] = measure(readout, adapter, test)
    for module, snapshot in zip((model, readout), frozen):
        if any(not torch.equal(v.detach().cpu(), snapshot[k]) for k, v in module.state_dict().items()):
            raise ValueError("frozen encoder or decoder changed")
    report = {"selected": winner, "train_moves": train_moves, "train_boards": train_boards,
              "test_moves": len(test.h), "test_boards": test_boards, "test_maps": len(seeds["test"]),
              "frozen_verified": True, "original_test": measure(readout, None, test), "arms": arms,
              "seconds": time.monotonic() - started}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"selected": winner, "original": report["original_test"],
                      "test": arms[winner]["test"]}), flush=True)


if __name__ == "__main__":
    main()
