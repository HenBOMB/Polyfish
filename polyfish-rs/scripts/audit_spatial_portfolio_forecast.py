"""Decode saved five-turn forecasts and compare to their realized Rust endpoints."""

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path

import torch

from evaluate_portfolio_commitments import FACT_SCALES, load_panel
from portfolio_hierarchy import Hierarchy, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_spatial_portfolio_endpoint import (
    TILE_CHANNELS, endpoint_readout_loss, load_dataset, load_fit, predict, replace_exact, tile_labels,
)
from world_pilot_graph import BOARD, OBS
from world_pilot_portfolio_train import load_portfolio, unpack_frames

SEMANTICS = {"own_unit": 0, "enemy_unit": 1, "city": 8, "village": 9}


@dataclass(frozen=True)
class Cases:
    exact: torch.Tensor
    predicted: torch.Tensor
    shuffled: torch.Tensor
    labels: torch.Tensor
    visible: torch.Tensor
    facts: torch.Tensor
    start: torch.Tensor
    start_visible: torch.Tensor
    start_economy: torch.Tensor
    live: torch.Tensor
    maps: set[int]


@torch.no_grad()
def cases(split, paths, source, ranker, network, actor, coarse, fitted):
    dataset = load_dataset(split, paths, source, ranker, network, actor, coarse)
    encoder, _, forecast = fitted
    panel = replace_exact(encoder, dataset)
    indices = panel.indices[:, None, :].expand(-1, 2, -1)
    exact = panel.exact.gather(2, indices[..., None].expand(-1, -1, -1, panel.exact.size(-1)))
    estimated = predict(forecast, dataset, panel).predicted
    by_endpoint = estimated[:, None].expand_as(exact)
    shuffled = by_endpoint.roll(1, dims=2)
    slots = torch.zeros_like(dataset.present, dtype=torch.long)
    slots[dataset.present] = torch.arange(len(dataset.features.facts))
    selected = slots.gather(2, indices).flatten()
    rows = load_panel(paths[0] / f"{split}.jsonl.gz")
    if [row["seed"] for row in rows] != panel.seeds:
        raise ValueError("the starting observations did not align with the endpoints")
    start = unpack_frames([row["packed"] for row in rows], "cpu")
    tiles, visible = tile_labels(start)
    economy = start[:, OBS + 4:OBS + 8] * start.new_tensor([30, 20, 10, 20])
    examples_per_root = indices.size(1) * indices.size(2)
    return Cases(exact.flatten(0, 2), by_endpoint.flatten(0, 2), shuffled.flatten(0, 2),
                 dataset.features.tiles[selected], dataset.features.visible[selected], dataset.features.facts[selected],
                 tiles.repeat_interleave(examples_per_root, 0), visible.repeat_interleave(examples_per_root, 0),
                 economy.repeat_interleave(examples_per_root, 0), panel.live.gather(2, indices).flatten(),
                 set(panel.seeds))


def decode(encoder, latent):
    return encoder.read_tiles(latent).reshape(-1, TILE_CHANNELS, BOARD), encoder.read_facts(latent)


def loss(encoder, inputs, rows):
    logits, summary = decode(encoder, inputs.predicted[rows])
    return endpoint_readout_loss(logits, summary, inputs.labels[rows], inputs.visible[rows],
                                 inputs.facts[rows], encoder.identity_weight)


def refit_decoder(encoder, train, valid):
    probe = copy.deepcopy(encoder)
    layers = (probe.read_tiles, probe.read_facts)
    optimizer = torch.optim.AdamW([p for layer in layers for p in layer.requires_grad_(True).parameters()], lr=0.001)
    rng = torch.Generator().manual_seed(941)
    training = torch.where(train.live)[0]
    validation = torch.where(valid.live)[0]
    with torch.no_grad():
        best = (float(loss(probe, valid, validation)), 0, copy.deepcopy(probe.state_dict()))
    history = [{"update": 0, "validation_loss": best[0]}]
    for update in range(1, 401):
        examples = training[torch.randint(len(training), (64,), generator=rng)]
        objective = loss(probe, train, examples)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        if update % 40 == 0:
            with torch.no_grad():
                held = float(loss(probe, valid, validation))
            history.append({"update": update, "train_loss": float(objective.detach()), "validation_loss": held})
            if held < best[0]:
                best = (held, update, copy.deepcopy(probe.state_dict()))
    probe.load_state_dict(best[2])
    return probe.eval().requires_grad_(False), best[1], history


def fidelity(actual, estimated, mask):
    tp = int((actual & estimated & mask).sum())
    guesses, truth = int((estimated & mask).sum()), int((actual & mask).sum())
    return {"precision": tp / max(guesses, 1), "recall": tp / max(truth, 1), "f1": 2 * tp / max(guesses + truth, 1),
            "actual": truth, "predicted": guesses}


def measures(test, predicted, facts):
    end = test.labels
    known_both = test.visible & test.start_visible & test.live[:, None]
    occupied = end[:, :2].any(1) & test.visible
    actual_economy = test.facts[:, :4] * test.facts.new_tensor([FACT_SCALES[k] for k in ("stars", "income", "cities", "units")])
    return {
        "endpoint": {name: fidelity(end[:, ch], predicted[:, ch], test.visible) for name, ch in SEMANTICS.items()},
        "changes_on_still_live_boards": {
            name: fidelity(end[:, ch] ^ test.start[:, ch], predicted[:, ch] ^ test.start[:, ch], known_both)
            for name, ch in SEMANTICS.items()
        },
        "unit_type_accuracy": float((end[:, 2:8] == predicted[:, 2:8]).all(1)[occupied].float().mean()),
        "mae_still_live": dict(zip(("stars", "income", "cities", "units"),
                                   (facts[test.live] - actual_economy[test.live]).abs().mean(0).tolist(), strict=True)),
    }


@torch.no_grad()
def audit(encoder, probe, test):
    scales = test.facts.new_tensor([FACT_SCALES[k] for k in ("stars", "income", "cities", "units")])
    results = {"persistence": measures(test, test.start, test.start_economy)}
    for name, readout, latent in (("encoded_exact", encoder, test.exact),
                                   ("decoded_forecast", encoder, test.predicted),
                                   ("decoded_goal_shuffled", encoder, test.shuffled),
                                   ("refitted_decoder", probe, test.predicted),
                                   ("refitted_goal_shuffled", probe, test.shuffled)):
        logits, summary = decode(readout, latent)
        results[name] = measures(test, logits > 0, summary[:, :4] * scales)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fitted", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    arm = "spatial_with_map"
    locked = read_json(args.fitted / "report.json")
    checkpoint = Path(locked["identities"]["checkpoint"]["path"])
    snapshot = args.fitted / f"{arm}.pt"
    if (checkpoint_identity(checkpoint) != locked["identities"]["checkpoint"]
            or checkpoint_identity(snapshot) != locked["training"][arm]["checkpoint"]):
        raise ValueError("the base hierarchy or saved forecast changed")
    source = torch.load(checkpoint, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("the frozen actor or coarse encoder changed")
    actor, metadata = load_portfolio(actor_path, torch.device("cpu"))
    coarse = load_state_encoder(coarse_path)
    network = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    network.load_state_dict(source["state"])
    fitted = load_fit(snapshot, actor.core.latent, coarse[0][0].in_features, network.forecast[0].in_features)
    train, valid = (cases(split, getattr(args, split), source, locked["ranker"], network, actor, coarse, fitted)
                    for split in ("train", "validation"))
    if train.maps != set(locked["train_seeds"]) or valid.maps != set(locked["validation_seeds"]):
        raise ValueError("the decoder probe needs the archived training and validation maps")
    probe, update, history = refit_decoder(fitted[0], train, valid)
    test = cases("test", args.test, source, locked["ranker"], network, actor, coarse, fitted)
    if test.maps & (train.maps | valid.maps | set(metadata["train_seeds"]) | set(metadata.get("validation_seeds", []))):
        raise ValueError("test maps must be disjoint")
    report = {"arm": arm, "snapshot": checkpoint_identity(snapshot), "test_maps": len(test.maps),
              "test_endpoints": len(test.facts), "live_test_endpoints": int(test.live.sum()),
              "probe_update": update, "probe_history": history, "test": audit(fitted[0], probe, test)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    probe_path = args.output.with_suffix(".pt")
    with probe_path.open("xb") as destination:
        torch.save({"tiles": probe.read_tiles.state_dict(), "facts": probe.read_facts.state_dict()}, destination)
    report["probe_checkpoint"] = checkpoint_identity(probe_path)
    log_json(args.output, report)
    print({"test_endpoints": len(test.facts), "probe_update": update,
           "own_unit_f1": {name: result["endpoint"]["own_unit"]["f1"] for name, result in report["test"].items()}})


if __name__ == "__main__":
    main()
