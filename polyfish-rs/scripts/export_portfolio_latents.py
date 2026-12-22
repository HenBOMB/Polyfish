"""Export matching five-turn forecasts, Rust endpoint embeddings, and observed board labels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate_portfolio_commitments import FACT_SCALES, endpoint
from portfolio_hierarchy import HORIZON, Hierarchy, goal_key, load_state_encoder
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from train_live_portfolio_critic import read_rows
from train_spatial_portfolio_endpoint import load_dataset, load_fit, predict, replace_exact, tile_labels
from world_pilot_graph import BOARD, MAP
from world_pilot_portfolio_train import load_portfolio, unpack_frames

TACTICAL_FACTS = (
    "technologies_owned", "neutral_villages_visible", "friendly_units_center", "visible_enemy_units_center",
    "villages_with_friendly_unit_within_two", "villages_with_enemy_unit_within_two",
    "friendly_units_on_villages", "friendly_cities_with_enemy_within_two",
    "enemy_cities_with_friendly_within_two", "visible_enemy_units_within_two_of_capital",
)


def tactical_facts(packed, flags, neighbors, center):
    raw = packed[:, :MAP].reshape(-1, 70, BOARD)
    labels, visible = tile_labels(packed)
    friend, enemy, city, village = (labels[:, i] & visible for i in (0, 1, 8, 9))
    own_city = city & (raw[:, 31] > 0)
    enemy_city = city & (raw[:, 31] < 0)
    capital = own_city & (raw[:, 34] > 0.5)
    near_friend = friend.float() @ neighbors > 0
    near_enemy = enemy.float() @ neighbors > 0
    near_capital = capital.float() @ neighbors > 0
    return torch.stack((flags.sum(1), village.sum(1), (friend & center).sum(1), (enemy & center).sum(1),
                        (village & near_friend).sum(1), (village & near_enemy).sum(1),
                        (friend & village).sum(1), (own_city & near_enemy).sum(1),
                        (enemy_city & near_friend).sum(1), (enemy & near_capital).sum(1)), dim=1)


@torch.no_grad()
def export_split(split, paths, source, ranker, hierarchy, actor, coarse, fitted):
    dataset = load_dataset(split, paths, source, ranker, hierarchy, actor, coarse)
    panel, critic = dataset.comparisons, hierarchy.value
    predicted = panel.predicted
    if fitted is not None:
        encoder, critic, forecast = fitted
        panel = replace_exact(encoder, dataset)
        predicted = predict(forecast, dataset, panel).predicted
    short = panel.indices[:, None, :].expand(-1, 2, -1)
    exact = panel.exact.gather(2, short[..., None].expand(-1, -1, -1, predicted.size(-1)))
    slots = torch.zeros_like(dataset.present, dtype=torch.long)
    slots[dataset.present] = torch.arange(len(dataset.features.facts))
    positions = slots.gather(2, short)
    raw_facts = dataset.features.facts[positions].flatten(0, 2)
    scale = raw_facts.new_tensor(list(FACT_SCALES.values()))
    first, second = read_rows(split, paths, source, ranker)
    if [row["seed"] for row in first] != panel.seeds:
        raise ValueError("the exported endpoints and observations did not align")
    points = []
    tags = []
    for pair, indices in zip(zip(first, second, strict=True), panel.indices.tolist(), strict=True):
        branches = [[row["branches"][i] for i in indices] for row in pair]
        points.extend(endpoint(branch, HORIZON)["packed"] for side in branches for branch in side)
        tags.append([goal_name(branch["spec"]) for branch in branches[0]])
    tile = torch.arange(BOARD)
    x, y = tile % 11, tile // 11
    radius = torch.maximum((x[:, None] - x).abs(), (y[:, None] - y).abs())
    neighbors = (radius <= 2).float()
    center = (x - 5).abs().le(2) & (y - 5).abs().le(2)
    facts = []
    for i in range(0, len(points), 64):
        labels = raw_facts[i:i + 64]
        board = unpack_frames(points[i:i + 64], "cpu")
        derived = tactical_facts(board, labels[:, len(scale):], neighbors, center)
        facts.append(torch.cat((labels[:, :len(scale)] * scale, derived), dim=1))
    return {"seeds": np.asarray(panel.seeds), "ids": np.asarray([row["id"] for row in first]),
            "turns": np.asarray([row["turn"] for row in first]), "goals": np.asarray(tags),
            "exact": exact.numpy(), "predicted": predicted.numpy(),
            "exact_scores": critic(exact).squeeze(-1).sigmoid().numpy(),
            "predicted_scores": critic(predicted).squeeze(-1).sigmoid().numpy(),
            "outcomes": panel.targets.numpy(), "live": panel.live_shortlist.numpy(),
            "facts": torch.cat(facts).reshape(*short.shape, -1).numpy(),
            "tiles": dataset.features.tiles[positions].numpy(), "visible": dataset.features.visible[positions].numpy()}


def goal_name(spec):
    kind, tech, _ = goal_key(spec)
    return kind if tech is None else f"tech:{tech}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--arm", choices=("spatial_with_map", "original"), default="spatial_with_map")
    parser.add_argument("--output", type=Path, required=True)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    locked = read_json(args.fit / "report.json")
    base = Path(locked["identities"]["checkpoint"]["path"])
    original = args.arm == "original"
    snapshot = base if original else args.fit / f"{args.arm}.pt"
    expected = locked["identities"]["checkpoint"] if original else locked["training"][args.arm]["checkpoint"]
    if (checkpoint_identity(base) != locked["identities"]["checkpoint"]
            or checkpoint_identity(snapshot) != expected):
        raise ValueError("the base hierarchy or saved forecast changed")
    source = torch.load(base, weights_only=True, map_location="cpu")
    actor_path = Path(source["actor"]["base"]["path"])
    coarse_path = Path(source["state_encoder"]["path"])
    if (checkpoint_identity(actor_path), checkpoint_identity(coarse_path)) != (source["actor"]["base"], source["state_encoder"]):
        raise ValueError("the frozen actor or coarse encoder changed")
    actor, metadata = load_portfolio(actor_path, "cpu")
    coarse = load_state_encoder(coarse_path)
    hierarchy = Hierarchy(actor.core.latent).eval().requires_grad_(False)
    hierarchy.load_state_dict(source["state"])
    fitted = None if original else load_fit(snapshot, actor.core.latent, coarse[0][0].in_features, hierarchy.forecast[0].in_features)
    panels = {split: export_split(split, getattr(args, split), source, locked["ranker"], hierarchy, actor, coarse, fitted)
              for split in ("train", "validation", "test")}
    train, valid, test = (set(panels[split]["seeds"].tolist()) for split in panels)
    used = set(metadata["train_seeds"]) | set(metadata.get("validation_seeds", ()))
    if train & valid or test & (train | valid | used | set(locked["train_seeds"] + locked["validation_seeds"])):
        raise ValueError("training, validation and test maps must be disjoint")
    critic = hierarchy.value if original else fitted[1]
    weights = {f"critic_{name}": tensor.detach().numpy() for name, tensor in critic.state_dict().items()}
    arrays = {f"{split}_{key}": values for split, panel in panels.items() for key, values in panel.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        np.savez_compressed(file, facts_names=np.asarray(tuple(FACT_SCALES) + TACTICAL_FACTS), **arrays, **weights)
    report = {"arm": args.arm, "checkpoint": checkpoint_identity(snapshot), "vectors": checkpoint_identity(args.output),
              "opponents": ["strategist", "greedy"],
              "splits": {split: {"maps": len(set(panel["seeds"].tolist())), "roots": len(panel["seeds"]),
                                  "forecasts": int(np.prod(panel["predicted"].shape[:2])),
                                  "exact": int(np.prod(panel["exact"].shape[:3]))}
                         for split, panel in panels.items()}}
    log_json(args.output.with_suffix(".json"), report)
    print(report["splits"], flush=True)


if __name__ == "__main__":
    main()
