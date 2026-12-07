"""Fit the observed state representation, then forecast exact single-move forks."""

import argparse
import gzip
import itertools
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from world_pilot_common import parse_json
from world_pilot_graph import OBS, TECH_BEGIN, VISIBILITY
from world_pilot_graph_data import compact, stack
from world_pilot_graph_input import INPUT_SCHEMA, make_model
from world_pilot_graph_train import binary_mask, board, checked_loss_value

SCHEMA = "polyfish-move-forks-v1"
ARM = "units256"
READOUT_SCHEMA = "polyfish-observed-readout-v1"
FIELDS = (("terrain", 9, .25), ("structure", 64, .08), ("unit", 64, .10),
          ("owner", 3, .10), ("city", 3, .04), ("resource", 10, .14))
MINIMUM = {"unit_precision": .97, "unit_recall": .97, "unit_type": .95, "unit_owner": .98,
           "exact_unit_layout": .80, "terrain_accuracy": .98, "city_precision": .97, "city_recall": .97,
           "road_precision": .90, "road_recall": .90, "tech_precision": .90, "tech_recall": .90}
MAXIMUM = {"stars_mae": .75, "income_mae": .75, "hp_fraction_mae": .08}
ECO_UNITS = (30, 20, 10, 20)


@dataclass
class Root:
    seed: int
    before: tuple
    codes: list
    after: list


def load_part(data, seeds):
    for seed in seeds:
        with gzip.open(data / f"{seed}.jsonl.gz", "rb") as stream:
            for line in stream:
                row = parse_json(line)
                if row["schema"] != SCHEMA or row["seed"] != seed:
                    raise ValueError(f"invalid move-fork shard for seed {seed}")
                actions = row["actions"]
                codes = [tuple(a["code"]) for a in actions]
                if len(set(codes)) != len(codes):
                    raise ValueError(f"duplicate action codes for seed {seed}")
                frames = [row["before"], *(a["after"] for a in actions)]
                if any("enemy" in frame for frame in frames):
                    raise ValueError("move-fork frames must contain observed information only")
                before, *after = (compact({**frame, "enemy": []}) for frame in frames)
                yield Root(seed, before, codes, after)


def split_seeds(path):
    parts = json.loads(path.read_text())
    if set(parts) != {"train", "validation", "test"}:
        raise ValueError("require train, validation, and test map lists")
    seeds = [seed for group in parts.values() for seed in group]
    if len(seeds) != len(set(seeds)) or any(not group for group in parts.values()):
        raise ValueError("map splits must be disjoint and nonempty")
    return parts


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


class Readout(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(32, 64, 3, padding=1), nn.GELU(),
                         nn.Conv2d(64, sum(width for _, width, _ in FIELDS), 1))

    def forward(self, h):
        return super().forward(h).split([width for _, width, _ in FIELDS], dim=1)


def category(tiles):
    return (tiles.argmax(1) + 1) * (tiles.amax(1) > .5)


def identity(planes):
    weights = torch.tensor([1, 2, 4, 8, 16, 32], device=planes.device)
    return (planes * weights[None, :, None, None]).sum(1).long()


def labels(tiles):
    # Categorical owners use empty, friendly, enemy.
    return (category(tiles[:, :8]), identity(tiles[:, 58:64]), identity(tiles[:, 64:70]),
            tiles[:, 25].long().remainder(3), tiles[:, 31].long().remainder(3),
            category(tiles[:, 16:25]))


def weighted_mean(loss, weights):
    return (loss * weights).sum() / weights.expand_as(loss).sum().clamp_min(1)


def decode_loss(model, readout, h, z, target, binary):
    raw, economy, tech = model.decode(h, z)
    x, actual_eco, _ = target
    tiles = board(x)
    tile_loss = 0
    for logits, truth, (_, _, empty_weight) in zip(readout(h), labels(tiles), FIELDS):
        active = torch.where(truth == 0, empty_weight, 1.)
        tile_loss = tile_loss + weighted_mean(F.cross_entropy(logits, truth, reduction="none"), active)
    probabilities = F.binary_cross_entropy_with_logits(raw, tiles.clamp(0, 1), reduction="none")
    use_binary = binary & (tiles >= 0) & (tiles <= 1)
    main = torch.where(use_binary, probabilities, F.smooth_l1_loss(raw, tiles, reduction="none"))
    unit = tiles[:, 25].abs() > .5
    focus = torch.cat((main[:, 28:30], main[:, 45:55], main[:, 64:70]), 1)
    unit_bits = weighted_mean(focus, unit[:, None])
    city_bits = weighted_mean(main[:, 30:38], (tiles[:, 30] > .5)[:, None])
    owner_loss = .5 * (weighted_mean(main[:, 25], unit) + weighted_mean(main[:, 25], ~unit))
    hp_loss = weighted_mean(F.smooth_l1_loss(raw[:, 26], tiles[:, 26], reduction="none", beta=.05), unit)
    road = tiles[:, 10] > .5
    road_loss = .5 * (weighted_mean(main[:, 10], road) + weighted_mean(main[:, 10], ~road))
    eco_loss = F.smooth_l1_loss(economy, actual_eco, beta=.1)
    tech_truth = x[:, TECH_BEGIN:OBS - 1]
    tech_loss = F.binary_cross_entropy_with_logits(tech, tech_truth, reduction="none")
    return (tile_loss + main.mean() + unit_bits + .5 * city_bits + owner_loss
            + hp_loss + road_loss + 3 * eco_loss + weighted_mean(tech_loss, 1 + tech_truth))


def encoder_metrics(model, readout, h, z, target):
    raw, eco, tech = model.decode(h, z)
    x, true_eco, _ = target
    tiles = board(x)
    known = tiles[:, VISIBILITY] > .5
    truth = labels(tiles)
    terrain, structure, unit, owner, city, _ = truth
    guesses = [field.argmax(1) for field in readout(h)]
    unit_mask = known & (unit != 0)
    city_mask = known & (city != 0)
    structure_mask = known & (structure != 0)
    counts = {"boards": x.size(0)}

    def count(name, value):
        counts[name] = value.sum().item()

    def occupancy(name, actual, predicted):
        count(name + "_tp", actual & predicted)
        count(name + "_actual", actual)
        count(name + "_predicted", predicted)

    occupancy("unit", unit_mask, known & (guesses[2] != 0))
    occupancy("city", city_mask, known & (guesses[4] != 0))
    occupancy("structure", structure_mask, known & (guesses[1] != 0))
    occupancy("road", known & (tiles[:, 10] > .5), known & (raw[:, 10] > 0))
    occupancy("tech", x[:, TECH_BEGIN:OBS - 1] > .5, tech > 0)
    occupancy("attached_unit", unit_mask, known & (raw[:, 25].abs() > .5))
    count("known_tiles", known)
    count("terrain_correct", known & (terrain == guesses[0]))
    count("type_correct", unit_mask & (unit == guesses[2]))
    count("attached_type_correct", unit_mask & (unit == identity(raw[:, 64:70] > 0)))
    count("structure_correct", structure_mask & (structure == guesses[1]))
    count("owner_correct", unit_mask & (owner == guesses[3]))
    count("city_owner_correct", city_mask & (city == guesses[4]))
    count("unit_hp_error", ((raw[:, 26] - tiles[:, 26]).abs() * unit_mask))
    count("unit_moved_correct", unit_mask & ((raw[:, 28] > 0) == (tiles[:, 28] > .5)))
    count("unit_attacked_correct", unit_mask & ((raw[:, 29] > 0) == (tiles[:, 29] > .5)))
    exact = ((unit == guesses[2]) & (owner == guesses[3])) | ~known
    count("layout_correct", exact.flatten(1).all(1))
    for i, name in enumerate(("stars", "income", "cities", "units")):
        count(name + "_error", (eco[:, i] - true_eco[:, i]).abs() * ECO_UNITS[i])
    return counts


def reconstruction_report(counts):
    def ratio(num, denom):
        return counts[num] / max(1, counts[denom])

    result = {}
    for name in ("unit", "city", "structure", "road", "tech", "attached_unit"):
        result[name + "_precision"] = ratio(name + "_tp", name + "_predicted")
        result[name + "_recall"] = ratio(name + "_tp", name + "_actual")
    for name, correct, total in (
        ("unit_type", "type_correct", "unit_actual"),
        ("attached_unit_type", "attached_type_correct", "unit_actual"),
        ("unit_owner", "owner_correct", "unit_actual"),
        ("exact_unit_layout", "layout_correct", "boards"),
        ("terrain_accuracy", "terrain_correct", "known_tiles"),
        ("city_owner", "city_owner_correct", "city_actual"),
        ("structure_type", "structure_correct", "structure_actual"),
        ("hp_fraction_mae", "unit_hp_error", "unit_actual"),
        ("unit_moved", "unit_moved_correct", "unit_actual"),
        ("unit_attacked", "unit_attacked_correct", "unit_actual"),
    ):
        result[name] = ratio(correct, total)
    for name in ("stars", "income", "cities", "units"):
        result[name + "_mae"] = ratio(name + "_error", "boards")
    return {"metrics": result, "counts": counts}


@torch.no_grad()
def measure_current(model, readout, roots, device):
    totals = {}
    for rows in batches(roots, 48):
        target = stack([r.before for r in rows], device)
        h, z, _ = model.encode_packed(target[0])
        for name, count in encoder_metrics(model, readout, h, z, target).items():
            totals[name] = totals.get(name, 0) + count
    return reconstruction_report(totals)


@torch.no_grad()
def measure_exact_alternatives(model, readout, roots, device):
    totals = {}
    for rows in batches([root for root in roots if len(root.after) >= 2], 24):
        frames = [frame for root in rows for frame in root.after]
        target = stack(frames, device)
        h, z, _ = model.encode_packed(target[0])
        tiles = board(target[0])
        _, _, units, owners, cities, _ = labels(tiles)
        guesses = [field.argmax(1) for field in readout(h)]
        _, economy, _ = model.decode(h, z)
        offsets = list(itertools.accumulate((len(row.after) for row in rows), initial=0))
        pairs = [pair for start, end in zip(offsets, offsets[1:])
                 for pair in itertools.combinations(range(start, end), 2)]
        a, b = torch.tensor(pairs, device=device).T
        visible = (tiles[a, VISIBILITY] > .5) & (tiles[b, VISIBILITY] > .5)
        differs = ((units[a] != units[b]) | (owners[a] != owners[b])) & visible
        good_unit = (units == guesses[2]) & (owners == guesses[3])
        distinguish = ((guesses[2][a] != guesses[2][b]) | (guesses[3][a] != guesses[3][b]))
        city_differs = (cities[a] != cities[b]) & visible
        good_city = cities == guesses[4]
        real_delta = (target[1][a] - target[1][b]) * economy.new_tensor(ECO_UNITS)
        decoded_delta = (economy[a] - economy[b]) * economy.new_tensor(ECO_UNITS)
        delta_mask = real_delta.abs() > .01
        counts = {"pairs_unit_changes": differs.flatten(1).any(1), "unit_changed_tiles": differs,
                  "unit_changed_correct": differs & good_unit[a] & good_unit[b],
                  "unit_changed_distinguished": differs & distinguish,
                  "city_changed_tiles": city_differs,
                  "city_changed_correct": city_differs & good_city[a] & good_city[b]}
        totals["pairs"] = totals.get("pairs", 0) + len(pairs)
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value.sum().item()
        for key, value in (("delta_counts", delta_mask), ("delta_error", (real_delta - decoded_delta).abs() * delta_mask),
                           ("delta_persistence_error", real_delta.abs() * delta_mask)):
            totals[key] = totals.get(key, 0) + value.sum(0)
    for key in ("delta_counts", "delta_error", "delta_persistence_error"):
        if key in totals:
            totals[key] = totals[key].tolist()
    return totals


def readiness(report):
    scores = report["metrics"]
    return min(*(scores[key] / gate for key, gate in MINIMUM.items()),
               *(gate / max(1e-8, scores[key]) for key, gate in MAXIMUM.items()))


def sampler(rows, batch, rng):
    while True:
        order = list(rows)
        rng.shuffle(order)
        yield from batches(order, batch)


def fit_current(model, readout, train, validation, args):
    frames = [frame for root in train for frame in [root.before, *root.after]]
    examples = sampler(frames, args.batch, random.Random(26820))
    optimizer = torch.optim.AdamW([*model.parameters(), *readout.parameters()], lr=.001)
    binary = binary_mask(args.device)
    start = time.monotonic()
    best = -1
    window = []
    history = args.output / "reconstruction.jsonl"
    if history.exists():
        raise FileExistsError(history)
    for step in range(1, args.updates + 1):
        target = stack(next(examples), args.device)
        h, z, _ = model.encode_packed(target[0])
        loss = decode_loss(model, readout, h, z, target, binary)
        window.append(checked_loss_value(loss, step))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % args.eval_every == 0 or step == args.updates:
            report = measure_current(model, readout, validation, args.device)
            score = readiness(report)
            record(args, history, report, step, window, start, score)
            window.clear()
            if score > best:
                best = score
                save(args.output / "representation.pt", model, readout, "reconstruction", step)
            if score >= 1:
                break


def record(args, log, report, step, window, start, selection_score):
    row = {"updates": step, "batch": args.batch, "train_loss": sum(window) / len(window),
           "seconds": time.monotonic() - start, "selection_score": selection_score, **report}
    with log.open("a") as out:
        out.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def save(path, model, readout, phase, step):
    temp = path.with_suffix(".tmp")
    torch.save({"state": model.state_dict(), "readout": readout.state_dict(), "arm": ARM,
                "input_schema": INPUT_SCHEMA, "readout_schema": READOUT_SCHEMA,
                "updates": step, "horizon": "own", "phase": phase}, temp)
    temp.replace(path)


def load_checkpoint(path, model, readout, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("arm") != ARM or ckpt.get("input_schema") != INPUT_SCHEMA:
        raise ValueError("wrong graph pilot checkpoint")
    model.load_state_dict(ckpt["state"])
    if ckpt.get("readout_schema") != READOUT_SCHEMA:
        raise ValueError("wrong readout checkpoint")
    readout.load_state_dict(ckpt["readout"])
    return ckpt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reconstruct", "test"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--initial-state", type=Path)
    parser.add_argument("--compare-attached", type=Path)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--updates", type=int, default=1800)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.batch, args.updates, args.eval_every) < 1:
        parser.error("batch and update counts must be positive")
    if args.initial_state and args.checkpoint:
        parser.error("choose only one initialization")
    if args.phase == "test" and not args.checkpoint:
        parser.error("test requires a validation-selected checkpoint")
    if args.compare_attached and args.phase != "test":
        parser.error("compare-attached is for held-out evaluation")
    seeds = split_seeds(args.split)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(41302)
    model, readout = make_model(ARM, "own").to(args.device), Readout().to(args.device)
    checkpoint = None
    if args.checkpoint:
        checkpoint = load_checkpoint(args.checkpoint, model, readout, args.device)
    elif args.initial_state:
        model.load_state_dict(torch.load(args.initial_state, map_location=args.device, weights_only=True))
    started = time.monotonic()
    if args.phase == "test":
        test = list(load_part(args.data, seeds["test"]))
        report = measure_current(model, readout, test, args.device)
        report.update({"checkpoint": str(args.checkpoint), "updates": checkpoint["updates"],
                       "test_maps": len(seeds["test"]), "test_alternatives": sum(len(root.after) for root in test),
                       "readiness": readiness(report)})
        report["exact_alternatives"] = measure_exact_alternatives(model, readout, test, args.device)
        if args.compare_attached:
            old = torch.load(args.compare_attached, map_location=args.device, weights_only=True)
            model.load_state_dict(old["state"])
            previous = measure_current(model, readout, test, args.device)["metrics"]
            fields = ("attached_unit_precision", "attached_unit_recall", "attached_unit_type",
                      "hp_fraction_mae", "road_precision", "road_recall", "tech_precision", "tech_recall",
                      "stars_mae", "income_mae")
            report["previous_attached"] = {"checkpoint": str(args.compare_attached),
                                           **{key: previous[key] for key in fields}}
        report["seconds"] = time.monotonic() - started
        (args.output / "test.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return
    train, validation = (list(load_part(args.data, seeds[part])) for part in ("train", "validation"))
    print(json.dumps({"load_seconds": time.monotonic() - started, "device": args.device,
                      "train_boards": len(train), "validation_boards": len(validation),
                      "train_forks": sum(len(root.after) for root in train),
                      "validation_forks": sum(len(root.after) for root in validation)}), flush=True)
    fit_current(model, readout, train, validation, args)


if __name__ == "__main__":
    main()
