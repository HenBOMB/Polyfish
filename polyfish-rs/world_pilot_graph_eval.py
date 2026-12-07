"""Score graph-pilot forecasts, export native inference, and check runtime parity."""

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from world_pilot_graph import BOARD, OBS, PACKED, SCHEMA, TECH_BEGIN, VISIBILITY, goal_codes, pack
from world_pilot_graph_data import Corpus, move_batch, stack, turn_batch
from world_pilot_graph_input import INPUT_SCHEMA, StructuredGraphPilot, UnitGraphPilot, make_model

UNIT_FIELDS = (25, 26, 28, 29, 64, 65, 66, 67, 68, 69)
UNIT_IDENTITY = (25, 64, 65, 66, 67, 68, 69)


def batches(rows, n=12):
    for i in range(0, len(rows), n):
        yield rows[i:i + n]


class Metrics:
    def __init__(self):
        self.total = defaultdict(float)
        self.count = defaultdict(int)

    def add(self, key, x):
        self.total[key] += float(x.sum())
        self.count[key] += int(x.numel())

    def mean(self):
        return {key: self.total[key] / n for key, n in self.count.items() if n}


def compare(metrics, name, prediction, truth, source):
    changed = (truth - source).abs().amax(1, keepdim=True) > .02
    changed = changed.expand_as(truth)
    metrics.add(f"{name}_mae", (prediction - truth).abs())
    metrics.add(f"{name}_changed_mae", (prediction - truth).abs()[changed])
    metrics.add(f"{name}_persistence_changed_mae", (source - truth).abs()[changed])


def compare_units(metrics, name, prediction, truth, source):
    mask = (truth[:, UNIT_FIELDS] - source[:, UNIT_FIELDS]).abs().amax(1) > .02
    error = (prediction[:, UNIT_FIELDS] - truth[:, UNIT_FIELDS]).abs().mean(1)
    baseline = (source[:, UNIT_FIELDS] - truth[:, UNIT_FIELDS]).abs().mean(1)
    metrics.add(f"{name}_unit_changed_mae", error[mask])
    metrics.add(f"{name}_unit_persistence_mae", baseline[mask])

    target = truth[:, UNIT_IDENTITY]
    old = source[:, UNIT_IDENTITY]
    identity_changes = (old != target).any(1)
    guess = prediction[:, UNIT_IDENTITY]
    same_owner = (guess[:, 0] - target[:, 0]).abs() < .5
    same_type = ((guess[:, 1:] > .5) == (target[:, 1:] > .5)).all(1)
    metrics.add(f"{name}_unit_changed_identity_accuracy", (same_owner & same_type)[identity_changes])


def effect(metrics, name, prediction, truth):
    metrics.add(f"{name}_effect_mae", (prediction - truth).abs())
    metrics.add(f"{name}_zero_effect_mae", truth.abs())
    metrics.add(f"{name}_shuffled_effect_mae", (-prediction - truth).abs())


def unit_effect(metrics, name, prediction, truth):
    prediction = prediction[:, UNIT_FIELDS]
    truth = truth[:, UNIT_FIELDS]
    mask = truth.abs().amax(1) > .02
    effect(metrics, name + "_unit", prediction.permute(0, 2, 3, 1)[mask],
           truth.permute(0, 2, 3, 1)[mask])


def subset(rows, limit):
    return rows if limit == 0 or len(rows) <= limit else [rows[i * len(rows) // limit] for i in range(limit)]


@torch.inference_mode()
def evaluate(model, sets, dev, limit):
    from world_pilot_graph_train import binary_mask, board, decoded_board

    model.eval()
    turns, moves, groups = sets
    start = time.monotonic()
    binary = binary_mask(dev)
    metrics = Metrics()
    decode = lambda h, z: decoded_board(model.decode(h, z)[0], binary)
    eval_turns = subset(turns, limit)
    eval_moves = subset(moves, limit * 2)
    eval_groups = subset(groups, limit)
    for batch in batches(eval_turns):
        current, pre, reply, goals, result, _ = turn_batch(batch, dev)
        h, z, fog = model.encode_packed(current[0])
        raw, economy, tech = model.decode(h, z)
        original = board(current[0])
        metrics.add("real_board_mae", (decoded_board(raw, binary) - original).abs())
        occupied = original[:, 25].abs() > .5
        bits = torch.arange(6, device=dev).view(1, 6, 1, 1)
        scale = 2 ** bits
        unit = (((raw[:, 64:70] > 0).long() * scale).sum(1) ==
                ((original[:, 64:70] > .5).long() * scale).sum(1))
        metrics.add("real_unit_identity_accuracy", unit[occupied])
        metrics.add("real_city_presence_accuracy", (raw[:, 30] >= 0) == (original[:, 30] >= .5))
        metrics.add("real_stars_mae", (economy[:, 0] - current[1][:, 0]).abs() * 30)
        metrics.add("real_income_mae", (economy[:, 1] - current[1][:, 1]).abs() * 20)
        metrics.add("real_tech_accuracy", (tech >= 0) == (current[0][:, TECH_BEGIN:OBS - 1] >= .5))
        ph, pz, rh, rz, _ = model.slow(h, z, goals)
        for name, pred, target in (("pre", decode(ph, pz), board(pre[0])),
                                   ("reply", decode(rh, rz), board(reply[0]))):
            compare(metrics, name, pred, target, original)
            compare_units(metrics, name, pred, target, original)
        true_h, true_z, _ = model.encode_packed(pre[0] if model.own_horizon else reply[0])
        target = pre if model.own_horizon else reply
        metrics.add("real_successor_decode_mae", (decode(true_h, true_z) - board(target[0])).abs())
        metrics.add("value_true_mse", (model.value(true_z).tanh().flatten() - result).square())
        metrics.add("value_predicted_mse", (model.value(pz if model.own_horizon else rz).tanh().flatten() - result).square())
        hidden = original[:, VISIBILITY] < .5
        y = current[2].reshape_as(fog)[hidden].float()
        p = fog.sigmoid()[hidden]
        if not p.numel():
            continue
        metrics.add("fog_brier", (p - y).square())
        metrics.add("fog_log_loss", torch.nn.functional.binary_cross_entropy(p, y, reduction="none"))
        metrics.add("fog_prevalence", y)
        metrics.add("fog_mean_probability", p)
        for i in range(5):
            inside = (p >= i / 5) & ((p < (i + 1) / 5) | (i == 4))
            metrics.add(f"fog_bin_{i}_probability", p[inside])
            metrics.add(f"fog_bin_{i}_frequency", y[inside])
    for batch in batches(eval_moves):
        before, after, root, goal, codes, mask, chosen = move_batch(batch, dev)
        n = len(batch)
        ids = torch.arange(n, device=dev)
        picked = codes[ids, chosen]
        h, z, _ = model.encode_packed(before[0])
        nh, nz = model.fast_state(h, z, picked)
        pred, target, source = decode(nh, nz), board(after[0]), board(before[0])
        compare(metrics, "fast", pred, target, source)
        compare_units(metrics, "fast", pred, target, source)
        hr, zr, _ = model.encode_packed(root)
        _, pz, _, rz, _ = model.slow(hr, zr, goal)
        out = model.score_actors(h, z, goal, pz if model.own_horizon else rz,
                                 codes.flatten(0, 1), ids.repeat_interleave(codes.size(1))).reshape_as(mask)
        selected = out.masked_fill(~mask, -1e4).argmax(1)
        metrics.add("actor_code_accuracy", (codes[ids, selected] == picked).all(1))
    for batch in batches(eval_groups):
        first = [group[0] for group in batch]
        root = stack([row["states"][0] for row in first], dev)[0]
        pairs = [(i, r0, r1) for i, group in enumerate(batch) for r0 in group if r0["factual"]
                 for r1 in group if not r1["factual"]]
        pair_rows = [row for _, a, b in pairs for row in (a, b)]
        owners = torch.tensor([i for i, _, _ in pairs for _ in range(2)], device=dev)
        goals = torch.tensor([row["goal"] for row in pair_rows], device=dev)
        h, z, _ = model.encode_packed(root)
        p_h, p, r_h, r, g = model.slow(h.index_select(0, owners), z.index_select(0, owners), goals)
        pred = decode(r_h, r)
        actual = board(stack([row["reply"] for row in pair_rows], dev)[0])
        effect(metrics, "slow", pred[1::2] - pred[::2], actual[1::2] - actual[::2])
        unit_effect(metrics, "slow", pred[1::2] - pred[::2], actual[1::2] - actual[::2])
        pred_outcome = model.outcome(r)
        outcome = pred_outcome.new_tensor([row["outcomes"] for row in pair_rows])
        effect(metrics, "outcome", pred_outcome[1::2] - pred_outcome[::2], outcome[1::2] - outcome[::2])
        selected_value = model.value(p if model.own_horizon else r).flatten()
        terminal = selected_value.new_tensor([row["result"] for row in pair_rows]).reshape(-1, 2)
        idx = selected_value.reshape(-1, 2).argmax(1)
        regrets = (terminal.amax(1) - terminal.gather(1, idx[:, None]).flatten()) / 2
        metrics.add("goal_regret", regrets)
        metrics.add("goal_regret_distinct", regrets[terminal[:, 0] != terminal[:, 1]])
        mobility = torch.tensor([a["mobility"] or b["mobility"] for _, a, b in pairs], device=dev)
        metrics.add("road_goal_regret", regrets[mobility])
    alternatives = [(row, ply, code, frame) for row in eval_turns
                    for ply, (code, frame) in row["actions"].items()]
    for batch in batches(alternatives):
        obs = stack([row["states"][ply] for row, ply, _, _ in batch], dev)[0]
        codes = torch.tensor([code for row, ply, alt, _ in batch
                              for code in (row["plies"][ply]["legal"][row["plies"][ply]["chosen"]], alt)], device=dev)
        h, z, _ = model.encode_packed(obs)
        nh, nz = model.fast_state(h.repeat_interleave(2, 0), z.repeat_interleave(2, 0), codes)
        pred = decode(nh, nz)
        actual = board(stack([frame for row, ply, _, alt in batch for frame in (row["states"][ply + 1], alt)], dev)[0])
        effect(metrics, "fast", pred[1::2] - pred[::2], actual[1::2] - actual[::2])
        unit_effect(metrics, "fast", pred[1::2] - pred[::2], actual[1::2] - actual[::2])
    output = metrics.mean()
    prevalence = output.get("fog_prevalence", 0)
    output["fog_constant_brier"] = prevalence * (1 - prevalence)
    output.update({"turns": len(eval_turns), "moves": len(eval_moves), "goal_forks": len(eval_groups),
                   "road_forks": metrics.count.get("road_goal_regret", 0), "action_forks": len(alternatives),
                   "seconds": time.monotonic() - start})
    return output


def objective(report):
    effect_error = report.get("slow_effect_mae", math.inf)
    return (report.get("goal_regret", math.inf), effect_error, report.get("reply_changed_mae", math.inf))


def prediction_gates(metrics):
    result = {}
    for name in ("fast", "pre", "reply"):
        model = metrics.get(f"{name}_changed_mae")
        base = metrics.get(f"{name}_persistence_changed_mae")
        result[f"{name}_beats_persistence"] = model < base if model is not None and base is not None else None
        unit = metrics.get(f"{name}_unit_changed_mae")
        unit_base = metrics.get(f"{name}_unit_persistence_mae")
        result[f"{name}_unit_beats_persistence"] = unit < unit_base if None not in (unit, unit_base) else None
    for name in ("fast", "slow", "outcome", "fast_unit", "slow_unit"):
        model = metrics.get(f"{name}_effect_mae")
        zero = metrics.get(f"{name}_zero_effect_mae")
        shuffle = metrics.get(f"{name}_shuffled_effect_mae")
        result[f"{name}_distinguishes_alternatives"] = model < min(zero, shuffle) if None not in (
            model, zero, shuffle) else None
    return result


def paired_map_differences(control, candidate):
    rng = np.random.default_rng(40651)
    rows = {}
    metrics = {name for row in control.values() for name in row if "unit_" in name}
    metrics.update(("goal_regret_distinct", "reply_changed_mae", "pre_changed_mae", "fast_changed_mae"))
    for metric in sorted(metrics):
        deltas = np.asarray([candidate[s][metric] - control[s][metric] for s in control
                             if metric in candidate[s] and metric in control[s]])
        if not len(deltas):
            continue
        samples = rng.choice(deltas, size=(5000, len(deltas)), replace=True).mean(1)
        rows[metric] = {"difference": float(deltas.mean()), "maps": len(deltas),
                        "ci95": np.quantile(samples, [.025, .975]).tolist()}
    return rows


def arena_comparison(candidate, control):
    def read(path):
        games = {}
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if "seed" in row:
                key = (row["seed"], row["seat"])
                if key in games:
                    raise ValueError(f"duplicate arena game {key}")
                games[key] = row["result"] > 0
            else:
                summary = row
        return games, summary

    a, a_stats = read(candidate)
    b, b_stats = read(control)
    if not a or a.keys() != b.keys():
        raise ValueError("arena games do not match by map and seat")
    maps = sorted({seed for seed, _ in a})
    if len(a) != len(maps) * 2 or any((seed, seat) not in a for seed in maps for seat in (1, 2)):
        raise ValueError("arena comparison needs both seats")
    delta = np.asarray([sum(int(a[seed, pov]) - int(b[seed, pov]) for pov in (1, 2)) / 2 for seed in maps])
    samples = np.random.default_rng(11937).choice(delta, size=(5000, len(maps)), replace=True).mean(1)
    return {"games": len(a), "candidate_wins": sum(a.values()), "control_wins": sum(b.values()),
            "difference_pp": 100 * delta.mean(), "paired_map_ci95_pp": (100 * np.quantile(samples, [.025, .975])).tolist(),
            "candidate_seconds": a_stats["seconds"], "control_seconds": b_stats["seconds"]}


def village_calibration(corpus, labels_path, part):
    labels = {}
    for line in Path(labels_path).read_text().splitlines():
        row = json.loads(line)
        if row["schema"] != SCHEMA or row["seed"] in labels:
            raise ValueError("invalid village label manifest")
        sites = np.zeros(BOARD, dtype=np.float32)
        sites[row["village_sites"]] = 1
        labels[row["seed"]] = sites
    states = [row for row in corpus.parts(part)[0] if row["factual"]]
    predictions, truth = [], []
    for row in states:
        obs = row["states"][0][0]
        hidden = obs[VISIBILITY * BOARD : (VISIBILITY + 1) * BOARD] < .5
        predictions.extend(obs[-BOARD:][hidden])
        truth.extend(labels[row["seed"]][hidden])
    p, y = np.asarray(predictions, dtype=np.float32), np.asarray(truth, dtype=np.float32)
    base = float(y.mean())
    return {"maps": len(corpus.split[part]), "turns": len(states), "fog_tiles": len(y),
            "brier": float(np.mean((p - y) ** 2)), "constant_brier": base * (1 - base),
            "mean_probability": float(p.mean()), "prevalence": base}


def load(path, dev):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA:
        raise ValueError("incompatible graph checkpoint")
    model = make_model(saved["arm"], saved["horizon"])
    if saved.get("input_schema") != (INPUT_SCHEMA if isinstance(model, StructuredGraphPilot) else None):
        raise ValueError("incompatible graph model input")
    if saved["latent"] != model.latent:
        raise ValueError("checkpoint latent width disagrees with arm")
    model.load_state_dict(saved["state"])
    return model.to(dev).eval(), saved


def export(path, output, optimizations=()):
    model, saved = load(path, "cpu")
    if optimizations and not isinstance(model, StructuredGraphPilot):
        raise ValueError("optimized graph inference requires structured inputs")
    if "bucket" in optimizations and "mixed" not in optimizations:
        raise ValueError("bucketing requires a mixed-dispatch export")
    if "units" in optimizations and (
            not isinstance(model, UnitGraphPilot) or not model.use_unit_nodes
            or not {"compact", "mixed", "bucket"}.issubset(optimizations)):
        raise ValueError("compact unit rows require a unit-node model with compact, mixed, and bucket")
    methods = ["plans", "moves"]
    if "mixed" in optimizations:
        methods.append("mixed")
    if "units" in optimizations:
        methods.append("compact_mixed")
    if "scatter" in optimizations:
        for layer in model.graph_layers:
            layer.spread_missing_edges = True
    jit = torch.jit.freeze(torch.jit.script(model), preserved_attrs=methods)
    jit.save(str(output))
    manifest = {"schema": SCHEMA, "arm": saved["arm"], "latent": model.latent, "packed": PACKED,
                "horizon": saved["horizon"], "roads": model.roads, "villages": model.villages,
                "export_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    if "input_schema" in saved:
        manifest["input_schema"] = saved["input_schema"]
        del manifest["packed"]
    if optimizations:
        manifest["compact_base"] = "compact" in optimizations
        manifest["mixed_dispatch"] = "mixed" in optimizations
        manifest["bucket_shapes"] = "bucket" in optimizations
        manifest["compact_units"] = "units" in optimizations
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2))


def export_metal(path, output):
    from safetensors.torch import save_file

    model, saved = load(path, "cpu")
    if saved["arm"] != "units256" or saved["horizon"] != "own":
        raise ValueError("Metal graph export supports the own-turn units256 checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    weights = output / "metal_weights.safetensors"
    save_file({k: v.float().contiguous() for k, v in model.state_dict().items()
               if v.is_floating_point()}, weights)
    manifest = {"schema": "world-pilot-metal-v1", "architecture": saved["arm"],
                "plan_horizon": saved["horizon"], "latent_dim": model.latent,
                "obs_dim": PACKED, "input_schema": INPUT_SCHEMA,
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    (output / "metal_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


@torch.inference_mode()
def parity(model, path, dev):
    rows = [r for line in Path(path).read_text().splitlines() if (r := json.loads(line)).get("schema") == SCHEMA]
    if not rows:
        raise ValueError("no Rust parity fixtures")
    x = model.input_from_packed(torch.from_numpy(np.stack([pack(row["frame"]) for row in rows])).to(dev))
    if isinstance(model, StructuredGraphPilot):
        for name, tensor in zip(("map", "summary", "edges", "nodes"), (*x[:2], *x[2])):
            rust = torch.as_tensor([row["model_input"][name] for row in rows], device=dev, dtype=tensor.dtype)
            torch.testing.assert_close(tensor.flatten(1), rust.flatten(1), rtol=0, atol=1e-6)
    goals = torch.tensor([g for row in rows for g in goal_codes(row["goals"])], device=dev)
    moves = torch.tensor([m for row in rows for m in row["moves"]], device=dev)
    g_owners = torch.tensor([i for i, row in enumerate(rows) for _ in row["goals"]], device=dev)
    m_owners = torch.tensor([i for i, row in enumerate(rows) for _ in row["moves"]], device=dev)
    chosen = torch.tensor([goal_codes(row["goals"])[row["goal"]] for row in rows], device=dev)
    plans = model.plans(x, goals, g_owners)
    start = 0
    targets = []
    goal_matches = 0
    for row in rows:
        values = plans[start:start + len(row["goals"])].cpu().numpy()
        picked = 0
        for i in range(1, len(values)):
            if values[i, 2] - values[picked, 2] > 1e-6 or (abs(values[i, 2] - values[picked, 2]) <= 1e-6
                    and (values[i, 0] > values[picked, 0] + 1e-6 or
                         (abs(values[i, 0] - values[picked, 0]) <= 1e-6 and i < picked))):
                picked = i
        goal_matches += picked == row["goal"]
        targets.append(plans[start + row["goal"], 3:])
        start += len(row["goals"])
    scores = model.moves(x, chosen, torch.stack(targets), moves, m_owners)
    predicted = scores.cpu().tolist()
    offset = 0
    move_matches = 0
    for row in rows:
        chunk = predicted[offset:offset + len(row["moves"])]
        move_matches += max(range(len(chunk)), key=chunk.__getitem__) == row["picked"]
        offset += len(chunk)
    plan_error = np.abs(plans.cpu().numpy().flatten() - np.asarray([v for r in rows for v in r["plan"]])).max()
    move_error = np.abs(np.asarray(predicted) - np.asarray([v for r in rows for v in r["actor"]])).max()
    print(json.dumps({"fixtures": len(rows), "goal_matches": int(goal_matches), "move_matches": int(move_matches),
                      "max_plan_error": float(plan_error), "max_actor_error": float(move_error)}))
    if goal_matches != len(rows) or move_matches != len(rows) or max(plan_error, move_error) > .002:
        raise ValueError("Rust vs Python inference parity failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--arena-compare", nargs=2, metavar=("CANDIDATE", "CONTROL"))
    parser.add_argument("--village-labels")
    parser.add_argument("--split")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--export-metal", type=Path)
    parser.add_argument("--inference-opt", nargs="+", choices=("compact", "mixed", "scatter", "bucket", "units"),
                        default=[])
    parser.add_argument("--parity")
    parser.add_argument("--data", nargs="+")
    parser.add_argument("--part", default="test", choices=("validation", "test"))
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--paired-maps", action="store_true",
                        help="Report map-paired candidate minus control for a two-arm experiment")
    args = parser.parse_args()
    if args.arena_compare:
        print(json.dumps(arena_comparison(*args.arena_compare), indent=2))
        return
    if args.village_labels:
        if not args.data:
            parser.error("--village-labels needs --data")
        corpus = Corpus(args.data, args.split)
        print(json.dumps(village_calibration(corpus, args.village_labels, args.part), indent=2))
        return
    if args.experiment:
        if not args.data:
            parser.error("--experiment needs --data")
        directory = args.experiment
        training = json.loads((directory / "report.json").read_text())
        corpus = Corpus(args.data, directory / "split.json")
        dev = torch.device(args.device)
        results = {}
        parts = corpus.parts(args.part)
        if args.paired_maps and (len(training["arms"]) != 2 or args.limit):
            parser.error("--paired-maps requires two arms and no evaluation limit")
        for arm in training["arms"]:
            model, saved = load(directory / f"{arm}.pt", dev)
            if saved["split"] != corpus.split:
                raise ValueError(f"evaluation split differs from {arm} checkpoint")
            metrics = evaluate(model, parts, dev, args.limit)
            results[arm] = {"metrics": metrics, "gates": prediction_gates(metrics)}
            if args.paired_maps:
                turns, moves, groups = parts
                results[arm]["by_map"] = {
                    seed: evaluate(model, ([row for row in turns if row["seed"] == seed],
                                           [pair for pair in moves if pair[0]["seed"] == seed],
                                           [g for g in groups if g[0]["seed"] == seed]), dev, 0)
                    for seed in sorted(corpus.split[args.part])
                }
        report = {"locked_candidate": training["selected"], "split": args.part, "arms": results}
        if args.paired_maps:
            control, candidate = results
            report["paired"] = {"control": control, "candidate": candidate,
                                "metrics": paired_map_differences(results[control]["by_map"], results[candidate]["by_map"])}
        print(json.dumps(report, indent=2))
        return
    if not args.model:
        parser.error("--model is required for export, parity and offline evaluation")
    if args.export:
        export(args.model, args.export, args.inference_opt)
    elif args.export_metal:
        export_metal(args.model, args.export_metal)
    elif args.parity:
        model, _ = load(args.model, args.device)
        parity(model, args.parity, args.device)
    elif args.data:
        dev = torch.device(args.device)
        model, saved = load(args.model, dev)
        split_path = args.model.with_name("split.json")
        corpus = Corpus(args.data, split_path)
        if corpus.split != saved["split"]:
            raise ValueError("test corpus split differs from the locked checkpoint split")
        print(json.dumps(evaluate(model, corpus.parts(args.part), dev, args.limit), indent=2))
    else:
        parser.error("select export, parity, or evaluation data")


if __name__ == "__main__":
    main()
