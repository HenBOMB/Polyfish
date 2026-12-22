"""Compare batched latent action search on replayed, fog-limited Rust turns."""

import argparse
import json
import math
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from world_pilot_goal_execution_eval import UNIT_OWNER
from world_pilot_graph import BOARD, goal_codes, pack
from world_pilot_graph_eval import load

END_TURN = 10
CITY_PRESENT, CITY_OWNER = 30, 31


class ProbeProfile:
    def __init__(self, mode=None):
        self.mode = mode
        self.samples = defaultdict(list)
        self.work = defaultdict(list)

    @contextmanager
    def span(self, stage, rows=None):
        if self.mode is None:
            yield
            return
        started = time.perf_counter()
        yield
        self.samples[stage].append(time.perf_counter() - started)
        if rows is not None:
            self.work[stage].append(rows)

    @contextmanager
    def model(self, stage, rows):
        with self.span("model." + stage, rows):
            yield
        if self.mode == "fenced":
            with self.span("fence.model." + stage):
                torch.mps.synchronize()

    def read(self, stage, tensor):
        if self.mode == "fenced":
            with self.span("fence.read." + stage):
                torch.mps.synchronize()
        transferred = tensor.numel() * tensor.element_size() if tensor.device.type == "mps" else 0
        with self.span("read." + stage, transferred):
            host = tensor.cpu()
        with self.span("python.tolist"):
            return host.tolist()

    def summary(self):
        result = {}
        for stage, samples in self.samples.items():
            p50, p95 = np.quantile(samples, [0.5, 0.95])
            row = {"calls": len(samples), "seconds": sum(samples),
                   "p50_ms": float(1000 * p50), "p95_ms": float(1000 * p95)}
            if stage in self.work:
                units = self.work[stage]
                row.update({"work": sum(units), "mean_work": float(np.mean(units)),
                            "p95_work": float(np.quantile(units, .95)),
                            "max_work": max(units)})
            result[stage] = row
        return result


UNPROFILED = ProbeProfile()


def receive(engine, profile=UNPROFILED, op="metadata"):
    with profile.span("rpc.wait." + op):
        line = engine.stdout.readline()
    if not line:
        raise RuntimeError("Rust actor search probe closed its output")
    with profile.span("rpc.decode." + op, len(line)):
        return json.loads(line)


@contextmanager
def engine_session(command, profile=UNPROFILED, *, env=None):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as engine:
        def request(op, **kwargs):
            with profile.span("rpc.write." + op):
                engine.stdin.write(json.dumps({"op": op, **kwargs}, separators=(",", ":")) + "\n")
                engine.stdin.flush()
            return receive(engine, profile, op)

        try:
            yield request, receive(engine)
        finally:
            engine.stdin.close()


def packed(frames, device, profile):
    with profile.span("python.pack"):
        host = torch.from_numpy(np.stack([pack(frame) for frame in frames]))
    with profile.span("inputs.board", host.shape[0]):
        return host.to(device)


def select_goals(model, h, z, catalogs, profile):
    device = z.device
    with profile.span("inputs.goal"):
        goals = torch.tensor([code for catalog in catalogs for code in goal_codes(catalog)], device=device)
        owners = torch.tensor([i for i, catalog in enumerate(catalogs) for _ in catalog], device=device)
    with profile.model("goal", goals.shape[0]):
        plans = model.score_plans(h, z, goals, owners)
    scores = profile.read("goal", plans[:, :3])
    indices, chosen, start = [], [], 0
    for catalog in catalogs:
        best = 0
        for i in range(1, len(catalog)):
            val, prior = scores[start + i][2], scores[start + i][0]
            old, old_prior = scores[start + best][2], scores[start + best][0]
            if val > old + 1e-6 or (abs(val - old) <= 1e-6 and prior > old_prior + 1e-6):
                best = i
        indices.append(best)
        chosen.append(start + best)
        start += len(catalog)
    return indices, goals[chosen], plans[chosen, 3:]


def actor_orders(model, h, z, goals, targets, move_lists, width, profile=UNPROFILED, stage="root", bucket=0):
    owners = [i for i, moves in enumerate(move_lists) for _ in moves]
    if not owners:
        return [[] for _ in move_lists]
    device = z.device
    with profile.span("inputs.actor." + stage):
        rows = [code for moves in move_lists for code in moves]
        count = len(rows)
        if bucket:
            padded = (-count) % bucket
            rows.extend([rows[0]] * padded)
            owners.extend([0] * padded)
        codes = torch.tensor(rows, device=device)
        owner_tensor = torch.tensor(owners, device=device)
    with profile.model("actor." + stage, len(owners)):
        logits = model.score_actors(h, z, goals, targets, codes, owner_tensor)
    scores = profile.read("actor." + stage, logits[:count])
    with profile.span("python.sort." + stage, len(owners)):
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("actor returned a non-finite score")
        offset, result = 0, []
        for moves in move_lists:
            ordered = sorted(range(len(moves)), key=lambda i: -scores[offset + i])
            picked, seen = [], set()
            for i in ordered:
                code = tuple(moves[i])
                if code not in seen:
                    seen.add(code)
                    picked.append(i)
                    if len(picked) == width:
                        break
            offset += len(moves)
            result.append(picked)
    return result


def goal_progress(raw, economy, goals):
    kind, tile, reserve = goals.unbind(1)
    tile = tile.clamp_max(BOARD - 1)
    present = (raw[:, 64:70] > 0).any(1).flatten(1)
    friendly = (raw[:, UNIT_OWNER].flatten(1) > .5) & present
    site = torch.arange(BOARD, device=raw.device)
    distance = torch.maximum((site % 11 - tile[:, None] % 11).abs(),
                             (site // 11 - tile[:, None] // 11).abs())
    reach = -distance.masked_fill(~friendly, 11).amin(1)
    own_city = ((raw[:, CITY_PRESENT] > 0) & (raw[:, CITY_OWNER] > .5)).flatten(1)
    defend = own_city.gather(1, tile[:, None]).flatten().long() * (1 + (reach == 0).long())
    bank = ((economy[:, 0] * 30).round().long() - reserve).clamp_max(0)
    return torch.where(kind == 0, reach, torch.where(kind == 1, defend, bank))


def fulfilled(kind, progress):
    return progress == (2 if kind == 1 else 0)


def require_device(device):
    if device == "mps" and not torch.backends.mps.is_available():
        if torch.backends.mps.is_built():
            raise RuntimeError(
                "PyTorch has MPS support, but this process cannot access a Metal device. "
                "Run from a GPU-enabled session or explicitly select --device cpu."
            )
        raise RuntimeError(
            "This PyTorch build lacks MPS support. Use an MPS-enabled build or select --device cpu."
        )


def transitions(model, h, z, codes, steps, profile=UNPROFILED):
    active = [i for i, choice in enumerate(steps)
              if choice is not None and codes[i][choice][0] != END_TURN]
    if active:
        with profile.span("inputs.fast"):
            index = torch.tensor(active, device=z.device)
            moves = torch.tensor([codes[i][steps[i]] for i in active], device=z.device)
        with profile.model("fast", len(active)):
            nh, nz = model.fast_state(h[index], z[index], moves)
            return h.index_copy(0, index, nh), z.index_copy(0, index, nz)
    return h, z


def search(request, model, h, z, goal, target, ids, move_lists, first, depth, profile=UNPROFILED,
           bucket=0, record_paths=False):
    starts = [(i, choice) for i, choices in enumerate(first) for choice in choices]
    owners = [i for i, _ in starts]
    h, z, path_goal, path_target = h[owners], z[owners], goal[owners], target[owners]
    root_moves = [move_lists[i] for i in owners]
    moves = root_moves
    choices = [choice for _, choice in starts]
    played = [0] * len(starts)
    paths = [[] for _ in starts] if record_paths else None

    for level in range(depth):
        h, z = transitions(model, h, z, moves, choices, profile)
        parents = [ids[i] for i in owners] if level == 0 else range(len(starts))
        branches = request("imagine", first=level == 0, steps=[
            {"parent": parent, "choice": choice} for parent, choice in zip(parents, choices, strict=True)
        ])
        for i, choice in enumerate(choices):
            played[i] += int(choice is not None and moves[i][choice][0] != END_TURN)
            if record_paths and choice is not None:
                paths[i].append(moves[i][choice])
        moves = [row["moves"] for row in branches]
        if level + 1 == depth or not any(moves):
            break
        steps = actor_orders(model, h, z, path_goal, path_target, moves, 1, profile, "followup", bucket)
        choices = [row[0] if row else None for row in steps]

    with profile.model("progress", z.shape[0]):
        raw, economy, _ = model.decode(h, z)
        score = goal_progress(raw, economy, path_goal)
    progress = profile.read("progress", score)
    with profile.model("value", z.shape[0]):
        score = model.value(z).tanh().flatten()
    value = profile.read("value", score)
    if not all(math.isfinite(score) for score in value):
        raise ValueError("value head returned a non-finite score")
    kinds = profile.read("kinds", goal[:, 0])
    selected, diagnostics, offset = [], [], 0
    for kind, options in zip(kinds, first, strict=True):
        candidates = range(offset, offset + len(options))
        valid = [i for i in candidates if branches[i]["valid"]]
        winner = max(valid, key=lambda i: (progress[i], value[i]), default=offset)
        selected.append(starts[winner][1])
        best_real = max((branches[i]["progress"] for i in valid), default=None)
        exact = branches[winner]["progress"] if valid else None
        diagnostic = {
            "proposed": len(options), "invalid": len(options) - len(valid),
            "max_depth": max(played[i] for i in candidates),
            "picked_progress": progress[winner], "picked_real_progress": exact,
            "best_real_progress": best_real, "path_depth": played[winner],
            "any_completion": best_real is not None and fulfilled(kind, best_real),
            "predicted_completion": fulfilled(kind, progress[winner]),
            "picked_completion": exact is not None and fulfilled(kind, exact),
            "best_progress_picked": exact is not None and exact == best_real,
            "value_tied": bool(valid) and sum(progress[i] == progress[winner] for i in valid) > 1,
            "first_actor_action": root_moves[winner][first[owners[winner]][0]],
            "picked_action": root_moves[winner][starts[winner][1]],
        }
        if record_paths:
            ordered = [winner] + [i for i in candidates if i != winner]
            diagnostic["paths"] = [
                {"root_index": starts[i][1], "moves": paths[i], "progress": progress[i],
                 "value": value[i]} for i in ordered
            ]
        diagnostics.append(diagnostic)
        offset += len(options)
    return selected, diagnostics


def play_batch(request, model, roots, depth, width, dev, profile=UNPROFILED):
    rows = request("begin", roots=[row["id"] for row in roots])
    catalogs = [row["goals"] for row in rows]
    inputs = packed((row["frame"] for row in rows), dev, profile)
    with profile.model("encode", len(rows)):
        h, z, _ = model.encode_packed(inputs)
    chosen, goals, targets = select_goals(model, h, z, catalogs, profile)
    selected = [catalog[i] for catalog, i in zip(catalogs, chosen, strict=True)]
    request("goals", choices=chosen)
    root_stats = [None] * len(rows)
    decisions, search_decisions = 0, 0
    for ply in range(128):
        ids = [i for i, row in enumerate(rows) if row["moves"]]
        if not ids:
            break
        if ply:
            inputs = packed((rows[i]["frame"] for i in ids), dev, profile)
            with profile.model("encode", len(ids)):
                h, z, _ = model.encode_packed(inputs)
        move_lists = [rows[i]["moves"] for i in ids]
        orders = actor_orders(model, h, z, goals[ids], targets[ids], move_lists, width if depth else 1, profile)
        best = [order[0] for order in orders]
        if depth:
            active = [i for i, options in enumerate(orders) if len(options) > 1]
            if active:
                picked, stats = search(
                    request, model, h[active], z[active], goals[[ids[i] for i in active]],
                    targets[[ids[i] for i in active]], [ids[i] for i in active],
                    [move_lists[i] for i in active], [orders[i] for i in active], depth, profile,
                )
                for i, choice, diagnostic in zip(active, picked, stats, strict=True):
                    best[i] = choice
                    if not ply:
                        root_stats[ids[i]] = diagnostic
                search_decisions += len(active)
        actions = [None] * len(rows)
        for i, choice in zip(ids, best, strict=True):
            actions[i] = choice
        rows = request("commit", choices=actions)
        decisions += len(ids)
    if any(row["moves"] for row in rows):
        raise RuntimeError("actor failed to finish its turn")
    results = request("results")
    return ([{**row, "goal": goal, **result, "search": diagnostic} for row, goal, result, diagnostic in
             zip(roots, selected, results, root_stats, strict=True)], decisions, search_decisions)


def summarize(rows):
    report = {}
    for kind, name in enumerate(("reach", "defend", "bank")):
        matches = [r for r in rows if r["goal"]["kind"] == kind]
        start = [r["search"] for r in matches if r["search"] is not None]
        report[name] = {
            "turns": len(matches), "fulfilled": sum(fulfilled(kind, r["end"]) for r in matches),
            "fulfilled_after_reply": sum(fulfilled(kind, r["reply"]) for r in matches),
            "evaluated_starts": len(start),
            **{key: sum(row[key] for row in start) for key in (
                "any_completion", "picked_completion", "predicted_completion", "best_progress_picked",
                "value_tied", "invalid",
            )},
            "full_depths": dict(sorted(Counter(row["max_depth"] for row in start).items())),
        }
    report["terminal"] = dict(sorted(Counter(r["outcome"] for r in rows).items()))
    report["actions"] = sum(r["plies"] for r in rows)
    return report


def paired(control, searched):
    result = {}
    for kind, name in enumerate(("reach", "defend", "bank")):
        by_map = defaultdict(list)
        changes = Counter()
        for a, b in zip(control, searched, strict=True):
            assert a["id"] == b["id"] and a["goal"] == b["goal"]
            if a["goal"]["kind"] == kind:
                old, new = fulfilled(kind, a["end"]), fulfilled(kind, b["end"])
                changes["gained"] += int(new and not old)
                changes["lost"] += int(old and not new)
                by_map[a["seed"]].append(int(new) - int(old))
        if by_map:
            delta = np.asarray([np.mean(x) for x in by_map.values()])
            sample = np.random.default_rng(48206).choice(delta, (2000, len(delta)), replace=True).mean(1)
            result[name] = {**changes, "maps": len(delta), "map_mean_delta": float(delta.mean()),
                            "map_paired_95": np.quantile(sample, [.025, .975]).tolist()}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replay-input", type=Path, required=True)
    parser.add_argument("--seed-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depths", nargs="+", type=int, default=(0, 3, 5))
    parser.add_argument("--paths", type=int, default=5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--games", type=int)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--profile", choices=("wall", "fenced"),
                        help="time the pipeline, optionally draining MPS around readback")
    parser.add_argument("--repeat-roots", type=int, default=1,
                        help="repeat the same saved roots as independent boards for a load test")
    args = parser.parse_args()
    if min(args.depths) < 0 or min(args.paths, args.batch, args.repeat_roots) < 1:
        parser.error("depths must be nonnegative and paths, batch, and repeats must be positive")
    if args.profile == "fenced" and args.device != "mps":
        parser.error("fenced profiling requires MPS")
    try:
        require_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    torch.set_num_threads(4)
    start = time.monotonic()
    model, checkpoint = load(args.checkpoint, args.device)
    if checkpoint["arm"] != "units256":
        parser.error("probe requires a units256 checkpoint")
    games = args.games or len(json.loads(args.seed_file.read_text())["seeds"])
    command = [str(args.engine.resolve()), "graph-actor-search-probe",
               "--replay-input", str(args.replay_input.resolve()), "--seed-file", str(args.seed_file.resolve()),
               "--games", str(games), "--max-turns", "30", "--native-workers", "8"]
    arms, rows_by_depth = {}, {}
    passes = []
    profile = ProbeProfile(args.profile)
    with engine_session(command, profile) as (request, roots):
        preparation = time.monotonic() - start
        roots *= args.repeat_roots
        for depth in args.depths:
            profile.samples.clear()
            profile.work.clear()
            then = time.monotonic()
            trace, decisions, search_count = [], 0, 0
            for i in range(0, len(roots), args.batch):
                rows, count, searched = play_batch(
                    request, model, roots[i:i + args.batch], depth, args.paths, args.device, profile)
                trace.extend(rows)
                decisions += count
                search_count += searched
            rows_by_depth[str(depth)] = trace
            arms[str(depth)] = {**summarize(trace), "decisions": decisions,
                                "search_decisions": search_count, "seconds": time.monotonic() - then}
            print(json.dumps({"depth": depth, **arms[str(depth)]}), flush=True)
            if args.profile:
                results = profile.summary()
                arms[str(depth)]["profile"] = {"host": results, "rust": request("timings")}
                passes.append({"depth": depth, **arms[str(depth)]})
    arms_paired = {depth: paired(rows_by_depth["0"], rows) for depth, rows in rows_by_depth.items()
                   if depth != "0" and "0" in rows_by_depth}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "device": args.device, "paths": args.paths, "batch": args.batch,
        "profile": args.profile, "repeat_roots": args.repeat_roots,
        "seed_file": str(args.seed_file), "replay_input": str(args.replay_input),
        "maps": games, "roots": len(roots), "preparation": preparation,
        "comparison": arms_paired, "arms": arms, "rows": rows_by_depth, "profile_passes": passes,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
