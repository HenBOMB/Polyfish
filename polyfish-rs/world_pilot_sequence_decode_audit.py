"""Audit cached whole-sequence scores on fixed five-action opportunities."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors import safe_open
import torch

from world_pilot_graph import goal_codes
from world_pilot_graph_eval import load
from world_pilot_actor_search import END_TURN, engine_session, fulfilled
from world_pilot_latent_arena import encode
from world_pilot_sequence_metrics import paired_rate
from world_pilot_sequence_model import END, PAD, canonicalize, load_sequence_checkpoint


HERE = Path(__file__).resolve().parent
DIAGNOSTICS = HERE / "diagnostics"
EXPERIMENT = DIAGNOSTICS / "latent_sequence_generation_20261207"
TEACHER = EXPERIMENT / "a1_teacher"
WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128, END)


def identity(path):
    with path.open("rb") as file:
        return {"path": str(path.resolve()), "sha256": file_digest(file, "sha256").hexdigest()}


def check_exports(model, native):
    with safe_open(native, framework="pt") as exported:
        for name, tensor in model.state_dict().items():
            if not torch.equal(tensor, exported.get_tensor(f"generator.{name}")):
                raise ValueError(f"Python and native generator weights differ at {name}")


def complete(moves, replay):
    return len(moves) == replay["legal_prefix"] == 5 and all(code[0] != END_TURN for code in moves)


def tally(label, rows):
    counts = Counter(requests=len(rows), feasible=sum(row["restricted"]["status"] == "found" for row in rows))
    exact_start_ids = set()
    for row in rows:
        if label == "archived":
            moves, replay = row["archived"], row["archived_replay"]
        elif label == "forced_argmax":
            moves, replay = row["forced_argmax"], row["forced_replay"]
        else:
            result = row["decoded"][label]
            moves, replay = result["moves"], row["replay"][label]
            counts["simulated_edges"] += result["nodes"]
            counts["search_capped"] += result["status"] == "capped"
        counts["shadow_or_raw_full_five"] += len(moves) == 5
        if complete(moves, replay):
            counts["exact_five"] += 1
            counts["on_restricted_feasible"] += row["restricted"]["status"] == "found"
            counts["exact_five_goal"] += fulfilled(row["goal"]["kind"], replay["end_progress"])
            counts["fixed_top_root_exact_five"] += row["root_rank"] == 0
            exact_start_ids.add(row["id"])
    return {**counts, "starts_with_exact_five": len(exact_start_ids),
            "rate_all": counts["exact_five"] / counts["requests"],
            "rate_feasible": counts["on_restricted_feasible"] / counts["feasible"] if counts["feasible"] else None}


def paired(rows, left, right):
    arms = (defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]))
    for row in rows:
        if row["restricted"]["status"] != "found":
            continue
        for arm, name in zip(arms, (left, right), strict=True):
            counts = arm[row["seed"]]
            counts[0] += complete(row["decoded"][name]["moves"], row["replay"][name])
            counts[1] += 1
    return paired_rate(*arms) if all(arms) else None


def summarize(rows):
    labels = ("archived", "forced_argmax", "greedy", "greedy_solver", "solver", *(f"tree_{width}" for width in WIDTHS))
    oracles = {key: Counter(row[key]["status"] for row in rows) for key in ("restricted", "unrestricted")}
    for row in rows:
        if row["restricted"]["status"] == "found" and row["unrestricted"]["status"] != "found":
            raise ValueError("tactical witness missing from unrestricted reachability")
        if row["restricted"]["status"] == "exhausted" and any(
            complete(result["moves"], row["replay"][key]) for key, result in row["decoded"].items()
        ):
            raise ValueError("exact replay contradicted exhausted tactical search")
    first_width = Counter()
    for row in rows:
        found = next((width for width in WIDTHS if complete(row["decoded"][f"tree_{width}"]["moves"],
                                                            row["replay"][f"tree_{width}"])), None)
        first_width[str(found) if found is not None else "none"] += 1
    return {"requests": len(rows), "board_starts": len({row["id"] for row in rows}),
            "map_seeds": len({row["seed"] for row in rows}), "oracle": oracles,
            "decoder": {label: tally(label, rows) for label in labels},
            "first_width_with_exact_five": first_width,
            "paired_on_feasible": {"greedy": paired(rows, "greedy_solver", "greedy"),
                                   **{f"tree_{w}": paired(rows, "solver", f"tree_{w}") for w in WIDTHS}}}


@torch.inference_mode()
def run(args, request, available, reference, backbone, generator):
    vocabulary = generator.codes[:END].tolist()
    all_codes = generator.codes.tolist() + [None]
    roots = reference["rows"][:args.limit]
    indexed = {row["id"]: row for row in available}
    for row in roots:
        if indexed.get(row["id"]) != {field: row[field] for field in ("id", "seed", "seat", "turn")}:
            raise ValueError("replayed start differs from the archived panel")
    results = []
    timing = Counter()
    parity = Counter()
    for offset in range(0, len(roots), args.batch):
        block = roots[offset:offset + args.batch]
        start = perf_counter()
        boards = request("begin", roots=[row["id"] for row in block])
        chosen = [board["goals"].index(row["goal"]) for board, row in zip(boards, block, strict=True)]
        request("goals", choices=chosen)
        recorded = [[(i, path) for i, path in enumerate(row["paths"]) if path["moves"][0][0] != END_TURN]
                    for row in block]
        flat = [(i, path) for i, entries in enumerate(recorded) for _, path in entries]
        for i, path in flat:
            if boards[i]["moves"][path["root_index"]] != path["moves"][0]:
                raise ValueError("archived first move differs from the replayed legal list")
        timing["prepare_roots"] += perf_counter() - start
        if not flat:
            continue

        start = perf_counter()
        h, z = encode(backbone, boards, "cpu")
        owners = [i for i, _ in flat]
        first = torch.tensor([path["moves"][0] for _, path in flat])
        goals = torch.tensor([goal_codes([row["goal"]])[0] for row in block])[owners]
        scores = generator(h[owners], z[owners], goals, first)
        if not torch.isfinite(scores).all():
            raise ValueError("non-finite generator scores")
        tactical = scores[:, :, :END].numpy()
        order = np.argsort(-tactical, axis=2, kind="stable")
        ranks = np.empty(order.shape, dtype=np.uint16)
        np.put_along_axis(ranks, order, np.arange(1, END + 1, dtype=np.uint16)[None, None, :], axis=2)
        forced = order[:, :, 0].tolist()
        scores[:, :, END] = -torch.inf
        native_draft = canonicalize(scores.argmax(-1), first).tolist()
        timing["encode_score_and_rank"] += perf_counter() - start

        start = perf_counter()
        requests = []
        forced_sequences = []
        j = 0
        for entries in recorded:
            cards = []
            sequences = []
            for _, path in entries:
                card = {"index": path["root_index"], "ranks": ranks[j].tolist()}
                cards.append(card)
                root = path["moves"][:1]
                sequences.append(root + [all_codes[token] for token in forced[j]])
                parity["paths"] += 1
                parity["matching_archived_draft"] += root + [all_codes[token] for token in native_draft[j]
                                                              if token != PAD] == path["moves"]
                j += 1
            requests.append(cards)
            forced_sequences.append(sequences)
        replies = request("sequence_decode_audit", vocabulary=vocabulary, boards=requests, widths=WIDTHS,
                          decoder_nodes=args.decoder_nodes, oracle_nodes=args.oracle_nodes)
        forced_replay = request("audit_many", sequences=forced_sequences)
        timing["search_replay_and_protocol"] += perf_counter() - start
        for row, entries, outcomes, sequences, audits in zip(block, recorded, replies, forced_sequences,
                                                           forced_replay, strict=True):
            for (rank, old), outcome, sequence, replay in zip(entries, outcomes, sequences, audits, strict=True):
                if outcome["root"] != old["moves"][0] or outcome["root_index"] != old["root_index"]:
                    raise ValueError("search changed a fixed first move")
                results.append({**{field: row[field] for field in ("id", "seed", "seat", "turn", "goal")},
                                "root_rank": rank, "archived": old["moves"], "archived_replay": old,
                                "forced_argmax": sequence, "forced_replay": replay, **outcome})
        print(f"{args.panel}: {offset + len(block)}/{len(roots)} boards, {len(results)} non-EndTurn roots", flush=True)

    if parity["matching_archived_draft"] < parity["paths"] * 0.99:
        raise ValueError(f"Python and archived native drafts disagree: {parity}")
    return {"summary": summarize(results), "timing_seconds": timing, "parity": parity, "rows": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("exact", "balanced"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=HERE / "target/profiling/world_pilot")
    parser.add_argument("--replay", type=Path, default=DIAGNOSTICS / "strategist_20261207/fresh_training_panel")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--decoder-nodes", type=int, default=128)
    parser.add_argument("--oracle-nodes", type=int, default=4096)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if min(args.batch, args.threads, args.decoder_nodes, args.oracle_nodes, args.limit or 1) < 1:
        parser.error("limits and budgets must be positive")
    torch.set_num_threads(4)
    archive = TEACHER / f"eval_a1/mask_{args.panel}.json"
    reference = json.loads(archive.read_text())
    artifacts = reference["experiment"]
    checkpoint = Path(artifacts["checkpoint"]["path"])
    native = Path(artifacts["sequence_generator"]["path"])
    seed_file = Path(artifacts["seed_manifest"]["path"])
    for key, path in (("checkpoint", checkpoint), ("sequence_generator", native), ("seed_manifest", seed_file)):
        if identity(path)["sha256"] != artifacts[key]["sha256"]:
            raise ValueError(f"archived {key} changed")
    backbone = load(checkpoint, "cpu")[0]
    generator = load_sequence_checkpoint(native.with_suffix(".pt"), backbone_digest=artifacts["checkpoint"]["sha256"])
    check_exports(generator, native)
    maps = len(json.loads(seed_file.read_text())["seeds"])
    command = [str(args.engine.resolve()), "graph-actor-search-probe", "--games", str(maps), "--max-turns", "30",
               "--native-workers", str(args.threads), "--native-batch-size", str(args.batch),
               "--fixed-policy", "strategist", "--replay-input", str(args.replay.resolve()), "--seed-file", str(seed_file)]
    with engine_session(command) as (request, available):
        if args.panel == "balanced":
            available = request("dense_roots")
        report = run(args, request, available, reference, backbone, generator)
    report.update({"panel": args.panel, "inputs": {"archive": identity(archive), "engine": identity(args.engine),
                   "backbone": identity(checkpoint), "generator": identity(native.with_suffix(".pt")),
                   "replay": str(args.replay.resolve())}, "budget": {"decoder": args.decoder_nodes,
                   "oracle": args.oracle_nodes, "widths": WIDTHS, "batch": args.batch, "threads": args.threads}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"oracle": report["summary"]["oracle"], "parity": report["parity"],
                      "timing_seconds": report["timing_seconds"]}))


if __name__ == "__main__":
    main()
