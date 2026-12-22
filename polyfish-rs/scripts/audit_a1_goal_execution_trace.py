"""Replay the same saved board and goal with A1 and goal-guided Strategist."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

from audit_a1_exact_endpoints import DATA, engine_args
from audit_a1_prefix_training import probe
from prepare_action_dependency_corpus import PANEL, SEED_DIR
from run_action_sequence_experiment import clean_env
from world_pilot_actor_search import END_TURN
from world_pilot_root_online import round_dir, sha256


def learned_turn(request, ids):
    remaining = set(ids)
    sequences = {ident: [] for ident in ids}
    endpoints = {}
    for _ in range(128):
        rows = request("arena_native_step", single_move=False, stop_after_turn=True, trace_moves=True)
        if [row["id"] for row in rows] != ids:
            raise ValueError("the learned actor changed the saved root order")
        for row in rows:
            ident = row["id"]
            if ident in remaining:
                actions = row["committed_moves"]
                if not actions or len(actions) != row["applied"]:
                    raise ValueError("the committed move trace is incomplete")
                sequences[ident].extend(actions)
                if row["turn_done"]:
                    endpoints[ident] = row["progress"]
                    remaining.remove(ident)
        if not remaining:
            return [sequences[ident] for ident in ids], endpoints
    raise ValueError("the learned actor exceeded the turn action guard")


def record_choices(request, archived):
    for begin in range(0, len(archived), 32):
        rows = archived[begin:begin + 32]
        ids = [row["id"] for row in rows]
        boards = request("begin", roots=ids)
        for kind in range(3):
            selected = []
            for entry, board in zip(rows, boards, strict=True):
                choices = [i for i, goal in enumerate(board["goals"]) if goal["kind"] == kind]
                if not choices:
                    continue
                original = board["goals"].index(entry["goal"])
                selected.append((entry["id"], original if original in choices else choices[0]))
            if selected:
                yield selected


def trace(request, archived, strategist, *, collect_strategist):
    rows = []
    for batch in record_choices(request, archived):
        ids, choices = (list(seq) for seq in zip(*batch, strict=True))
        request("begin", roots=ids)
        if request("native_plan", choices=choices) != choices:
            raise ValueError("the learned planner did not keep the fixed goal")
        slate = request("native_search")
        if collect_strategist:
            traces = request("trace_saved_turn", sequences=[None] * len(ids))
            strategist.update({pair: result for pair, result in zip(batch, traces, strict=True)})
        sequences, endpoints = learned_turn(request, ids)
        request("begin", roots=ids)
        request("goals", choices=choices)
        actual = request("trace_saved_turn", sequences=sequences)
        for pair, row, paths, codes in zip(batch, actual, slate, sequences, strict=True):
            control = strategist[pair]
            if row["progress"] != endpoints[row["id"]] or paths[0]["moves"][0] != codes[0]:
                raise ValueError("the exact turn did not reproduce the native actor")
            if any(row[key] != control[key] for key in ("seed", "turn", "seat", "goal", "start", "start_progress")):
                raise ValueError("Strategist and A1 need the same starting board and goal")
            rows.append({"strategist": control, "learned": row, "initial_paths": paths})
    return rows


def completion(rows, side):
    counts = {name: Counter() for name in ("reach", "defend", "reserve")}
    for pair in rows:
        row = pair[side]
        kind = row["goal"]["kind"]
        success = 2 if kind == 1 else 0
        metric = counts[("reach", "defend", "reserve")[kind]]
        metric["turns"] += 1
        metric["met_at_start"] += row["start_progress"] == success
        metric["met_at_end"] += row["achieved"]
        metric["newly_met"] += row["achieved"] and row["start_progress"] != success
        metric["retained"] += row["achieved"] and row["start_progress"] == success
        metric["met_after_reply"] += row["reply_progress"] == success
        metric["first_action_end_turn"] += row["actions"][0]["code"][0] == END_TURN
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "proposal", "original", "continual", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archived = json.loads((DATA / "pass_diagnostic.json").read_text())["saved"]["rows"]
    strategist = {}
    summary = {}
    for arm in (args.original, *sorted(args.continual.glob("round_0[1-3]"))):
        checkpoint = arm / "world.pt"
        sidecar = round_dir(checkpoint, sha256(checkpoint))
        config = SimpleNamespace(engine=args.engine, checkpoint=checkpoint, metal_weights=sidecar / "metal",
                                 batch=32, seed_file=SEED_DIR / "test_seeds.json", replay_input=PANEL)
        env = {**clean_env(), "POLYFISH_LATENT_PROPOSAL": str(args.proposal),
               "POLYFISH_LATENT_SEQUENCE_RANKED_FOLLOWUPS": "128",
               "POLYFISH_PILOT_ROOT_RANKER": str(sidecar / "root_ranker.safetensors")}
        with probe(engine_args(config, "saved", archived), env) as (request, _):
            rows = trace(request, archived, strategist, collect_strategist=not strategist)
        with gzip.open(args.output / f"{arm.name}.json.gz", "wt", compresslevel=3) as stream:
            json.dump(rows, stream, allow_nan=False, separators=(",", ":"))
        summary[arm.name] = {side: completion(rows, side) for side in ("learned", "strategist")}
        print(arm.name, json.dumps(summary[arm.name]), flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
