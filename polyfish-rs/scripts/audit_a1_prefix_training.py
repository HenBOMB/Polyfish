"""Measure native width-12 A1 on frozen goals and optionally the standard arena."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess

from audit_a1_exact_endpoints import DATA, engine_args, key
from prepare_action_dependency_corpus import PANEL, SEED_DIR
from run_action_sequence_experiment import (ENGINE_DIR, clean_env, identity, read_json,
                                            run_arena_process, write_json)
from world_pilot_actor_search import END_TURN, fulfilled, receive
from world_pilot_latent_arena import RANKED_FOLLOWUPS_ENV, play_saved_turns
from world_pilot_sequence_metrics import paired_routine_arena


WIDTH, DEPTH, RANK_WIDTH = 12, 5, 128
PANEL_SIZES = {"first": 64, "saved": 144}
TURN_FIELDS = ("progress", "achieved", "actions")


@contextmanager
def probe(command, env):
    with subprocess.Popen(command, cwd=ENGINE_DIR, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as process:
        def request(op, **fields):
            process.stdin.write(json.dumps({"op": op, **fields}, separators=(",", ":")) + "\n")
            process.stdin.flush()
            return receive(process, op=op)

        try:
            yield request, receive(process)
        finally:
            process.stdin.close()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def audit_batch(request, boards, archived):
    goals = [board["goals"].index(row["goal"]) for board, row in zip(boards, archived, strict=True)]
    if request("native_plan", choices=goals) != goals:
        raise ValueError("native planner did not restore the frozen goals")
    drafts = request("native_search")
    # Capture before EndTurn so passing has zero own-turn goal progress.
    audits = request("audit_many", sequences=[[draft["moves"] for draft in slate] for slate in drafts],
                     capture_endpoint=True)
    turns = play_saved_turns(request, [row["id"] for row in archived])
    rows = []
    for board, old, slate, replays, turn in zip(boards, archived, drafts, audits, turns, strict=True):
        position = key(old)
        legal = {tuple(move) for move in board["moves"]}
        roots = {tuple(draft["moves"][0]) for draft in slate}
        if len(roots) != len(slate) or len(slate) != min(WIDTH, len(legal)):
            raise ValueError(f"{position}: native search did not return the expected distinct roots")
        ranks = slate[0].get("ranked_followups", ())
        if len(ranks) != DEPTH - 1 or any(not 1 <= len(slot) <= RANK_WIDTH for slot in ranks):
            raise ValueError(f"{position}: malformed ranked follow-up readback")
        paths = []
        start = replays[0]["start_progress"]
        for draft, replay in zip(slate, replays, strict=True):
            length = len(draft["moves"])
            if (draft["moves"][0] != board["moves"][draft["root_index"]]
                    or not 1 <= replay["legal_prefix"] <= length == replay["length"] <= DEPTH
                    or replay["start_progress"] != start):
                raise ValueError(f"{position}: inconsistent exact replay of the native draft")
            path = {field: draft[field] for field in ("moves", "root_index", "progress", "value")}
            path.update({field: value for field, value in replay.items() if field != "endpoint_packed"})
            paths.append(path)
        chosen = paths[0]
        if start != old.get("start", start):
            raise ValueError(f"{position}: frozen initial goal progress changed")
        # Match the arena statistic, which excludes forced passes.
        pass_selected = chosen["moves"][0][0] == END_TURN
        immediate_pass = bool(turn["actor"]["immediate_passes"])
        can_act = any(move[0] != END_TURN for move in legal)
        if immediate_pass != (can_act and pass_selected) or (pass_selected and turn["progress"] != start):
            raise ValueError(f"{position}: native execution differs from the selected root")
        if turn["achieved"] != fulfilled(old["goal"]["kind"], turn["progress"]):
            raise ValueError(f"{position}: native own-turn goal attainment disagrees with exact progress")
        actual = {field: turn["actor"][field] if field == "actions" else turn[field] for field in TURN_FIELDS}
        previous = old["chosen12"]
        rows.append({**{field: old[field] for field in ("id", "seed", "seat", "turn", "goal")},
                     "start_progress": start, "can_act": can_act, "paths": paths,
                     "played_turn": {**actual, "immediate_pass": immediate_pass, "actor": turn["actor"]},
                     "archived_width12": {"chosen": previous, "played_turn": old["actual12"],
                                          "immediate_pass": can_act and previous["moves"][0][0] == END_TURN,
                                          "chosen_matches": all(chosen[f] == previous[f] for f in ("moves", "progress")),
                                          "played_turn_matches": actual == old["actual12"],
                                          "value_error": abs(chosen["value"] - previous["value"])}})
    return rows


def path_stats(paths):
    statuses = Counter(status for path in paths for status in path["position_status"][1:])
    reached = statuses["legal"] + statuses["illegal"]
    return {"paths": len(paths), "fully_legal_paths": sum(p["legal_prefix"] == p["length"] for p in paths),
            "mean_legal_prefix": sum(p["legal_prefix"] for p in paths) / len(paths) if paths else None,
            "illegal_followups": statuses["illegal"], "reached_followups": reached,
            "unreached_followups": statuses["unreached"],
            "illegal_followup_rate": statuses["illegal"] / reached if reached else None}


def summarize(rows):
    n = len(rows)
    chosen = [row["paths"][0] for row in rows]
    summary = {"boards": n, "can_act": sum(row["can_act"] for row in rows),
               "immediate_passes": sum(row["played_turn"]["immediate_pass"] for row in rows),
               "goals_achieved": sum(row["played_turn"]["achieved"] for row in rows),
               "boards_with_progress_gain": sum(row["played_turn"]["progress"] > row["start_progress"] for row in rows),
               "boards_with_progress_loss": sum(row["played_turn"]["progress"] < row["start_progress"] for row in rows),
               "chosen_drafts": path_stats(chosen),
               "chosen_nonpass_drafts": path_stats([path for path in chosen if path["moves"][0][0] != END_TURN]),
               "all_drafts": path_stats([path for row in rows for path in row["paths"]])}
    summary["immediate_pass_rate"] = summary["immediate_passes"] / n
    summary["archived_width12"] = {
        "chosen_matches": sum(row["archived_width12"]["chosen_matches"] for row in rows),
        "played_turn_matches": sum(row["archived_width12"]["played_turn_matches"] for row in rows),
        "max_value_error": max(row["archived_width12"]["value_error"] for row in rows),
    }
    return summary


def audit_panels(args, env):
    reference = read_json(args.reference)
    panels = {}
    for panel, expected in PANEL_SIZES.items():
        archived = reference[panel]["rows"]
        keys = [key(row) for row in archived]
        if len(keys) != expected or len(set(keys)) != expected:
            raise ValueError(f"{panel}: expected {expected} unique frozen positions")
        rows = []
        with probe(engine_args(args, panel, archived), env) as (request, roots):
            if panel == "first":
                live = request("arena_begin", compact=True)
                if [(key(row), row["id"]) for row in live] != [(key(row), row["id"]) for row in archived]:
                    raise ValueError("native opening boards differ from the frozen panel")
                rows.extend(audit_batch(request, live, archived))
            else:
                root_ids = {key(row): row["id"] for row in roots}
                if any(root_ids.get(key(row)) != row["id"] for row in archived):
                    raise ValueError("native saved starts differ from the frozen panel")
                for start in range(0, len(archived), args.batch):
                    block = archived[start:start + args.batch]
                    boards = request("begin", roots=[row["id"] for row in block])
                    rows.extend(audit_batch(request, boards, block))
        panels[panel] = {"summary": summarize(rows), "rows": rows}
        print(panel, json.dumps(panels[panel]["summary"], allow_nan=False), flush=True)
    return panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "checkpoint", "metal-weights", "proposal", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--root-ranker", type=Path)
    parser.add_argument("--reference", type=Path, default=DATA / "pass_diagnostic.json")
    parser.add_argument("--seed-file", type=Path, default=SEED_DIR / "test_seeds.json")
    parser.add_argument("--replay-input", type=Path, default=PANEL)
    parser.add_argument("--part", choices=("audit", "arena", "all"), default="audit")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--arena-mode", choices=("throughput", "routine"), default="throughput",
                        help="measure warmed throughput or run one cold pass")
    parser.add_argument("--arena-repetitions", type=int, default=2, help="timed repetitions in throughput mode")
    parser.add_argument("--arena-baseline", type=Path, help="reuse an exact matching cold routine arena result")
    parser.add_argument("--arena-compare", type=Path, help="pair the routine pass with a control arena by map and seat")
    parser.add_argument("--verify-reference", action="store_true",
                        help="require parity with archived width-12 selections and own-turn outcomes")
    args = parser.parse_args()
    if min(args.batch, args.arena_repetitions) < 1:
        parser.error("batch size and arena repetitions must be positive")
    if args.part == "arena" and args.verify_reference:
        parser.error("reference parity requires the frozen-goal audit")
    if (args.arena_baseline or args.arena_compare) and (args.arena_mode != "routine" or args.part == "audit"):
        parser.error("baseline reuse and cold paired comparisons require a routine arena")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    args.search_width = WIDTH
    assets = {"engine": args.engine, "checkpoint": args.checkpoint, "proposal": args.proposal,
              "metal_manifest": args.metal_weights / "metal_manifest.json"}
    env = {**clean_env(), "POLYFISH_LATENT_PROPOSAL": str(args.proposal), RANKED_FOLLOWUPS_ENV: str(RANK_WIDTH)}
    if args.root_ranker:
        env["POLYFISH_PILOT_ROOT_RANKER"] = str(args.root_ranker)
        assets["root_ranker"] = args.root_ranker
    if args.part != "arena":
        assets.update(reference=args.reference, seed_manifest=args.seed_file)
    report = {"artifacts": {name: identity(path) for name, path in assets.items()},
              "search_width": WIDTH, "search_depth": DEPTH, "ranked_followup_width": RANK_WIDTH}
    if args.arena_compare is not None:
        control = read_json(args.arena_compare)
        control = control.get("arena", control)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.part != "arena":
        seeds = read_json(args.seed_file)["seeds"]
        report["replay_archives"] = [identity(args.replay_input / f"{entry['seed']}.jsonl.gz") for entry in seeds]
        report["panels"] = audit_panels(args, env)
        if args.arena_baseline != args.output:
            write_json(args.output, report)
        if args.verify_reference:
            for name, panel in report["panels"].items():
                parity = panel["summary"]["archived_width12"]
                if (parity["chosen_matches"] != PANEL_SIZES[name] or parity["played_turn_matches"] != PANEL_SIZES[name]
                        or parity["max_value_error"] > 1e-5):
                    raise ValueError(f"{name}: generator-free baseline differs from archived width-12 A1: {parity}")
    if args.part != "audit":
        report["arena"] = run_arena_process(args, "arena", args.output, None, env, baseline=args.arena_baseline)
        try:
            if args.arena_compare is not None:
                report["arena_comparison"] = paired_routine_arena(control, report["arena"])
        finally:
            write_json(args.output, report)


if __name__ == "__main__":
    main()
