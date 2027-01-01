"""Play paired maps against full goal-bound Strategist and audit complete turns."""

import argparse
import hashlib
import json
from collections import Counter
from ctypes import c_int32
from pathlib import Path
from time import perf_counter

from . import PILOT, SUITE, load_seed_file
from .executor import FROZEN_GENERATOR, OUT, RUN, exchange, request, seed_args, stream
from .metrics import game_stats
from .predictor import CHECKPOINT

POLICY = RUN / "dual/budget/fan4/policy"
EDGE_CAP = 20
REVEAL = {
    "control": (False, 0),
    "assign": (True, 0),
    "protect": (False, 2),
    "both": (True, 2),
}
ARMS = ("strategist", "goals", "mcts", "root", "latent", *REVEAL)
GENERATOR = RUN / "generator" / "continued" / "p65.f32"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path=SUITE):
    entries = json.loads(path.read_text())["seeds"]
    if not entries or len(entries) != len({map_key(r["seed"]) for r in entries}):
        raise ValueError("need unique map seeds")
    if any(not (r.get("tribe1") and r.get("tribe2")) for r in entries):
        raise ValueError("each map requires an ordered tribe pair")
    return entries


def config(arm, mode):
    if arm == "goals":
        return dict(config("strategist", mode), select_goals=True)
    if arm in REVEAL:
        cfg = config("latent", mode)
        unique, slots = REVEAL[arm]
        return dict(
            cfg,
            directory=str(POLICY),
            unique_exploration=unique,
            reveal_budget=slots,
        )
    cfg = {
        "kind": {"strategist": "bound", "mcts": "mcts", "root": "policy", "latent": "metal"}[arm],
        "directory": str(OUT),
        "depth": 1 if arm in ("root", "strategist") else 10,
        "width": 1 if arm in ("root", "strategist") else 12,
        "margin": 0.75,
        "burst": 3 if arm == "latent" else 1,
        "audit": True,
        "fog_audit": True,
        "full_strategist": True,
        "might": mode == "might",
    }
    if arm == "mcts":
        cfg["simulations"] = 100
    if arm == "latent":
        cfg.update(
            rerank=True,
            binary=True,
            overlap=True,
            transitions=True,
            envelope=True,
            generator=str(GENERATOR),
            pruning={
                "beam": 24,
                "children": 6,
                "through": 9,
                "prior": 0,
                "reorder": 1,
                "margin": 1.1,
                "after_goals": True,
            },
        )
    return cfg


def check_games(data, arm, mode):
    games = data["games"]
    if arm in REVEAL:
        if data["usage"]["budget"]["cap"] != EDGE_CAP:
            raise ValueError("wrong edge cap")
        arm = "latent"
    expected_mode = {"might": 4, "domination": 2}[mode]
    for g in games:
        if g["game_mode"] != expected_mode or g["board_size"] != 11:
            raise ValueError("invalid game_mode")
        if g["opponent"] != "strategist" or not g["goal_bound_opponent"] or not g["terminal"]:
            raise ValueError("invalid opponent")
        if g["bound_routes"]["actions"] <= 0 or g["bound_routes"]["planner_turns"] <= 0:
            raise ValueError("invalid bound_routes")
        if g["results"][0] not in (-1, 0, 1) or g["results"][0] != -g["results"][1]:
            raise ValueError("invalid results")
        if mode == "might" and (g["outcome"]["ending"] == "turn_cap") != (g["results"][0] == 0):
            raise ValueError("Might draws require a turn cap")
        if arm != "latent" and any(len(t["plan"]) != 1 or t["used"] != 1 for t in g["traces"]):
            raise ValueError("expected single-action plans")
        if arm == "mcts":
            m = g["mcts"]
            if m["forced"] + m["searched"] != len(g["traces"]):
                raise ValueError("invalid search statistics")
            if m["simulations"] != 100 * m["searched"] or m["max_depth"] > 10:
                raise ValueError("invalid search statistics")
    if arm == "strategist":
        for left, right in zip(games[::2], games[1::2], strict=True):
            if left["results"] != right["results"] or left["outcome"] != right["outcome"]:
                raise ValueError(f"mirror mismatch at seed {left['seed']}")
            for a, b in ((left, right), (right, left)):
                for key in ("actions", "orders", "turns"):
                    route_key = "planner_turns" if key == "turns" else key
                    if a["metrics"][key] != b["bound_routes"][route_key]:
                        raise ValueError(f"mirror mismatch in {key}")
    if arm in ("root", "latent") and not data["performance"]["device"]:
        raise ValueError("missing inference device")
    if arm == "latent":
        if data["rank"] != "full" or data["usage"]["device"] != "mps":
            raise ValueError("invalid rank")
        if data["usage"]["source"] != "long1" or not data["usage"]["steps"]:
            raise ValueError("invalid usage")


def paired_results(games, entries):
    expected = [(row["seed"], seat) for row in entries for seat in (1, 2)]
    if [(g["seed"], g["seat"]) for g in games] != expected:
        raise ValueError("wrong map or seat order")
    return [g["results"][g["seat"] - 1] for g in games]


def wdl(scores):
    counts = Counter(scores)
    return [counts[i] for i in (1, 0, -1)]


def goal_fork_stats(games, limit):
    roots = better = changed = 0
    deltas = []
    for g in games:
        if "goal_fork" not in g:
            continue
        fork = g["goal_fork"]
        control, *others = fork["branches"]
        turn = fork["turn"]
        details = [row for row in g["turn_details"] if row["turn"] == turn]
        moves = [move for row in g["traces"] if row["turn"] == turn for move in row["plan"][: row["used"]]]
        if (
            len(details) != 1
            or control["orders"] != details[0]["orders"]
            or control["completed"] != details[0]["completed"]
            or control["moves"] != moves
            or control["result"] != g["results"][g["seat"] - 1]
        ):
            raise ValueError("goal fork control diverged from the live game")
        if not others or len(others) != min(limit, fork["available"]):
            raise ValueError("wrong number of goal alternatives")
        roots += 1
        better += any(row["result"] > control["result"] for row in others)
        for row in others:
            if row["orders"] == control["orders"] or row["result"] not in (-1, 0, 1):
                raise ValueError("invalid goal alternative")
            changed += row["moves"] != moves
            delta = row["result"] - control["result"]
            deltas.append((delta > 0) - (delta < 0))
    return {
        "roots": roots,
        "roots_with_better_result": better,
        "different_turns": changed,
        "better_same_worse": wdl(deltas),
    }


def summarize(games, entries, baseline):
    scores = paired_results(games, entries)
    counts = Counter()
    for game in games:
        counts.update(game_stats(game))
    deltas = [v - b for v, b in zip(scores, baseline, strict=True)]
    by_map = [a + b for a, b in zip(deltas[::2], deltas[1::2], strict=True)]
    return {
        "wdl": wdl(scores),
        "paired_wdl": wdl((d > 0) - (d < 0) for d in deltas),
        "map_wdl": wdl((d > 0) - (d < 0) for d in by_map),
        "counts": dict(counts),
    }


def fixtures(seed_file=SUITE, smoke=False):
    entries = manifest(seed_file)
    if smoke:
        if len(entries) < 12:
            raise ValueError("smoke requires twelve tribe pairs")
        entries = [dict(row, seed=99100900 + i) for i, row in enumerate(entries[:12])]
    return entries


def inputs(suite, cfg, selector=None):
    files = [suite, PILOT]
    if cfg.get("select_goals"):
        if not selector:
            raise ValueError("goals requires --selector")
        files.extend([selector, CHECKPOINT])
    if cfg["kind"] != "bound":
        files.append(Path(cfg["directory"]) / "actor.f32")
    if cfg["kind"] == "metal":
        files.extend([GENERATOR, RUN / "readout.pt", CHECKPOINT])
    return files


def map_key(seed):
    """Match the signed seed and sign folding in the board generator."""
    return min(abs(c_int32(seed).value), 2**31 - 1)


def verify_decisions(data):
    roots = switches = branches = 0
    for game in data["games"]:
        turns = {row["turn"]: row["orders"] for row in game["turn_details"]}
        for row in game["goal_decisions"]:
            if (
                turns.pop(row["turn"], None) != row["orders"]
                or not 0 <= row["pick"] < row["options"] <= 5
                or (row["pick"] == 0) != (row["orders"] == row["control"])
            ):
                raise ValueError("executed orders differ from goal selection")
            if row["options"] > 1:
                roots += 1
                switches += row["pick"] != 0
                branches += row["options"]
        if turns or len(game["goal_decisions"]) != len(game["turn_details"]):
            raise ValueError("unaccounted player turn")
    usage = data["usage"]
    if (roots, switches, branches) != (usage["roots"], usage["switches"], usage["branches"]):
        raise ValueError("missing goal decisions")


def run(arms, mode, output, seed_file=SUITE, smoke=False, goal_forks=0, selector=None):
    if len(arms) != len(set(arms)):
        raise ValueError("duplicate arm")
    entries = fixtures(seed_file, smoke)
    if goal_forks and (list(arms) != ["strategist"] or goal_forks not in range(1, 5)):
        raise ValueError("goal forks require the strategist arm alone and 1 to 4 alternatives")
    if goal_forks and {map_key(s) for s in load_seed_file()}.intersection(
        map_key(r["seed"]) for r in entries
    ):
        raise ValueError("goal forks require --smoke or a seed file outside the fixed evaluation panel")
    output.mkdir(parents=True, exist_ok=False)
    suite = output / "seeds.json"
    suite.write_text(json.dumps({"seeds": entries}, separators=(",", ":")))
    baseline = None
    for arm in arms:
        cfg = config(arm, mode)
        if goal_forks:
            cfg["goal_forks"] = goal_forks
        hashes = {p.name: digest(p) for p in inputs(suite, cfg, selector)}
        if GENERATOR.name in hashes and hashes[GENERATOR.name] != FROZEN_GENERATOR:
            raise ValueError("generator changed since pruning study")
        start = perf_counter()
        if arm == "goals":
            from .goals import GoalSelector

            engine = GoalSelector(selector, [entry["seed"] for entry in entries])
            data = exchange(cfg, engine, *seed_args(None, len(entries), suite), "goals", 8)
            verify_decisions(data)
        elif cfg["kind"] == "metal":
            data = stream(
                None,
                cfg,
                len(entries),
                "full",
                seed_file=suite,
                readout=RUN / "readout.pt",
                edge_cap=EDGE_CAP if arm in REVEAL else None,
            )
        else:
            data = request(None, cfg, games=len(entries), seed_file=suite)
        data.update(
            wall=perf_counter() - start,
            arm=arm,
            mode=mode,
            seed_file=str(suite),
            sha256=hashes,
            entries=entries,
        )
        check_games(data, arm, mode)
        if baseline is None:
            baseline = paired_results(data["games"], entries)
        summary = summarize(data["games"], entries, baseline)
        if goal_forks:
            summary["goal_forks"] = goal_fork_stats(data["games"], goal_forks)
            print("Goal forks", summary["goal_forks"], flush=True)
        data.update(summary=summary, paired_against=arms[0])
        with (output / f"{arm}.json").open("x") as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)
        print(
            arm,
            "W/D/L",
            summary["wdl"],
            "better/same/worse vs",
            arms[0],
            summary["paired_wdl"],
            "by map",
            summary["map_wdl"],
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=ARMS, help="first variant is the paired baseline")
    parser.add_argument("--mode", choices=("might", "domination"), default="might")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed-file", type=Path, default=SUITE)
    seeds.add_argument("--smoke", action="store_true", help="use twelve fresh maps with fixed tribes")
    parser.add_argument(
        "--goal-forks",
        type=int,
        choices=range(1, 5),
        default=0,
        help="record alternative orders at one turn per seat in the Strategist mirror on non-panel maps",
    )
    parser.add_argument("--output", type=Path, required=True, help="new directory for seeds and game records")
    parser.add_argument("--selector", type=Path, help="frozen selector.pt for the goals arm")
    args = parser.parse_args()
    run(args.arms, args.mode, args.output, args.seed_file, args.smoke, args.goal_forks, args.selector)


if __name__ == "__main__":
    main()
