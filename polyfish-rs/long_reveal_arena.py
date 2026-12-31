"""Factorial test of exploration assignment and reveal-aware search on frozen long1."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from goal_executor import ROOT as PROJECT
from goal_executor_report import audit
from long_adaptive_arena import CONFIRM, settings
from long_dual_arena import BINARY as ORIGINAL
from long_dual_arena import FRESH, ROOT, arms_config, paths
from long_executor import RUN, SPLITS, stream
from long_fork_data import PLAY, SHARDS
from long_school import SETS, weights
from long_seed_arena import check_games, config, digest, manifest

STUDY = RUN / "reveal"
FITTED = "fan4c20"
PANELS = {
    "smoke": (99100900, 12),
    "pilot": (99101000, 48),
    **{f"match{i}": (99101000 + i * 1000, 120) for i in range(1, 7)},
}
TIMING = ("guard1", "guard2", "guard3")
ARMS = {
    "original": ("base", False, 0),
    "control": (FITTED, False, 0),
    "assign": (FITTED, True, 0),
    "protect": (FITTED, False, 2),
    "both": (FITTED, True, 2),
    "one": (FITTED, True, 1),
}
PRIMARY = ("control", "assign", "protect", "both")
BINARY = PROJECT / "target/release/world_pilot"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def write(file, data):
    with file.open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))


def fixtures():
    originals = manifest()
    used = {row["seed"] for row in originals}
    for base, n in (
        *SPLITS.values(),
        *PLAY.values(),
        *SHARDS.values(),
        *SETS.values(),
        *FRESH.values(),
        *((b, 100) for b in CONFIRM.values()),
    ):
        used.update(range(base, base + n))
    records = {}
    for panel, (start, n) in PANELS.items():
        new = range(start, start + n)
        need(used.isdisjoint(new), f"overlapping seeds {panel}")
        used.update(new)
        offset = 20 * ((int(panel[-1]) - 1) % 3) if panel.startswith("match") else 0
        data = [
            dict(originals[(i + offset) % len(originals)], seed=s)
            for i, s in enumerate(new)
        ]
        target = STUDY / panel / "seeds.json"
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            write(target, {"seeds": data})
        need(manifest(target) == data, "map list changed")
        records[panel] = digest(target)
    return records


def plan(arm, panel):
    base, unique, slots = ARMS[arm]
    spec = arms_config()[base]
    actor, head = paths(spec)
    timing = panel in TIMING
    cfg = settings("base", panel) if timing else config("latent", "might")
    cfg.update(
        directory=str(actor),
        unique_exploration=unique,
        reveal_budget=slots,
        fog_audit=not timing,
    )
    return cfg, head, spec.get("cap")


def lock(binary=BINARY):
    selected = json.loads((ROOT / "selection.json").read_bytes())["identities"]
    sources = {
        x: digest(PROJECT / x)
        for x in ("long_executor.py", "long_edge_budget.py", "long_spatial.py")
    }
    settings_by_arm = {}
    for arm, (base, _, _) in ARMS.items():
        spec = arms_config()[base]
        actor, head = paths(spec)
        hashes = dict(
            weights(),
            policy=digest(actor / "actor.f32"),
            readout=digest(head),
            cap=spec.get("cap"),
            executor=sources["long_executor.py"],
            scorer=sources["long_spatial.py"],
            edge_budget=sources["long_edge_budget.py"] if "cap" in spec else None,
            binary=digest(ORIGINAL),
        )
        need(
            all(selected[base][k] == v for k, v in hashes.items()),
            "changed frozen model or reference",
        )
        settings_by_arm[arm] = {
            "hashes": hashes,
            "game": plan(arm, "smoke")[0],
            "speed": plan(arm, "guard1")[0],
        }
    return {
        "arms": settings_by_arm,
        "binary": digest(binary),
        "seeds": fixtures(),
        "protocol": digest(STUDY / "protocol.json"),
    }


def check(games, arm, cfg):
    for game in games:
        for details in game["turn_details"]:
            order = details["orders"]
            if not cfg["fog_audit"]:
                need("fog" not in details, "unexpected audit overhead")
                continue
            fog = details["fog"]
            before = fog["original_orders"]
            if before is not None:
                need(
                    cfg["unique_exploration"] and before != order,
                    "unexpected goal change",
                )
                need(
                    [o for o in before if o[0] != 2] == [o for o in order if o[0] != 2],
                    "changed unrelated goals",
                )
                need(len(order) <= len(before), "more than original assignments")
            need(
                len(fog["original_targets"]) == len(before or order),
                f"invalid original targets in {arm}",
            )


def validate(data, arm, panel):
    cfg, _head, cap = plan(arm, panel)
    need(data["config"] == cfg, "configuration changed")
    use = data["usage"]
    need(use["device"] == "mps" and use["source"] == "long1", "wrong inference")
    need(use.get("budget", {}).get("cap") == cap, "wrong compute cap")
    if cap is not None:
        need(
            sum(use["steps"].values()) <= cap * use["roots"],
            "forecast work exceeds cap",
        )
    need(
        all(0 < t["used"] <= 3 for g in data["games"] for t in g["traces"]),
        "invalid commitment",
    )
    if panel in TIMING:
        need(
            all(
                g["game_mode"] == 2
                and not g["goal_bound_opponent"]
                and g["opponent"] == "strategist"
                for g in data["games"]
            ),
            "speed workload changed",
        )
        keys = {"split": panel}
    else:
        entries = manifest(STUDY / panel / "seeds.json")
        check_games(data, entries, "latent", "might")
        keys = {"seeds": [r["seed"] for r in entries]}
    data["stats"] = {
        key: [
            sum(v)
            for v in zip(*(g["metrics"][key] for g in data["games"]), strict=True)
        ]
        for key in ("met", "orders")
    }
    _, stats = audit(data, **keys)
    check(data["games"], arm, cfg)
    return stats


def generate(arm, panel, pinned=False, binary=BINARY):
    cfg, head, cap = plan(arm, panel)
    timing = panel in TIMING
    if pinned:
        for name in ("unique_exploration", "reveal_budget", "fog_audit"):
            cfg.pop(name)
    stamp = perf_counter()
    data = stream(
        panel if timing else None,
        cfg,
        120 if timing else PANELS[panel][1],
        "full",
        seed_file=None if timing else STUDY / panel / "seeds.json",
        binary=ORIGINAL if pinned else binary,
        readout=head,
        edge_cap=cap,
    )
    data["wall"] = perf_counter() - stamp
    return data


def parity(control):
    reference = generate("control", "smoke", True)
    for old, new in zip(reference["games"], control["games"], strict=True):
        stripped = [
            {k: v for k, v in t.items() if k != "fog"} for t in new["turn_details"]
        ]
        need(old == dict(new, turn_details=stripped), "reference game changed")
    return len(reference["games"])


def run(directory, panel, arm, identity, report, binary):
    folder = directory / panel
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / (arm + ".json")
    if file.exists():
        data = json.loads(file.read_bytes())
        need(identity == data["identity"], "mixed builds or protocols")
        stats = validate(data, arm, panel)
    else:
        need(not report, "missing report inputs")
        data = generate(arm, panel, binary=binary)
        stats = validate(data, arm, panel)
        if panel == "smoke" and arm == "control":
            data["parity"] = parity(data)
        need(identity["binary"] == digest(binary), "changed runner")
        data["identity"] = identity
        write(file, data)
    print(
        panel,
        arm,
        stats["wdl"],
        "loop",
        round(data["elapsed"], 3),
        "wall",
        round(data["wall"], 3),
        "lost",
        stats["held_lost"][1],
        "edges",
        sum(data["usage"]["steps"].values()),
        data["performance"].get("reveal"),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panels", nargs="+", choices=(*PANELS, *TIMING))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=PRIMARY)
    p.add_argument("--run", default="r1")
    p.add_argument("--binary", type=Path, default=BINARY)
    p.add_argument("--report", action="store_true")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    need(args.run.isidentifier(), "invalid run name")
    if args.preflight:
        print("Fixtures and frozen models verified", lock(args.binary)["seeds"].keys())
        return
    directory = STUDY / args.run
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / "frozen.json"
    frozen = lock(args.binary)
    if not file.exists():
        need(not args.report, "missing lock")
        write(file, frozen)
    need(
        frozen == json.loads(file.read_bytes()),
        "inputs differ from lock, choose new run",
    )
    identity = {"binary": frozen["binary"], "lock": digest(file)}
    for i, panel in enumerate(args.panels):
        for arm in args.arms[i % len(args.arms) :] + args.arms[: i % len(args.arms)]:
            run(directory, panel, arm, identity, args.report, args.binary)


if __name__ == "__main__":
    main()
