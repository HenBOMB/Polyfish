"""Collect training examples or run the Metal search and batched reranking protocol."""

import argparse
import hashlib
import json
import math
import struct
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from . import DIAGNOSTICS, PILOT
from .graph import PACKED

OUT = DIAGNOSTICS / "executor"
RUN = OUT / "long"
SPLITS = dict(
    train=(98201000, 192),
    valid=(98211000, 36),
    pilot=(98307000, 12),
    panel=(98304000, 72),
    hold=(98305000, 36),
    final=(98306000, 120),
    genfit=(98510000, 120),
    genmore=(98511000, 120),
    genval=(98512000, 36),
    gentest=(98513000, 36),
)


FROZEN_GENERATOR = "b02b6f596dcc95b43462dd48e5d4ac0a3054adfcf3cfa8722ffe347ec7013ed8"


def seed_args(split, games, seed_file):
    if seed_file is not None:
        if split is not None or not games or games < 1:
            raise ValueError("use a manifest with an explicit map count and no synthetic split")
        return None, games, ["--seed-file", str(seed_file)]
    base, limit = SPLITS[split]
    n = limit if games is None else games
    if n > limit or n < 1:
        raise ValueError("Outside reserved seed range")
    return base, n, ["--base-seed", str(base)]


def command(selection, n, workers, binary=PILOT):
    return [
        binary,
        "graph-portfolio",
        *selection,
        "--games",
        str(n),
        "--max-turns",
        "30",
        "--native-workers",
        str(workers),
    ]


def request(split, config, workers=8, games=None, *, seed_file=None):
    base, n, selection = seed_args(split, games, seed_file)
    cmd = command(selection, n, workers)
    response = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        check=False,
        input=json.dumps({"op": "goal_beam", "config": config}) + "\n",
    )
    if response.returncode:
        raise RuntimeError(response.stderr[-2400:])
    result = json.loads(response.stdout)
    return dict(result, config=config, base=base, maps=n, workers=workers)


def collect(split):
    base, n = SPLITS[split]
    path = OUT / split
    if (path / "manifest.json").exists():
        assert len(list(path.glob("*.bin"))) == n
        return
    config = {"kind": "collect", "directory": str(path)}
    data = request(split, config)
    assert sorted(g["seed"] for g in data["games"]) == list(range(base, base + n))
    print(split, n, np.sum([g["actions"] for g in data["games"]], axis=0), data["elapsed"], flush=True)
    (path / "manifest.json").write_text(json.dumps(data) + "\n")


def check_limit(limit):
    if type(limit) is not int or limit < 10:
        raise ValueError("the cap must fit a full ten-action path")


def select(lines, limit):
    """Retain the compact winner, cover distinct openings, then refill in prior order."""
    if sum(line["n"] for line in lines) <= limit:
        return range(len(lines))
    choices = []
    rest = []
    openings = set()
    for i, line in enumerate(lines):
        action = line["path"][0]
        if action in openings:
            rest.append(i)
        else:
            choices.append(i)
            openings.add(action)
    edges = set()
    kept = []
    for i in choices + rest:
        line = lines[i]
        path = tuple(line["path"][: line["n"]])
        n = len(path)
        # An existing prefix implies all its ancestors are present.
        while n and path[:n] not in edges:
            n -= 1
        if len(edges) + len(path) - n <= limit:
            kept.append(i)
            for k in range(n + 1, len(path) + 1):
                edges.add(path[:k])
    return sorted(kept)


def restrict(row, limit, burst):
    lines = row["lines"]
    ids = select(lines, limit)
    if len(ids) == len(lines):
        return row, ids
    chosen = [lines[i] for i in ids]
    if not any(l["n"] for l in chosen) or all(
        l["path"][:burst] == chosen[0]["path"][:burst] for l in chosen[1:]
    ):
        return None, [0]
    return {"packed": row["packed"], "tie": len(ids), "lines": chosen}, ids


class EdgeBudget:
    def __init__(self, engine, limit, cfg):
        check_limit(limit)
        if cfg.get("adaptive") is not None or not cfg.get("binary") or not cfg.get("rerank"):
            raise ValueError("a budget needs binary, fixed-commitment reranking")
        self.burst = cfg["burst"]
        if not 1 <= self.burst <= 10:
            raise ValueError("invalid commitment")
        self.engine = engine
        self.limit = limit
        self.stats = Counter()

    def choose(self, rows, *, with_scores=False):
        if with_scores:
            raise ValueError("partial candidates cannot supply full scores")
        active, target = [], []
        picks = [0] * len(rows)
        cut = total = 0
        for i, row in enumerate(rows):
            if row["tie"] != len(row["lines"]) or not row["tie"]:
                raise ValueError("expected only the best goal tier")
            limited, ids = restrict(row, self.limit, self.burst)
            total += row["tie"]
            cut += int(len(ids) != row["tie"])
            if limited is not None:
                active.append(limited)
                target.append((i, ids))
        self.stats.update(
            eligible=len(rows),
            limited=cut,
            bypassed=len(rows) - len(active),
            offered=total,
        )
        if active:
            for (i, ids), j in zip(target, self.engine.choose(active), strict=True):
                picks[i] = ids[j]
        return picks

    def report(self):
        info = self.engine.report()
        if info["roots"] + self.stats["bypassed"] != self.stats["eligible"]:
            raise ValueError("lost rerank requests")
        if sum(info["steps"].values()) > self.limit * info["roots"]:
            raise ValueError("exceeded forecast budget")
        info["budget"] = {"cap": self.limit, **self.stats}
        return info


def pruning_config(options):
    limits = {"beam": 12, "children": 4, "through": 9, "prior": 0.0, "reorder": 0.0, "margin": 0.75}
    settings = {key: getattr(options, "prune_" + key) for key in limits}
    if options.prune_after_goals:
        settings["after_goals"] = True
    if all(v is None for v in settings.values()):
        return None
    if options.refresh or options.diverse or options.open_margin or options.combat_vacancies:
        raise ValueError("use the frozen generator without other search overrides")
    if not options.generator or not options.transitions or options.reach:
        raise ValueError("pruning requires the expanded continuation generator")
    if hashlib.sha256(options.generator.read_bytes()).hexdigest() != FROZEN_GENERATOR:
        raise ValueError("unrecognized frozen generator")
    return limits | {key: value for key, value in settings.items() if value is not None}


def weights(checkpoint):
    if checkpoint == "base":
        return OUT
    return RUN / checkpoint


def read_rows(stream, header):
    _, count, size = header.split()
    data = stream.read(int(size))
    if len(data) != int(size):
        raise EOFError("short L1B1 batch")
    rows = []
    pos = 0
    for _ in range(int(count)):
        frame = np.frombuffer(data, "<f4", PACKED, pos)
        pos += 4 * PACKED
        (tie,) = struct.unpack_from("<I", data, pos)
        pos += 4
        lines = []
        for _ in range(tie):
            length, n, score, base = struct.unpack_from("<IIff", data, pos)
            pos += 16
            if not 0 <= n <= length <= 10 or not length:
                raise ValueError("invalid L1B1 path")
            path = list(struct.iter_unpack("4B", data[pos : pos + 4 * length]))
            pos += 4 * length
            lines.append({"path": path, "n": n, "score": score, "base": base})
        rows.append({"packed": frame, "tie": tie, "lines": lines})
    if pos != len(data):
        raise ValueError("invalid L1B1 batch size")
    return rows


def stream(
    split,
    config,
    n,
    rank,
    *,
    optimized=True,
    workers=8,
    seed_file=None,
    binary=None,
    readout=None,
    edge_cap=None,
):
    from .spatial import Reranker

    base, n, selection = seed_args(split, n, seed_file)
    engine = Reranker(rank, Path(config["directory"]), optimized=optimized, readout=readout)
    if edge_cap is not None:
        engine = EdgeBudget(engine, edge_cap, config)
    return exchange(config, engine, base, n, selection, rank, workers, binary)


def exchange(config, engine, base, n, selection, rank, workers, binary=None):
    cmd = command(selection, n, workers, binary or PILOT)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:

            def send(obj):
                process.stdin.write(json.dumps(obj).encode() + b"\n")
                process.stdin.flush()

            send({"op": "goal_beam", "config": config})
            for line in process.stdout:
                if line.startswith(b"L1B1 "):
                    rows = read_rows(process.stdout, line)
                else:
                    message = json.loads(line)
                    if "games" in message:
                        break
                    rows = message["candidates"]
                send(engine.choose(rows, with_scores=config.get("adaptive") is not None))
            else:
                raise RuntimeError("no final result")
        finally:
            process.stdin.close()
    if process.returncode:
        raise RuntimeError(process.returncode)
    return dict(
        message,
        config=config,
        base=base,
        maps=n,
        workers=workers,
        rank=rank,
        usage=engine.report(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=tuple(k for k in SPLITS if k not in ("train", "valid")))
    p.add_argument("arm", choices=("metal", "exact", "bound", "policy", "panel", "rank", "reference"))
    p.add_argument("--actor", default="base")
    p.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    p.add_argument("--rank")
    p.add_argument("--adaptive", choices=("consensus", "energy", "consensus_fast"))
    p.add_argument("--burst", type=int, choices=range(1, 11), default=3)
    p.add_argument("--energy-margin", type=float)
    p.add_argument("--label")
    p.add_argument("--maps", type=int)
    p.add_argument("--baseline", action="store_true", help="use synchronous PyTorch inference and JSON")
    p.add_argument(
        "--combat-vacancies",
        action="store_true",
        help="allow summons after combat frees a city. Panels use the original policy for execution.",
    )
    p.add_argument(
        "--refresh",
        type=int,
        choices=range(10),
        default=0,
        help="regenerate observed legal lists after this many early beam layers",
    )
    p.add_argument(
        "--diverse",
        type=int,
        choices=[0, *range(2, 11)],
        default=0,
        help="prefer distinct parents at equal goal rank through this action depth",
    )
    p.add_argument(
        "--open-margin",
        action="store_true",
        help="remove the within-goal cutoff before the child cap after the root",
    )
    p.add_argument("--reach", action="store_true", help="include movement under visible enemy control")
    p.add_argument(
        "--transitions", action="store_true", help="extend the vocabulary with multi-action transitions"
    )
    p.add_argument("--generator", type=Path, help="learned Metal continuation table")
    p.add_argument("--envelope", action="store_true", help="expand the root vocabulary without a new model")
    p.add_argument("--teach", action="store_true", help="dump prefix inputs and engine labels for training")
    p.add_argument(
        "--overlap", action="store_true", help="advance independent games while the GPU scores tied finalists"
    )
    p.add_argument(
        "--prune-beam", type=int, choices=range(12, 25), help="intermediate slots, keeping 12 finalists"
    )
    p.add_argument("--prune-children", type=int, choices=range(2, 9))
    p.add_argument(
        "--prune-through",
        type=int,
        choices=range(2, 11),
        help="last action for margin and intermediate score adjustments",
    )
    p.add_argument("--prune-prior", type=float, help="weight of cumulative policy logits within a goal tier")
    p.add_argument(
        "--prune-reorder", type=float, help="within-tier cost for another ordering of the same moves"
    )
    p.add_argument("--prune-margin", type=float, help="post-root proposal cutoff during early layers")
    p.add_argument(
        "--prune-after-goals", action="store_true", help="use original pruning while any order remains unmet"
    )
    args = p.parse_args()
    if (args.adaptive or args.burst != 3) and (args.arm != "rank" or not args.label):
        p.error("commitment experiments require rank and a unique label")
    if args.adaptive and args.burst > 5:
        p.error("adaptive commitment caps at five actions")
    if args.adaptive == "energy":
        if args.energy_margin is None or not math.isfinite(args.energy_margin) or args.energy_margin < 0:
            p.error("energy requires a finite nonnegative --energy-margin")
    elif args.energy_margin is not None:
        p.error("--energy-margin requires --adaptive energy")
    if args.overlap and (args.arm != "rank" or args.baseline or not args.label):
        p.error("timing experiments require binary rank with a unique label")
    if args.teach and (
        args.arm != "metal"
        or args.split not in ("genfit", "genmore", "genval", "gentest")
        or args.refresh != 9
        or args.generator
    ):
        p.error("teacher requires a generator data split, metal and --refresh 9 without a model")
    if args.generator:
        manifest = args.generator.parent / "training.json"
        if manifest.is_file():
            version = json.loads(manifest.read_text())["data"]
            if (args.reach and version != "v3") or (args.transitions and version == "v1"):
                p.error("generator does not match the selected vocabulary")
            args.reach = version == "v3"
            args.transitions = version in ("v2", "v3")
    if args.reach:
        args.transitions = True
    if args.generator or args.teach or args.transitions:
        args.envelope = True
    if (args.envelope or args.combat_vacancies or args.refresh or args.diverse or args.open_margin) and (
        args.arm not in ("rank", "panel", "metal") or not args.label
    ):
        p.error("candidate experiments require rank, panel or metal with a unique --label")
    if args.workers != 8 and (args.arm != "rank" or not args.label):
        p.error("worker experiments require rank and a unique label")
    if args.baseline and args.arm != "rank":
        p.error("--baseline requires rank")
    base, n = SPLITS[args.split]
    n = args.maps or n
    assert 0 < n <= SPLITS[args.split][1]
    folder = RUN / args.split
    folder.mkdir(exist_ok=True, parents=True)
    label = args.label or f"{args.actor}_{args.rank or args.arm}"
    target = folder / f"{label}.json"
    if target.exists():
        raise FileExistsError(target)
    kind = "metal" if args.arm in ("panel", "rank", "reference") else args.arm
    cfg = {
        "kind": kind,
        "depth": 10,
        "width": 12,
        "margin": 0.75,
        "burst": args.burst,
        "audit": True,
        "directory": str(weights(args.actor)),
        "rerank": args.arm == "rank",
        "reference": args.arm == "reference",
    }
    if args.adaptive:
        cfg["adaptive"] = args.adaptive
    if args.energy_margin is not None:
        cfg["energy_margin"] = args.energy_margin
    pruning = pruning_config(args)
    if pruning:
        cfg["pruning"] = pruning
    if args.overlap:
        cfg["overlap"] = True
    if args.reach:
        cfg["reach"] = True
    if args.transitions:
        cfg["transitions"] = True
    if args.envelope:
        cfg["envelope"] = True
    if args.generator:
        cfg["generator"] = str(args.generator.resolve(strict=True))
    if args.teach:
        cfg["teach"] = str(target.with_suffix(".bin"))
    if args.combat_vacancies:
        cfg["combat_vacancies"] = True
    if args.refresh:
        cfg["refresh"] = args.refresh
    if args.open_margin:
        cfg["open_margin"] = True
    if args.diverse:
        cfg["diverse"] = args.diverse
    if args.arm == "panel":
        cfg["panel"] = str(target.with_suffix(".jsonl"))
    start = perf_counter()
    if args.arm == "rank":
        assert args.rank
        cfg["binary"] = not args.baseline
        data = stream(
            args.split,
            cfg,
            n,
            args.rank,
            optimized=not args.baseline,
            workers=args.workers,
        )
    else:
        data = request(args.split, cfg, games=n)
    data["wall"] = perf_counter() - start
    if args.generator:
        data["generator_sha256"] = hashlib.sha256(args.generator.read_bytes()).hexdigest()
    games = data["games"]
    assert [(g["seed"], g["seat"]) for g in games] == [(s, p) for s in range(base, base + n) for p in (1, 2)]
    wins = sum((g["results"][g["seat"] - 1] + 1) * 0.5 for g in games)
    met, orders = [
        sum(sum(g["metrics"][key][1:]) for g in games)
        for key in ("all_required_met_by_count", "required_by_count")
    ]
    metrics = {
        "points": wins,
        "n": len(games),
        "adherence": met / max(1, orders),
        "complete": met,
        "eligible": orders,
        "rate": wins / len(games),
        "seconds": data["elapsed"],
        "roots": data["performance"]["roots"],
    }
    print(label, metrics, data.get("usage"), flush=True)
    target.write_text(json.dumps(dict(data, metrics=metrics), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
