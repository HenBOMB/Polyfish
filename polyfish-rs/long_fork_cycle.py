"""Run one numbered cycle on progressively larger disjoint training blocks."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from goal_executor import OUT, ROOT
from long_fork_cache import replay
from long_fork_data import SHARDS, STUDY, reserve
from long_school import DATA, RUN, digest

ORIGINAL = OUT / "actor.pt"
STUDENT = DATA / "student/actor.pt"


def run(task, args, log):
    command = [
        sys.executable,
        "-B",
        str(ROOT / f"long_fork_{task}.py"),
        *map(str, args),
    ]
    start = perf_counter()
    with log.open("x") as f:
        print(json.dumps(command), file=f, flush=True)
        subprocess.run(
            command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True
        )
    print(log.name, "elapsed", round(perf_counter() - start, 2), flush=True)


def policy_cache(shard):
    from long_fork_policy import cache

    folder = STUDY / shard
    result = cache(folder, STUDENT, folder / "policy.pt")
    print(shard, result["counts"], flush=True)


def build(shards):
    reserve()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = None
        for shard in shards:
            folder = STUDY / shard
            if not (folder / "replay.json").exists():
                replay(shard)
            if job:
                job.result()
            if not (folder / "policy.pt").exists():
                job = pool.submit(policy_cache, shard)
        if job:
            job.result()


def checked(shard, kind):
    folder = STUDY / shard
    path = folder / (kind + ".pt")
    if kind != "policy":
        metadata = json.loads((folder / "replay.json").read_text())
        if digest(path) != metadata[kind + "_sha256"]:
            raise ValueError(f"{kind} cache mismatch")
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def cycle(args):
    folder = STUDY / args.name
    folder.mkdir(exist_ok=False)
    train = [f"train{i:02d}" for i in range(1, args.blocks + 1)]
    parents = {
        "own": RUN / "readout.pt",
        "reply": RUN / "readout.pt",
        "policy": STUDENT,
    }
    for arm in parents:
        parent = getattr(args, arm)
        if parent:
            parents[arm] = (
                STUDY / parent / arm / ("actor.pt" if arm == "policy" else "readout.pt")
            )
    common = {}
    tasks = []
    for arm in args.arms:
        kind = arm if arm in ("ready", "policy") else "value"
        if kind not in common:
            common[kind] = [
                "--train",
                *[checked(shard, kind) for shard in train],
                "--valid",
                checked("valid", kind),
            ]
        options = [*common[kind], "--output", folder / arm]
        if kind == "value":
            if args.mistakes:
                options.append("--mistakes")
            options += [
                "--parent",
                parents[arm],
                "--target",
                arm,
                "--lr",
                args.lr,
                "--epochs",
                args.epochs,
            ]
        else:
            options.insert(0, "fit")
        if kind == "policy":
            options += [
                "--actor",
                parents[arm],
                "--lr",
                args.policy_lr,
                "--epochs",
                args.epochs,
            ]
        tasks.append((kind, options, folder / (arm + ".log")))
    with ThreadPoolExecutor(max_workers=1 if args.blocks > 12 else 3) as pool:
        results = [pool.submit(run, *task) for task in tasks]
        for result in results:
            result.result()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="op", required=True)
    p = sub.add_parser("cache")
    p.add_argument("shards", nargs="+", choices=SHARDS)
    c = sub.add_parser("cycle")
    c.add_argument("name")
    c.add_argument("blocks", type=int, choices=range(1, 25))
    c.add_argument("--own")
    c.add_argument("--reply")
    c.add_argument("--policy")
    c.add_argument("--lr", type=float, default=0.00015)
    c.add_argument("--policy-lr", type=float, default=0.001)
    c.add_argument("--epochs", type=int, default=20)
    c.add_argument("--mistakes", action="store_true")
    c.add_argument(
        "--arms",
        nargs="+",
        choices=("own", "reply", "policy", "ready"),
        default=["own", "reply", "policy", "ready"],
    )
    args = parser.parse_args()
    if args.op == "cache":
        build(args.shards)
    else:
        cycle(args)


if __name__ == "__main__":
    main()
