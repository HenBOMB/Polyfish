"""Evaluate the frozen selections once on a separate set of complete paired games."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from long_fork_arena import paths
from long_fork_backup import reply_comparison
from long_fork_cycle import checked, run
from long_fork_data import STUDY
from long_fork_value import DEFAULT
from long_school import digest


def assess(values, policies, ready):
    shard = STUDY / "test"
    heads = [paths(a)[1] for a in values]
    actors = [paths(a)[0] / "actor.pt" for a in policies]
    if len({DEFAULT, *heads}) != 1 + len(heads) or len(set(actors)) != len(actors):
        raise ValueError("duplicate or misassigned checkpoints")
    destination = STUDY / "held_out"
    targets = [
        DEFAULT,
        *heads,
        *actors,
        *[STUDY / ready / "ready" / (m + ".pt") for m in ("state", "ready")],
    ]
    identity = {str(f.relative_to(STUDY.parent.parent)): digest(f) for f in targets}
    record = {
        "values": values,
        "policies": policies,
        "ready": ready,
        "sha256": identity,
    }
    destination.mkdir(exist_ok=True)
    file = destination / "selection.json"
    if file.exists():
        if json.loads(file.read_bytes()) != record:
            raise ValueError("held-out selection already fixed")
    else:
        with file.open("x") as f:
            json.dump(record, f, indent=2)
    tasks = [
        (
            "value",
            [
                "--evaluate",
                DEFAULT,
                *heads,
                "--test",
                checked("test", "value"),
                "--output",
                destination / "values",
            ],
            "values/test.json",
        ),
        (
            "halving",
            [
                "--source",
                shard / "starts.jsonl",
                "--cache",
                shard / "prefixes.pt",
                "--readout",
                *heads,
                "--threads",
                2,
                "--output",
                destination / "halving",
            ],
            "halving/summary.json",
        ),
        (
            "ready",
            [
                "evaluate",
                "--data",
                checked("test", "ready"),
                "--model",
                STUDY / ready / "ready",
                "--output",
                destination / "ready.json",
            ],
            "ready.json",
        ),
        (
            "signal",
            ["--shard", shard, "--output", destination / "signal.json"],
            "signal.json",
        ),
        (
            "coverage",
            [
                "--shard",
                shard,
                "--readout",
                *heads,
                "--output",
                destination / "coverage.json",
            ],
            "coverage.json",
        ),
    ]
    for name, actor in zip(policies, actors, strict=True):
        tasks.append(
            (
                "policy",
                [
                    "evaluate",
                    "--actor",
                    actor,
                    "--data",
                    checked("test", "policy"),
                    "--output",
                    destination / (name + ".json"),
                ],
                name + ".json",
            )
        )
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = []
        for task, args, output in tasks:
            path = destination / output
            if path.exists():
                continue
            log = destination / (path.stem + ".log")
            while log.exists():
                log = log.with_name(log.stem + "_retry.log")
            jobs.append(pool.submit(run, task, args, log))
        for job in jobs:
            job.result()
    for _, _, output in tasks:
        json.loads((destination / output).read_bytes())
    folder = destination / "halving"
    if not (folder / "opening.json").exists():
        reply_comparison(
            shard / "starts.jsonl", folder / "choices.jsonl", folder / "opening.json"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--values", nargs="+", required=True)
    p.add_argument(
        "--policies",
        nargs="+",
        default=["base", "prior", "c1_policy", "anchored_policy"],
    )
    p.add_argument("--ready", required=True)
    a = p.parse_args()
    assess(a.values, a.policies, a.ready)
