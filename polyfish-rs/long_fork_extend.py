"""Resume the guarded policy row on the full training split, keeping the main test closed."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run
from sys import executable

from long_fork_data import STUDY, reserve


def extend():
    reserve()
    folder = STUDY / "extended"
    folder.mkdir(exist_ok=True)
    names = [f"train{i:02d}" for i in range(1, 19)]
    parent = STUDY / "anchored"
    actor = parent / "policy" / "actor.pt"
    base = [executable, "-B", str(Path(__file__).with_name("long_fork_anchor.py"))]
    rules = {
        "validation": "improve teacher regret by >1e-5 and loss, shift TV <=0.025 vs parent",
        "on_pass": "match4 independent maps only for gameplay, no changes to main test",
        "parent": str(actor),
    }
    spec = folder / "plan.json"
    if not spec.exists():
        spec.write_text(json.dumps(rules, indent=2))
    if json.loads(spec.read_bytes()) != rules:
        raise ValueError("protocol changed")

    def get_cache(name):
        cache = parent / "cache" / (name + ".pt")
        if not cache.exists():
            cache = folder / "cache" / (name + ".pt")
        if not cache.exists():
            run(
                [
                    *base,
                    "cache",
                    "--actor",
                    actor,
                    "--shard",
                    STUDY / name,
                    "--output",
                    cache,
                ],
                check=True,
            )
            print("cached", name, flush=True)
        return str(cache)

    with ThreadPoolExecutor(max_workers=2) as pool:
        anchors = list(pool.map(get_cache, names))
    command = [
        *base,
        "fit",
        "--actor",
        str(actor),
        "--train",
        *[str(STUDY / n / "policy.pt") for n in names],
        "--valid",
        str(STUDY / "valid/policy.pt"),
        "--anchor-train",
        *anchors,
        "--anchor-valid",
        get_cache("valid"),
        "--output",
        str(folder / "policy"),
        "--epochs",
        "12",
        "--patience",
        "4",
        "--kl-weight",
        "1.0",
        "--max-tv",
        "0.025",
        "--lr",
        "0.00025",
    ]
    with (folder / "fit_command.json").open("x") as f:
        json.dump({"argv": command}, f, indent=2)
    run(command, check=True)
    path = folder / "policy"
    meta = json.loads((path / "manifest.json").read_bytes())
    logs = [json.loads(v) for v in (path / "metrics.jsonl").read_text().splitlines()]
    before = logs[0]["valid"]
    after = logs[meta["selected_epoch"]]["valid"]
    passed = (
        after["loss"] < before["loss"] and after["regret"] < before["regret"] - 1e-5
    )
    with (folder / "decision.json").open("x") as f:
        json.dump(
            {
                "passed": passed,
                "epoch": meta["selected_epoch"],
                "validation": [
                    {k: r[k] for k in ("loss", "regret", "match")}
                    for r in (before, after)
                ],
            },
            f,
            indent=2,
        )
    print("advance", passed)


if __name__ == "__main__":
    extend()
