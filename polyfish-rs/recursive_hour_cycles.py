"""Resume the best validation checkpoint on each fresh pair of self-play shards."""

import json
import sys

import torch

from recursive_hour import RUN, control


def rows(name):
    return [json.loads(r) for r in (RUN / f"{name}.jsonl").read_text().splitlines()]


def best(name):
    history = rows(name)
    return next(m for m in history if m["step"] == history[-1]["best"])


def report():
    seconds = 0
    updates = 0
    for path in sorted(RUN.glob("*.jsonl"), key=lambda p: p.stat().st_mtime):
        if not path.stat().st_size or path.stem.startswith("combat"):
            continue
        last = rows(path.stem)[-1]
        seconds += last["active"]
        updates += last["step"]
        pick = best(path.stem)
        fields = ["train", "val", "d5", "clean5", "d10", "layout5", "hp5", "h5", "stars5"]
        print(path.stem, last["step"], pick["step"], " ".join(
            f"{k}={pick[k]:.5f}" for k in fields if pick.get(k) is not None), pick.get("misses"))
    print(f"Active training {seconds:.1f}s for {updates} optimizer updates")


def expand():
    torch.set_num_threads(4)
    name = max(["control", "extra"], key=lambda n: best(n)["rank"])
    for j in range(3):
        sources = [f"train{2*j}", f"train{2*j+1}", "base" if j == 0 else f"train{2*j-1}"]
        for shard in sources[:2]:
            if not (RUN / shard / "train_paths.json").exists():
                raise RuntimeError(f"Missing {shard}")
        target = f"expand{j}"
        result = control(target, name, sources, [8e-5, 6e-5, 4e-5][j], 600, 8, 93472+j)
        if not result:
            print("No gain, stopping", target)
            break
        name = target
        print("Selected", name, best(name), flush=True)


if __name__ == "__main__":
    if "expand" in sys.argv:
        expand()
    report()
