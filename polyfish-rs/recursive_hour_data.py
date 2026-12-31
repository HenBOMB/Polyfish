"""Replay-verified shards for continuing the recursive physics model."""

import argparse
import json

from recursive_data import OUT, collect, load

RUN = OUT / "hour"
SHARDS = {f"train{i}": ("train", 120, 97910000 + 1000 * i) for i in range(32)}
SHARDS.update(validation=("validation", 96, 97951000), final=("test", 144, 97961000))


def check():
    seeds = set()
    for folder in (OUT, OUT / "confirmation", OUT / "unit_memory"):
        for split in json.loads((folder / "split.json").read_text()).values():
            assert seeds.isdisjoint(split)
            seeds.update(split)
    for _, n, base in SHARDS.values():
        span = range(base, base + n)
        assert seeds.isdisjoint(span)
        seeds.update(span)


def collect_shard(name):
    split, n, seed = SHARDS[name]
    folder = RUN / name
    if not (folder / f"{split}_paths.json").exists():
        collect(folder, {split: n}, seed)
        load(split, folder)
    assert sorted(json.loads((folder / "split.json").read_text())[split]) == list(range(seed, seed + n))
    print("ready", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", choices=SHARDS, nargs="+")
    check()
    for entry in parser.parse_args().names:
        collect_shard(entry)
