"""Legal-set metadata and observed shared-prefix work on frozen teacher panels."""

from pathlib import Path

import numpy as np
import torch

try:
    from orjson import loads
except ImportError:
    from json import loads

from long_continuation_targets import digest, require

STUDY = (
    Path(__file__).resolve().parent
    / "diagnostics/recursive_physics/executor/long/fork_study"
)
BUDGET = STUDY.parent / "dual/budget"
TRAIN = [f"train{i:02}" for i in range(1, 19)]


def anchor_path(name):
    for folder in ("anchored", "extended"):
        path = STUDY / folder / "cache" / (name + ".pt")
        if path.exists():
            return path
    return BUDGET / "anchor" / (name + ".pt")


def edges(row):
    tier = row["lines"][: row["tie"]]
    if not any(x["path"][:3] != tier[0]["path"][:3] for x in tier):
        return 0
    return len(
        {
            tuple(tuple(a) for a in line["path"][:j])
            for line in tier
            for j in range(1, line["n"] + 1)
        }
    )


def metadata(name):
    folder = STUDY / name
    target = BUDGET / "metadata" / (name + ".npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = torch.load(anchor_path(name), map_location="cpu", weights_only=True)
    if not target.exists():
        panel = folder / "follow.jsonl"
        require(data["panel_sha256"] == digest(panel), "legal panel mismatch")
        actions, costs = bytearray(), []
        with panel.open("rb") as stream:
            for uid, size, raw in zip(
                data["ids"].tolist(), data["length"].tolist(), stream, strict=True
            ):
                row = loads(raw)
                legal = row["training"]["legal"]
                require(row["id"] == uid and len(legal) == size, "legal row mismatch")
                actions.extend(a[0] for a in legal)
                costs.append(edges(row))
        with target.open("xb") as file:
            np.savez(
                file,
                kind=np.frombuffer(actions, dtype=np.uint8),
                edges=costs,
                panel=data["panel_sha256"],
            )
    with np.load(target, allow_pickle=False) as cache:
        require(cache["panel"].item() == data["panel_sha256"], "budget panel mismatch")
        return torch.from_numpy(cache["kind"]), torch.from_numpy(cache["edges"])


if __name__ == "__main__":
    for shard in ["valid", *TRAIN]:
        kind, cost = metadata(shard)
        print(
            shard,
            kind.unique(return_counts=True),
            cost.float().mean().item(),
            flush=True,
        )
