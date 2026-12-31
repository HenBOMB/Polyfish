"""Shadow archived latent games with MCTS, plus two matched replan controls."""

import argparse
import json
from collections import Counter

from goal_executor import OUT, ROOT, request
from long_executor import RUN, stream
from long_seed_arena import (
    ARENA,
    CHECKPOINT,
    GENERATOR,
    SUITE,
    check_games,
    config,
    digest,
    manifest,
)

SOURCE = ARENA / "might"
OUTDIR = ARENA / "branches"


def run(arm):
    OUTDIR.mkdir(exist_ok=True)
    target = OUTDIR / (arm + ".json")
    if target.exists():
        raise FileExistsError(target)
    source = SOURCE / "latent.json"
    original = json.loads(source.read_bytes())
    entries = manifest()
    assert entries == original["entries"] and original["config"] == config(
        "latent", "might"
    )
    for path in (SUITE, OUT / "actor.f32", GENERATOR, RUN / "readout.pt", CHECKPOINT):
        assert digest(path) == original["sha256"][path.name], path
    if arm == "follow":
        cfg = dict(
            original["config"],
            rerank=False,
            binary=False,
            overlap=False,
            probe_simulations=100,
            panel=str(target.with_suffix(".jsonl")),
            follow=str(source),
        )
        data = request(None, cfg, games=len(entries), seed_file=SUITE)
        assert data.pop("games") == original["games"]
        for key in (
            "roots",
            "actions",
            "plans",
            "accepted",
            "attempts",
            "revealed",
            "rows",
            "fights",
        ):
            assert data["performance"][key] == original["performance"][key], key
        print("Matched", data["performance"]["roots"], "decisions", flush=True)
    else:
        if arm == "single":
            cfg = dict(original["config"], burst=1)
            data = stream(None, cfg, len(entries), "full", seed_file=SUITE)
        else:
            cfg = dict(config("mcts", "might"), kind="exact")
            del cfg["simulations"]
            data = request(None, cfg, games=len(entries), seed_file=SUITE)
        check_games(data, entries, "latent" if arm == "single" else "beam", "might")
        assert all(t["used"] == 1 for g in data["games"] for t in g["traces"])
        scores = Counter(g["results"][g["seat"] - 1] for g in data["games"])
        print(arm, [scores[i] for i in (1, 0, -1)], flush=True)
    data.update(
        source_sha256=digest(source),
        binary_sha256=digest(ROOT / "target/release/world_pilot"),
    )
    with target.open("x") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+", choices=("follow", "single", "beam"))
    for arm in p.parse_args().arms:
        run(arm)
