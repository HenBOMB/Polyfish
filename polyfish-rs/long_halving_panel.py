"""Cache visible prefix values on archived, visibility-safe turn proposals."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

RUN = Path(__file__).resolve().parent / "diagnostics/recursive_physics/executor/long"
OUT = RUN / "halving"
SPLITS = ("beamprobe", "guardprobe")


def candidates(row):
    # Reject the entire observation if a single proposal crosses a visibility boundary.
    paths = {tuple(map(tuple, line["path"])) for line in row["lines"]}
    if any(p[-1][0] != 10 for p in paths):
        return "open_plan"
    if any(line["n"] != len(line["path"]) - 1 for line in row["lines"]):
        return "unsupported"
    if len({p[0] for p in paths}) < 2:
        return "one_opening"
    return "eligible"


def prefixes(row):
    paths = {tuple(map(tuple, line["path"][:-1])) for line in row["lines"]}
    return sorted({p[:i] for p in paths for i in range(1, len(p) + 1)})


def read_panel(split, counts):
    from goal_executor_report import turns

    path = RUN / split / "base_panel.jsonl"
    documented = {}
    for game in json.loads(path.with_suffix(".json").read_bytes())["games"]:
        for grade, moves in turns(game):
            ident = (game["seed"], game["seat"], grade["turn"])
            documented[ident] = len(moves)
    with path.open() as stream:
        for raw in stream:
            row = json.loads(raw)
            if row["id"][3]:
                continue
            documented.pop(tuple(row["id"][:3]))
            counts["starts"] += 1
            if "packed" not in row:
                counts["no_frame"] += 1
                continue
            reason = candidates(row)
            counts[reason] += 1
            if reason == "eligible":
                yield row
    if documented:
        raise ValueError("unmatched turn starts")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache():
    import torch

    from long_rank_train import regressor
    from long_spatial import CHECKPOINT, Spatial

    model = Spatial(device="cpu", optimized=False)
    readout = RUN / "readout.pt"
    data = torch.load(readout, map_location="cpu", weights_only=True)
    assert data["source"] == model.model.name == "long1"
    scale = data["scale"]
    head = regressor(len(scale))
    head.load_state_dict(data["model"])
    head.eval()
    counts = Counter()
    seen = set()
    rows = []
    output = []
    seconds = 0.0

    @torch.inference_mode()
    def flush():
        nonlocal seconds
        queries = []
        for row in rows:
            lines = [{"path": p, "n": len(p)} for p in prefixes(row)]
            queries.append({"packed": row["packed"], "lines": lines, "tie": len(lines)})
        start = perf_counter()
        x = model.features(queries)
        scores = head((x / scale).clamp(-8, 8)).flatten()
        seconds += perf_counter() - start
        if not scores.isfinite().all():
            raise ValueError("nonfinite strength")
        for r, values in zip(
            rows, scores.split([q["tie"] for q in queries]), strict=True
        ):
            output.append({"id": r["id"], "values": values.tolist()})
        rows.clear()

    for split in SPLITS:
        for row in read_panel(split, counts):
            uid = tuple(row["id"])
            if uid in seen:
                raise ValueError("overlapping panel")
            seen.add(uid)
            rows.append(row)
            if len(rows) == 16:
                flush()
    if rows:
        flush()
    fit = torch.load(RUN / "panel/latent.pt", map_location="cpu", weights_only=True)
    if {uid[0] for uid in seen}.intersection(fit["seeds"].tolist()):
        raise ValueError("overlap with long1 readout training")
    info = {
        "counts": counts,
        "edges": sum(len(r["values"]) for r in output),
        "cpu_inference_s": seconds,
        "source": {p.name: digest(p) for p in [CHECKPOINT, readout]},
        "panels": {s: digest(RUN / s / "base_panel.jsonl") for s in SPLITS},
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "cache.json").write_text(
        json.dumps({"info": info, "rows": output}, allow_nan=False)
    )
    print(info)


if __name__ == "__main__":
    cache()
