"""Audit all non-overlapping training intervals and materialize the experiment diary data."""

import csv
import json
from datetime import datetime, timezone

from recursive_hour_cycles import best, rows
from recursive_hour_data import RUN, SHARDS, check


def report():
    check()
    runs = [p.stem for p in RUN.glob("*.jsonl") if not p.stem.startswith("combat") and p.stat().st_size]
    total, steps, previous = 0, 0, 0
    sources = set()
    log = []
    for name in sorted(runs, key=lambda x: rows(x)[0]["start"]):
        data = rows(name)
        first, last, picked = data[0], data[-1], best(name)
        assert first["start"] >= previous and last["active"] <= last["end"] - first["start"]
        assert all(a["active"] < b["active"] and a["step"] < b["step"] for a,b in zip(data,data[1:]))
        previous = last["end"]
        total += last["active"]
        steps += last["step"]
        if last["step"]:
            sources.update(first["sources"])
        for row in data:
            log.append(dict(name=name, selected=row["step"] == picked["step"],
                            utc=datetime.fromtimestamp(row["end"], timezone.utc).isoformat(), **row))
    fields = list(dict.fromkeys(k for row in log for k in row))
    with (RUN / "training.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(log)
    counts, trained = {}, {}
    for shard, (split, n, seed) in SHARDS.items():
        path = RUN / shard
        if split != "train" or not (path / "train_paths.json").exists():
            continue
        assert sorted(json.loads((path / "split.json").read_text())[split]) == list(range(seed, seed+n))
        stats = json.loads((path / "train_counts.json").read_text())
        record = {"games": n, "actions": sum(stats["actions"].values()), "chains": stats["depth"]["5"]}
        counts[shard] = record
        if shard in sources:
            trained[shard] = record
    assert sources - {"base"} == set(trained)

    def totals(items):
        return {key: sum(batch[key] for batch in items.values()) for key in ("games","actions","chains")}

    result = dict(steps=steps, seconds=total, generated=totals(counts), sampled_shards=totals(trained),
                  elapsed=log[-1]["end"] - log[0]["start"], sources=sorted(sources), runs=runs)
    (RUN / "progress.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)
    return result


if __name__ == "__main__":
    report()
