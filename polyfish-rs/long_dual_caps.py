"""Calibrate a forecast limit on complete validation trajectories, before live games."""

import json
from collections import Counter
from pathlib import Path

from long_edge_budget import restrict
from long_fork_data import STUDY
from long_regret import trace_index


def unique_edges(lines):
    return len({tuple(l["path"][:k]) for l in lines for k in range(1, l["n"] + 1)})


def calibrate(shard, limits):
    games = json.loads((shard / "teacher.json").read_bytes())["games"]
    traces = trace_index(games)
    total = Counter()
    summary = {k: Counter() for k in limits}
    changed = {k: set() for k in limits}
    turns = set()
    with (shard / "follow.jsonl").open() as f:
        for record in f:
            row = json.loads(record)
            uid = tuple(row["id"])
            trace, _ = traces.pop(uid)
            turns.add(uid[:3])
            if not row["rerank_eligible"]:
                continue
            lines = row["lines"][: row["tie"]]
            scores = row["long_scores"]
            best = max(range(len(scores)), key=scores.__getitem__)
            if lines[best]["path"] != trace["plan"]:
                best = next(
                    i for i, l in enumerate(lines) if l["path"] == trace["plan"]
                )
            for line in lines:
                line["path"] = list(map(tuple, line["path"]))
            row["lines"] = lines
            row["packed"] = None
            total.update(roots=1, edges=unique_edges(lines), plans=len(lines))
            for limit in limits:
                limited, ids = restrict(row, limit, 1)
                cost = unique_edges(limited["lines"]) if limited else 0
                if cost > limit or 0 not in ids:
                    raise ValueError("invalid edge budget")
                j = max(ids, key=scores.__getitem__)
                flip = lines[j]["path"][0] != lines[best]["path"][0]
                summary[limit].update(
                    edges=cost,
                    lost=int(best not in ids),
                    flips=int(flip),
                    changed=int(j != best),
                    bypassed=int(not limited),
                )
                if flip:
                    changed[limit].add(uid[:3])
    if traces:
        raise ValueError("incomplete histories")
    total["turns"] = len(turns)
    for k in limits:
        summary[k]["affected_turns"] = len(changed[k])
    return {"full": total, "limits": summary}


if __name__ == "__main__":
    result = calibrate(STUDY / "valid", [10, 12, 16, 20, 24, 28, 32, 40, 48, 64])
    with (Path(STUDY).parent / "dual" / "caps.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(result)
