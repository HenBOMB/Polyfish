"""Audit all unmasked finalist choices and matched whole-turn opportunities."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from long_fork_value import DEFAULT, Panel, combine, readout
from long_regret import trace_index


def audit(shard, paths):
    torch.set_num_threads(2)
    games = json.loads((shard / "teacher.json").read_bytes())["games"]
    roots = trace_index(games)
    data = combine([shard / "value.pt"])
    panels = {}
    for path in [DEFAULT, *paths]:
        net, state = readout(path)
        view = Panel(data, state["scale"])
        score = view.scores(view.predict(net))[view.index].masked_fill(
            ~view.present, -torch.inf
        )
        take = score.argmax(1)
        panels[str(path)] = (take.tolist(), Counter(), defaultdict(Counter))
    ordered = torch.load(shard / "value.pt", weights_only=True, map_location="cpu")[
        "ids"
    ].tolist()
    count = 0
    with (shard / "follow.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            uid = tuple(r["id"])
            trace, _ = roots.pop(uid)
            if not r["rerank_eligible"]:
                continue
            if r["id"] != ordered[count]:
                raise ValueError("misaligned forecasts")
            lines = r["lines"][: r["tie"]]
            replies = data["reply"][view.index[count, : r["tie"]]].numpy()
            baseline = int(np.argmax(r["long_scores"]))
            if lines[baseline]["path"] != trace["plan"]:
                baseline = next(
                    i for i, l in enumerate(lines) if l["path"] == trace["plan"]
                )
            for take, totals, turns in panels.values():
                idx = take[count]
                l = lines[idx]
                real = l["real"]
                changed = l["path"][0] != lines[baseline]["path"][0]
                finished = real["used"] == len(l["path"])
                known = np.isfinite(replies[idx])
                events = {
                    "roots": 1,
                    "changed": int(changed),
                    "unreplayed": int(not finished),
                    "real_key_disagrees": int(finished and real["key"] != l["key"]),
                    "worse_real_key": int(finished and real["key"] < l["key"]),
                    "verified_own": int(
                        torch.isfinite(data["y"][view.offset[count] + idx])
                    ),
                    "reply_measured": int(known),
                    "among_changed_with_reply": int(known and changed),
                    "both_measured": int(
                        known and np.isfinite(replies[baseline]) and changed
                    ),
                }
                if events["both_measured"]:
                    events["net_reply_delta"] = float(replies[idx] - replies[baseline])
                totals.update(events)
                turns[uid[:3]].update(events)
            count += 1
    if roots or count != len(ordered):
        raise ValueError("unmatched teacher decisions")
    output = {}
    for path, (_, totals, turns) in panels.items():
        output[path] = {
            "roots": dict(totals),
            "turns": {
                k: sum(v[k] > 0 for v in turns.values())
                for k in totals
                if k != "net_reply_delta"
            },
        }
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=Path, required=True)
    p.add_argument("--readout", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.shard, args.readout)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for k, v in result.items():
        print(k, v["roots"])
