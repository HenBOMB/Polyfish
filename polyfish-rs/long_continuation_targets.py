"""Prepare seat-relative outcome and verified search-preference examples.

Inputs are burst-one game records and their aligned, pre-action follow panels.
Values are observed game outcomes; search scores are teacher preferences, not
counterfactual outcomes. Outputs are JSONL and a provenance/count manifest.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from itertools import groupby
from pathlib import Path

END = 10
GAP = 1e-5
TEMPERATURE = 0.1
ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "tests/fixtures/eval_seeds.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def code(x):
    require(
        isinstance(x, list) and len(x) == 4 and all(type(v) is int for v in x),
        "invalid action code",
    )
    return tuple(x)


def vector(x, size):
    require(
        isinstance(x, list)
        and len(x) == size
        and all(type(v) in (int, float) and math.isfinite(v) for v in x),
        f"invalid {size}-feature vector",
    )
    return x


def roots(games):
    result = {}
    seats = {}
    for g in games:
        seed, seat = g["seed"], g["seat"]
        require(type(seed) is int and seat in (1, 2), "invalid game identity")
        require((seed, seat) not in seats, "duplicate game")
        seats[seed, seat] = True
        rs = g["results"]
        require(
            len(rs) == 2 and rs[0] in (-1, 0, 1) and rs[1] == -rs[0],
            "invalid seat results",
        )
        value = rs[seat - 1] if g["terminal"] else None
        groups = [
            (turn, list(ts))
            for turn, ts in groupby(g["traces"], key=lambda x: x["turn"])
        ]
        require(len(groups) == len(g["turn_details"]), "turn count mismatch")
        total = 0
        for i, ((turn, traces), detail) in enumerate(zip(groups, g["turn_details"])):
            require((detail["turn"], detail["seat"]) == (turn, seat), "turn alignment")
            traces = list(traces)
            played = []
            for t in traces:
                path = t["plan"]
                require(t["used"] == 1 and len(path) > 0, "expected burst-one trace")
                require(
                    all(code(a)[0] != END for a in path[:-1]), "handoff inside plan"
                )
                uid = (seed, seat, turn, len(played))
                require(uid not in result, "duplicate root")
                result[uid] = (path, value)
                played.append(code(path[0]))
            require(all(a[0] != END for a in played[:-1]), "handoff inside turn")
            require(
                played[-1][0] == END or (i == len(groups) - 1 and g["terminal"]),
                "incomplete turn",
            )
            total += len(played)
        require(total == g["metrics"]["actions"], "action count mismatch")
    for seed, seat in seats:
        require((seed, 3 - seat) in seats, "missing paired seat")
    return result, {seed for seed, _ in seats}


def prepare(row, plan, outcome, stats):
    t = row["training"]
    state, ready = vector(t["state"], 12), vector(t["ready"], 16)
    legal = [code(x) for x in t["legal"]]
    require(
        len(legal) == len(set(legal)) and len(legal) == len(t["features"]),
        "invalid legal set",
    )
    features = [vector(f, 48) for f in t["features"]]
    require(code(plan[0]) in legal, "played action missing from legal set")
    tie, lines = row["tie"], row["lines"]
    require(type(tie) is int and 1 <= tie <= len(lines), "invalid tier")
    tier = lines[:tie]
    require(any(x["path"] == plan for x in tier), "played plan missing from top tier")
    require(all(x["key"] == tier[0]["key"] for x in tier), "mixed goal tier")
    policy = None
    if row["rerank_eligible"]:
        scores = row["long_scores"]
        require(
            isinstance(scores, list) and len(scores) == tie, "unaligned long scores"
        )
        best = {}
        for line, score in zip(tier, scores):
            path, real = line["path"], line["real"]
            require(
                path and all(code(a)[0] != END for a in path[:-1]),
                "invalid candidate path",
            )
            require(
                type(score) in (float, int) and math.isfinite(score), "invalid score"
            )
            if (
                real["used"] != len(path)
                or real["key"] != line["key"]
                or real["prefix"] is None
                or line["n"] != sum(code(a)[0] != END for a in path)
            ):
                stats["unsupported_lines"] += 1
                continue
            first = code(path[0])
            require(first in legal, "candidate missing from legal set")
            best[first] = max(score, best.get(first, -math.inf))
        if len(best) >= 2 and max(best.values()) - min(best.values()) > GAP:
            indices = [i for i, a in enumerate(legal) if a in best]
            vals = [best[legal[i]] for i in indices]
            weights = [math.exp((s - max(vals)) / TEMPERATURE) for s in vals]
            policy = {
                "indices": indices,
                "probabilities": [w / sum(weights) for w in weights],
                "scores": vals,
            }
            stats["policy_rows"] += 1
        else:
            stats["no_comparable_preference"] += 1
    else:
        require(row["long_scores"] is None, "scores on ineligible root")
        stats["not_rerank_eligible"] += 1
    stats["rows"] += 1
    stats["observed_outcomes"] += outcome is not None
    return {
        "id": row["id"],
        "input": {
            "state": state,
            "ready": ready,
            "legal": [list(a) for a in legal],
            "features": features,
        },
        "targets": {"value": outcome, "policy": policy},
    }


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_seed_file(path):
    data = json.loads(path.read_text())
    return {
        entry["seed"] if isinstance(entry, dict) else entry for entry in data["seeds"]
    }


def run(train, valid, output, excluded):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    destinations = [
        output / "train.jsonl",
        output / "valid.jsonl",
        output / "manifest.json",
    ]
    require(not any(p.exists() for p in destinations), "output already exists")
    sources = [Path(train), Path(valid)]
    loaded = []
    provenance = []
    replays = []
    for source in sources:
        data = json.loads((source / "teacher.json").read_text())
        replay_path = source / "replay.json"
        replay = json.loads(replay_path.read_text()) if replay_path.exists() else None
        if replay is not None:
            require(
                replay["source_sha256"] == digest(source / "teacher.json")
                and replay["panel_sha256"] == digest(source / "follow.jsonl"),
                "replay digest mismatch",
            )
        replays.append(replay)
        r, seeds = roots(data["games"])
        cfg, usage = data["config"], data["usage"]
        require(
            cfg["kind"] == "metal"
            and cfg["burst"] == 1
            and cfg["full_strategist"]
            and cfg["might"]
            and cfg["rerank"]
            and usage["source"] == "long1"
            and usage["device"] == "mps",
            "unsupported teacher configuration",
        )
        provenance.append(
            {
                "config": cfg,
                "usage_source": usage["source"],
                "usage_device": usage["device"],
                "model_sha256": data["sha256"],
                "binary_sha256": data["binary_sha256"],
            }
        )
        loaded.append((r, seeds))
    require(provenance[0] == provenance[1], "train/valid teacher provenance mismatch")
    if all(replays):
        require(
            replays[0]["binary_sha256"] == replays[1]["binary_sha256"],
            "replay binary mismatch",
        )
    require(not (loaded[0][1] & loaded[1][1]), "train/valid map overlap")
    forbidden = set().union(*(load_seed_file(Path(p)) for p in excluded))
    require(not ((loaded[0][1] | loaded[1][1]) & forbidden), "reserved seed overlap")
    manifest = {
        "schema": 1,
        "temperature": TEMPERATURE,
        "tie_tolerance": GAP,
        "value_semantics": "observed terminal result from acting seat; null for nonterminal games",
        "policy_semantics": "softmax of maximum verified top-tier long1 score per first action; masked support, not causal outcomes",
        "reserved_seed_files": {str(p): digest(Path(p)) for p in excluded},
        "teacher": provenance[0],
        "splits": {},
    }
    # Write temporary files and rename only after both splits validate.
    temps = [p.with_suffix(".jsonl.tmp") for p in destinations[:2]]
    try:
        for name, source, (remaining, seeds), tmp, replay in zip(
            ("train", "valid"), sources, loaded, temps, replays
        ):
            counts = Counter()
            with (source / "follow.jsonl").open() as panel, tmp.open("x") as out:
                for raw in panel:
                    row = json.loads(raw)
                    uid = tuple(row["id"])
                    require(
                        uid in remaining, f"unmatched or duplicate panel root {uid}"
                    )
                    plan, outcome = remaining.pop(uid)
                    out.write(
                        json.dumps(
                            prepare(row, plan, outcome, counts),
                            allow_nan=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
            require(not remaining, f"{len(remaining)} missing panel roots")
            if replay is not None:
                require(
                    counts["rows"] == replay["rows"]
                    and counts["rows"] - counts["not_rerank_eligible"]
                    == replay["ranked"],
                    "replay count mismatch",
                )
            manifest["splits"][name] = {
                "maps": len(seeds),
                "seeds": sorted(seeds),
                "replay": replay,
                "counts": dict(counts),
                "teacher_sha256": digest(source / "teacher.json"),
                "panel_sha256": digest(source / "follow.jsonl"),
                "output_sha256": digest(tmp),
            }
        for tmp, dest in zip(temps, destinations):
            tmp.rename(dest)
        destinations[2].write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        for tmp in temps:
            tmp.unlink(missing_ok=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--reserved-seeds", action="append", default=[])
    args = p.parse_args()
    for folder, expected in (
        (args.train, set(range(98701000, 98701072))),
        (args.valid, set(range(98702000, 98702024))),
    ):
        require((Path(folder) / "replay.json").is_file(), "missing replay provenance")
        games = json.loads((Path(folder) / "teacher.json").read_text())["games"]
        require(
            {g["seed"] for g in games} == expected,
            "CLI requires the designated fresh split maps",
        )
    result = run(args.train, args.valid, args.output, [EVAL, *args.reserved_seeds])
    print(json.dumps(result["splits"], indent=2))


if __name__ == "__main__":
    main()
