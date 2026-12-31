"""Explain losses in the locked exact-pair comparison using complete turn transcripts."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from long_fork_value import EPS, digest, dump, readout
from long_target_cache import OUT, ROOT, STUDY, select
from long_target_fit import comparable, dataset, require

NAMES = [
    "stars",
    "income",
    "cities",
    "units",
    "army",
    "hp",
    "seen_cities",
    "seen_units",
    "seen_army",
    "seen_hp",
    "tech",
    "tiles",
]
SCALE = [20, 15, 6, 12, 40, 150, 5, 8, 30, 100, 12, 121]


def trace_groups(splits):
    turns = defaultdict(list)
    for split in splits:
        folder = STUDY / split
        data = json.loads((folder / "teacher.json").read_bytes())
        for game in data["games"]:
            for trace in game["traces"]:
                uid = (game["seed"], game["seat"], trace["turn"])
                turns[uid].extend(trace["plan"][: trace["used"]])
    return turns


def side(group):
    return {
        "count": len(group),
        "net": float(group.sum()),
        "mean": float(group.mean()),
        "median": float(np.median(group)),
        "extreme": float(group[np.abs(group).argmax()]),
    }


def diagnose():
    lock = json.loads((ROOT / "frozen.json").read_bytes())
    path = ROOT / Path(lock["file"]).parent.name / "readout.pt"
    previous = json.loads((path.parent / "held.json").read_bytes())
    require(lock["sha256"] == digest(path) == previous["sha256"], "wrong selected arm")
    splits = previous["splits"]
    net, state = readout(path)
    panel = dataset(splits, state["scale"], fitting=False)
    base = panel.selected[:, 0]
    target = panel.alias[panel.offset + select(panel, net)]
    measured = comparable(panel, torch.stack([base, target], 1)) & (base != target)
    gain = (
        (panel.labels["reply"][target] - panel.labels["reply"][base])[measured]
        .double()
        .numpy()
    )
    require(len(gain) == previous["pairs"]["base_target"]["both"], "pair changes")
    require(
        np.isclose(gain.sum(), previous["pairs"]["base_target"]["net"]),
        "pair gain changed",
    )
    by_root = {
        tuple(panel.ids[i].tolist()): (
            int(base[i] - panel.offset[i]),
            int(target[i] - panel.offset[i]),
        )
        for i in torch.where(measured)[0]
    }
    actor = np.fromfile(OUT / "actor.f32", dtype="<f4")
    coef = actor[8173:8185] / np.array(SCALE)
    history = trace_groups(splits)
    rows = []
    for split in splits:
        source = ROOT / split
        ledger = json.loads((source / "manifest.json").read_bytes())
        require(
            ledger["replies"] == digest(source / "replies.jsonl"),
            "changed exact traces",
        )
        with (source / "replies.jsonl").open() as f:
            for record in map(json.loads, f):
                uid = tuple(record["id"])
                if uid not in by_root:
                    continue
                a, b = by_root.pop(uid)
                lines = {line["line"]: line for line in record["branches"]}
                prefix = history[uid[:3]][: uid[-1]]
                require(len(prefix) == uid[-1], "wrong starting ply")
                diff = np.array(lines[b]["after"]) - np.array(lines[a]["after"])
                change = lines[b]["value"] - lines[a]["value"]
                require(abs(float(coef @ diff) - change) < 1e-5, "projection drift")
                record.update(
                    teacher_prefix=prefix,
                    base=lines[a],
                    target=lines[b],
                    gain=change,
                    visible_difference=diff.tolist(),
                    components=(coef * diff).tolist(),
                    same_first_three=lines[a]["own"][:3] == lines[b]["own"][:3],
                )
                record.pop("branches")
                rows.append(record)
    require(not by_root, "missing held case")
    rows.sort(key=lambda row: row["gain"])
    transcript = path.parent / "differences.jsonl"
    if transcript.exists():
        with transcript.open() as inp:
            require(list(map(json.loads, inp)) == rows, "transcript changed")
    else:
        with transcript.open("x") as out:
            for record in rows:
                print(json.dumps(record, allow_nan=False), file=out)
    result = {
        "diagnostic": "post-selection",
        "features": NAMES,
        "slope": coef.tolist(),
        "positive": side(gain[gain > EPS]),
        "negative": side(gain[gain < -EPS]),
        "groups": {},
        "worst": rows[:6],
        "best": rows[-3:],
    }
    for name, group in [
        ("loss", [r for r in rows if r["gain"] < -EPS]),
        ("gain", [r for r in rows if r["gain"] > EPS]),
        ("all", rows),
    ]:
        dx = np.array([r["visible_difference"] for r in group])
        signed = np.array([r["gain"] for r in group])
        only_opp = (
            (dx[:, 6:10] != 0).any(1)
            & (dx[:, :6] == 0).all(1)
            & (dx[:, 10:] == 0).all(1)
        )
        result["groups"][name] = {
            "maps": len({r["id"][0] for r in group}),
            "turns": len({tuple(r["id"][:3]) for r in group}),
            "changed_cities": int((dx[:, 2] != 0).sum()),
            "changed_seen_cities": int((dx[:, 6] != 0).sum()),
            "changed_seen_units": int((dx[:, 7] != 0).sum()),
            "visible_deltas": dx.sum(0).tolist(),
            "only_opponent": int(only_opp.sum()),
            "only_opponent_net": float(signed[only_opp].sum()),
            "contribution": (dx * coef).sum(0).tolist(),
            "after_clipping": {
                str(t): float(signed.clip(-t, t).sum()) for t in (0.1, 0.25, 0.5)
            },
        }
    summary = path.parent / "tails.json"
    if summary.exists():
        saved = json.loads(summary.read_bytes())
        require(
            all(
                saved[key] == result[key]
                for key in ("positive", "negative", "worst", "best")
            ),
            "tails changed",
        )
    else:
        dump(summary, result)
    print(result["positive"], result["negative"], result["groups"]["all"])
    for row in rows[:6]:
        print(
            row["id"],
            row["gain"],
            row["visible_difference"],
            "shared",
            row["teacher_prefix"],
        )
        for arm in ["base", "target"]:
            print(arm, row[arm]["own"], row[arm]["reply"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    diagnose()
