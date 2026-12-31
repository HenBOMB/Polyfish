"""Evaluate all horizons on the *same* panel with fixed candidate lists."""

import argparse
import json
from collections import Counter

import torch

from recursive_search import CHECKPOINT, SEARCH, Predictor, choose, play
from recursive_search_report import compare, load, summary


def horizon(cases, depth, arm):
    name = arm if depth == 5 else arm + str(depth)
    results, changes = [], Counter()
    for q in cases:
        if arm == "engine":
            q[name] = {"pick": choose(q["scores"], depth)}
        row = compare(q, name)
        results.append(row)
        if depth > 1:
            previous = arm + str(depth - 1)
            i, j = q[name]["pick"][0], q[previous]["pick"][0]
            if q["plans"][i][0] != q["plans"][j][0]:
                before = compare(q, previous)
                changes["changed"] += 1
                gap = row["real_regret"] - before["real_regret"]
                changes["better" if gap < 0 else "worse" if gap > 0 else "equal"] += 1
    return dict(**summary(results), counts=dict(changes))


def check(old, new):
    assert len(old) == len(new)
    for a, b in zip(old, new, strict=True):
        for key in ("seed", "seat", "history", "stats"):
            assert a[key] == b[key], (a["seed"], a["seat"], key)
        for q, p in zip(a["searches"], b["searches"], strict=True):
            for key, value in q.items():
                if key != "engine_s":
                    assert p[key] == value, (a["seed"], a["seat"], q["turn"], q["ply"], key)


def run(folder):
    saved = load(folder, "panel")
    sweep = folder / "horizons"
    sweep.mkdir(exist_ok=True)
    if not (sweep / "panel.json.gz").exists():
        torch.set_num_threads(saved["threads"])
        play("panel", Predictor(CHECKPOINT), saved["base"], saved["n"], saved["workers"], sweep, sweep=True)
    games = load(sweep, "panel")["games"]
    check(saved["games"], games)
    all_rows = [q for game in games for q in game["searches"]]
    deep = [q for q in all_rows if max(map(len, q["scores"])) == 5]
    plans = [q for q in deep if q["exact"][1] == 5]
    print(len(all_rows), "decisions with identical controls and game histories")
    outputs = {}
    for key, cases in (("all", all_rows), ("five", deep), ("engine_selected_five", plans)):
        if not cases:
            continue
        print(key, len(cases))
        outputs[key] = {"n": len(cases)}
        for arm in ("engine", "raw", "local"):
            rows = [horizon(cases, d, arm) for d in range(1, 6)]
            outputs[key][arm] = rows
            print(
                arm,
                "best first",
                *[round(x["optimal"] * 100, 2) for x in rows],
                "replay",
                *[round(x["real_optimal"] * 100, 2) for x in rows],
                rows[-1]["counts"],
            )
    (sweep / "metrics.json").write_text(json.dumps(outputs, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    run(SEARCH / p.parse_args().folder)
