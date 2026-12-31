"""Cross-check archived controls and the compact policy checkpoint against the live study."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from goal_executor import OUT
from goal_executor_report import turns
from goal_executor_train import Actor, export
from long_adaptive_arena import OUT as RESULTS
from long_school import DATA
from long_seed_arena import ARENA, digest
from long_spatial import RUN, check_actor


def verify_student():
    folder = DATA / "student"
    state = torch.load(folder / "actor.pt", map_location="cpu", weights_only=True)
    model = Actor()
    model.load_state_dict(state["model"])
    records = list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))
    epoch = state["selection"]["epoch"]
    assert records[epoch]["valid"]["loss"] == state["selection"]["validation_loss"]
    assert (
        records[epoch]["valid"]["loss"]
        <= min(r["valid"]["loss"] for r in records) + 1e-5
    )
    with TemporaryDirectory() as work:
        export(model, Path(work))
        assert digest(Path(work) / "actor.f32") == digest(folder / "actor.f32")
    check_actor(folder)
    before, after = (
        np.fromfile(path / "actor.f32", dtype="<f4") for path in (OUT, folder)
    )
    return {
        "selection": state["selection"],
        "changed": np.nonzero(before != after)[0].tolist(),
        "sha256": digest(folder / "actor.f32"),
        "start": summary(records[0]),
        "end": summary(records[epoch]),
    }


def summary(row):
    return {
        s: {k: v for k, v in row[s].items() if k != "by_map"}
        for s in ("train", "valid")
    }


def check(games, reference):
    old = json.loads(reference.read_bytes())["games"]
    differences = []
    for a, b in zip(old, games, strict=True):
        assert (a["seed"], a["seat"]) == (b["seed"], b["seat"])
        assert a["results"] == b["results"]
        if a["traces"] == b["traces"] and a["turn_details"] == b["turn_details"]:
            continue
        x, y = list(turns(a)), list(turns(b))
        differences.append(
            {
                "seed": a["seed"],
                "seat": a["seat"],
                "same_outcome": a.get("outcome") == b.get("outcome"),
                "same_grades": a["turn_details"] == b["turn_details"],
                "same_actions": [v for _, v in x] == [v for _, v in y],
                "changed_turns": [
                    {
                        "turn": u["turn"],
                        "same_multiset": sorted(moves) == sorted(other),
                        "original": moves,
                        "current": other,
                    }
                    for (u, moves), (_, other) in zip(x, y, strict=True)
                    if moves != other
                ],
            }
        )
    return differences


def main():
    student = verify_student()
    controls = {}
    for panel in ("might", "guard1", "guard2", "guard3"):
        directory = RESULTS / panel
        assert (
            json.loads((directory / "student.json").read_bytes())["sha256"][
                "active_actor"
            ]
            == student["sha256"]
        )
        refs = {"base": RUN / panel / "bmguard.json"}
        if panel == "might":
            refs = {
                "base": ARENA / "might/latent.json",
                "single": ARENA / "branches/single.json",
            }
        for arm, path in refs.items():
            current = json.loads((directory / f"{arm}.json").read_bytes())
            controls[f"{panel}_{arm}"] = check(current["games"], path)
    result = {"student": student, "control_differences": controls}
    (RESULTS / "verification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(controls)


if __name__ == "__main__":
    main()
