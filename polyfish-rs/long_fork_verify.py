"""Cross-check the played panels and quantify policy regret on the closed test split."""

import json

import numpy as np

from long_adaptive_arena import replay_check
from long_fork_arena import ARENA, info, seeds
from long_fork_data import STUDY, reserve
from long_school import RUN
from long_seed_arena import manifest


def read(path):
    return json.loads(path.read_bytes())


def policy():
    held = STUDY / "held_out"
    arms = read(held / "selection.json")["policies"]
    results = {a: read(held / (a + ".json")) for a in arms}
    test = results["prior"]
    maps = sorted(test["by_map"])
    draws = np.random.default_rng(832).integers(len(maps), size=(10000, len(maps)))

    def values(row):
        if any(row[k] != test[k] for k in ("groups", "teacher", "seeds")):
            raise ValueError("policy panel mismatch")
        if sorted(row["by_map"]) != maps:
            raise ValueError("different policy test seeds")
        x = np.asarray([row["by_map"][m] for m in maps])
        np.testing.assert_allclose(
            x.mean(0), [row[k] for k in ("loss", "match", "regret")]
        )
        return x

    out = {}
    for arm, result in results.items():
        delta = values(result) - values(test)
        out[arm] = {
            "delta_vs_prior": delta.mean(0).tolist(),
            "ci95_loss_match_regret": np.quantile(
                delta[draws].mean(1), [0.025, 0.975], axis=0
            ).T.tolist(),
        }
    return out


def replication():
    out = {}
    config = read(STUDY / "replication.json")
    for a, b in zip(
        ("match1", "match2", "match3"), config["seeds"].split(), strict=True
    ):
        original, fresh = (manifest(seeds(p)) for p in (a, b))
        if not all(
            dict(old, seed=new["seed"]) == new
            for old, new in zip(original, fresh, strict=True)
        ):
            raise ValueError("replication tribe pair mismatch")
        out[b] = {}
        for arm in (config["reference"], config["primary"], config["secondary"]):
            first, second = [read(ARENA / name / (arm + ".json")) for name in (a, b)]
            for data, panel in ((first, a), (second, b)):
                if data["sha256"] != info(arm, seeds(panel)):
                    raise ValueError("different identity")
            if first["config"] != second["config"]:
                raise ValueError("different game settings")
            out[b][arm] = len(second["games"])
    return out


def parity():
    out = {}
    for arm, name in (("base", "base"), ("prior", "student")):
        old = read(RUN / "adaptive/might" / (name + ".json"))
        new = read(ARENA / "fixed" / (arm + ".json"))
        games = list(zip(old["games"], new["games"], strict=True))
        keys = ("seed", "seat", "turn_details", "traces", "results")
        out[arm] = sum(all(a[k] == b[k] for k in keys) for a, b in games)
        if out[arm] != 200:
            raise ValueError(f"{arm} changed on fixed games")
    return out


def timing_controls():
    reports = {}
    for panel in ("guard1", "guard2", "guard3"):
        current = read(STUDY / "speed" / panel / "base.json")
        reports[panel] = {}
        for label, file in (
            ("earlier", RUN / panel / "bmguard.json"),
            ("previous", RUN / "adaptive/optimized" / panel / "base.json"),
        ):
            before = read(file)
            report = replay_check(before, current)
            report["different_records"] = [
                {
                    "seed": old["seed"],
                    "seat": old["seat"],
                    "old": old["results"],
                    "new": new["results"],
                    "first_different_search": next(
                        (
                            i
                            for i, (a, b) in enumerate(
                                zip(old["traces"], new["traces"])
                            )
                            if a != b
                        ),
                        None,
                    ),
                    "different_fields": [k for k in old if old[k] != new[k]],
                }
                for old, new in zip(before["games"], current["games"], strict=True)
                if old != new
            ]
            reports[panel][label] = report
    return reports


if __name__ == "__main__":
    reserve()
    result = {"policy": policy(), "fixed_games": parity(), "replication": replication()}
    result["timing_controls"] = timing_controls()
    (STUDY / "audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)
