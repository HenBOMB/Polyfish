"""Verify complete own turns, diagnostics, fresh-map pairing and within-map differences."""

import argparse
import json
from collections import Counter

import numpy as np
import torch

from goal_executor_report import audit, paired, rates
from long_executor import RUN, SPLITS
from long_rank_train import cache, features, prepare, regressor, stats

TESTS = ("final", "verify", "repeat")
ARMS = ("base_metal", "resume_metal", "base_full", "base_reference", "base_exact", "base_bound")


def replay(split, name):
    data = json.loads((RUN / split / f"{name}.json").read_text())
    config = data["config"]
    assert (config["width"], config["depth"], config["burst"], config["margin"]) == (12, 10, 3, 0.75)
    assert "panel" not in config and not config.get("blind")
    assert config["rerank"] == (data.get("rank") in ("full", "full2"))
    if name in ("base_full", "base_full2"):
        assert data["rank"] == name.removeprefix("base_")
    assert config.get("reference", False) == (name == "base_reference")
    if config["rerank"]:
        u = data["usage"]
        assert u["source"] == "long1" and u["device"] == "mps"
        assert set(map(int, u["kinds"])) == set(range(1, 9))
        assert sum(u["steps"].values()) == sum(u["kinds"].values())
        assert sum(u["lengths"].values()) == u["candidates"]
        assert u["changed"] == data["performance"].get("reranked", u["changed"])
        assert u["first"] > 0
    data["stats"] = {
        k: np.sum([g["metrics"][k] for g in data["games"]], axis=0).tolist() for k in ("met", "orders")
    }
    maps, metrics = audit(data, split)
    assert np.isclose(metrics["rates"][0], data["metrics"]["adherence"])
    assert np.isclose(metrics["rates"][-1], data["metrics"]["rate"])
    metrics.update(
        usage=data.get("usage"),
        overrides=data["performance"].get("reranked"),
        roots=data["performance"]["roots"],
    )
    return maps, metrics


def compare(splits, names, extra_pairs=()):
    results = {}
    maps = {}
    for name in names:
        series = {}
        batches = []
        total = Counter()
        for split in splits:
            batch, arm = replay(split, name)
            series[split] = arm
            batches.append(batch)
            if arm["usage"]:
                total.update({k: v for k, v in arm["usage"].items() if isinstance(v, int) and k != "epoch"})
                total.update(
                    {
                        "transitions": sum(arm["usage"]["steps"].values()),
                        "depth10": arm["usage"]["steps"].get("10", 0),
                    }
                )
        maps[name] = np.concatenate(batches)
        counts = maps[name].sum(0)
        results[name] = {
            "counts": counts.tolist(),
            "rates": rates(counts).tolist(),
            "wdl": np.sum([s["wdl"] for s in series.values()], axis=0).tolist(),
            "held_lost": np.sum([s["held_lost"] for s in series.values()], axis=0).tolist(),
            "seconds": float(np.median([s["elapsed"] for s in series.values()])),
            "usage": total,
            "runs": series,
        }
        print(name, results[name]["wdl"], results[name]["rates"], results[name]["seconds"])
    comparisons = {}
    for a, b in (
        *extra_pairs,
        ("base_full", "base_metal"),
        ("base_full", "base_exact"),
        ("base_reference", "base_metal"),
        ("base_exact", "base_reference"),
        ("resume_metal", "base_metal"),
        ("base_full2", "base_full"),
        ("base_full2", "base_metal"),
        ("base_full2", "base_exact"),
    ):
        if a in maps and b in maps:
            comp = paired(maps[a], maps[b])
            comparisons[f"{a}-{b}"] = comp
            print(a, b, comp["delta"][-1], comp["ci"][-1])
    return {"arms": results, "paired": comparisons}


@torch.no_grad()
def calibration():
    data = prepare(cache("hold"))
    output = {"compact": stats(data, data["old"])}
    for name in ["readout", "readout2"]:
        path = RUN / f"{name}.pt"
        if path.exists():
            obj = torch.load(path, weights_only=True)
            model = regressor(len(obj["scale"]))
            model.load_state_dict(obj["model"])
            pred = model(features(data, obj["scale"])).flatten() * (data["n"] > 0)
            output[name] = stats(data, pred)
            assert np.isclose(output[name]["regret"], obj["row"]["metrics"]["regret"])
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vacancies", action="store_true")
    parser.add_argument("--control", default="fast")
    parser.add_argument("--variant", default="vacancies")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.vacancies:
        control, variant = args.control, args.variant
        splits = ("fresh",) if args.fresh else TESTS
        for split in splits:
            a, b = [json.loads((RUN / split / f"{tag}.json").read_bytes()) for tag in (control, variant)]
            assert a["config"] | {"combat_vacancies": True} == b["config"]
            assert a["rank"] == b["rank"] == "full"
        results = compare(splits, (control, variant), ((variant, control),))
        suffix = "_fresh" if args.fresh else ""
        (RUN / "perf" / f"{variant}_vs_{control}{suffix}.json").write_text(json.dumps(results, indent=2) + "\n")
        return
    seen = set()
    for name in ("gate", "panel", "hold", "extra", "pilot", "fresh", *TESTS):
        base, n = SPLITS[name]
        block = set(range(base, base + n))
        assert block.isdisjoint(seen)
        seen.update(block)
    for training in ("continuation", "check"):
        manifest = json.loads((RUN.parent / training / "manifest.json").read_text())
        seeds = [g["seed"] for g in manifest["games"]]
        assert len(set(seeds)) == manifest["maps"] and seen.isdisjoint(seeds)
        seen.update(seeds)
    a, b = [json.loads((RUN / "pilot" / f"{name}.json").read_text()) for name in ("bucket", "base_full")]
    assert a["games"] == b["games"]
    results = compare(TESTS, ARMS)
    results["calibration"] = calibration()
    if all((RUN / s / "base_full2.json").exists() for s in TESTS):
        results["continuation"] = compare(TESTS, ("base_full2", "base_full", "base_metal", "base_exact"))
    (RUN / "report.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
