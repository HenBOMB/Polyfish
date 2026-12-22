"""Audit exact A1 draft replay and test a frozen scorer on the validation maps."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibrate_staged_sequence import fit, inputs
from world_pilot_sequence_data import Sequences, decision_paths, read_shard, sha256
from world_pilot_staged_sequence import CalibratedScorer, evaluate_scorer, load_staged


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def key(row, draft):
    return (row["turn"], row["seat"], row["branch"], row["ply"], tuple(map(tuple, draft["moves"])))


def audit(corpus, split, backbone):
    reports = {}
    for part in ("train", "validation"):
        features = read_json(corpus / "features" / part / "manifest.json")
        drafts_dir = corpus / "drafts" / part
        drafts = read_json(drafts_dir / "manifest.json")
        seeds = split[part]
        if (features["seeds"] != seeds or drafts[f"{part}_seeds"] != seeds
                or features["backbone_sha256"] != backbone or drafts["backbone_sha256"] != backbone):
            raise ValueError(f"different seeds or backbone in {part} manifests")
        totals, invalid_at, lengths = Counter(), Counter(), Counter()
        for seed in seeds:
            source = corpus / "verified" / part / f"{seed}.jsonl.gz"
            feature = features["shards"][str(seed)]
            if sha256(source) != feature["source_sha256"]:
                raise ValueError(f"cached features do not match exact replay on map {seed}")
            with (drafts_dir / f"{seed}.jsonl").open() as stream:
                submitted = Counter(key(row, row) for row in map(json.loads, stream))
            verified = Counter()
            for row in read_shard(source):
                if row["type"] != "decision":
                    continue
                totals["decisions"] += 1
                targets = list(decision_paths(row))
                totals["features"] += len(targets)
                totals["verified_paths"] += len(row["paths"])
                for draft in row["drafts"]:
                    verified[key(row, draft)] += 1
                    moves = draft["moves"]
                    prefix = len(draft["states"]) - 1
                    invalid = draft["first_invalid"]
                    path = row["paths"][draft["repair"]]
                    legal = [row["states"][index]["legal"] for index in draft["states"]]
                    if (draft["valid"] != (invalid is None) or
                            prefix != (len(moves) if invalid is None else invalid) or
                            path["moves"][:prefix] != moves[:prefix] or
                            path["states"][:prefix + 1] != draft["states"] or
                            any(move not in choices for move, choices in zip(moves[:prefix], legal[:-1], strict=True)) or
                            (invalid is not None and moves[invalid] in legal[-1])):
                        raise ValueError(f"invalid draft replay certificate on map {seed}")
                    if invalid is None:
                        totals["fully_legal_drafts"] += 1
                    else:
                        totals["repaired_drafts"] += 1
                        invalid_at[invalid] += 1
                        lengths[len(path["moves"])] += 1
                        totals["tactical_five_repairs"] += (
                            len(path["moves"]) == 5 and all(move[0] != 10 for move in path["moves"]))
            if submitted != verified or sum(verified.values()) != feature["paths"]:
                raise ValueError(f"drafts, exact labels, and cached rows differ on map {seed}")
        if totals["features"] != drafts["drafts"]:
            raise ValueError(f"draft and feature counts differ in {part}")
        reports[part] = {"maps": len(seeds), **totals, "first_invalid": invalid_at, "repair_lengths": lengths}
    return reports


def scorer_report(scorer, calibration, scorer_digest, dataset, batch):
    if calibration["scorer_sha256"] != scorer_digest:
        raise ValueError("calibration was fitted to a different scorer")
    results = evaluate_scorer(CalibratedScorer(scorer, calibration["weights"]), dataset, "cpu", batch)
    return {"gate": results["gate"], "validation": results, "scorer_sha256": scorer_digest}


def fit_calibration(scorer, scorer_digest, training):
    features, labels, differences = inputs(scorer, training)
    local, bias = fit(features, labels)
    energy, _ = fit(differences)
    return {"weights": {"local": local, "bias": bias, "energy": energy},
            "training_pairs": len(differences), "training_local_labels": len(labels),
            "scorer_sha256": scorer_digest}


def write_gate(path, report, calibration):
    result = {**report, "calibration_sha256": sha256(calibration)}
    write_json(path, result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("backbone", "split", "corpus", "scorer", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibration", type=Path, help="test an existing scorer calibration")
    mode.add_argument("--fit-calibration", type=Path, help="fit and write a calibration on A1 training maps")
    parser.add_argument("--refit-on-failure", type=Path, help="write a new A1 training calibration if required")
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    if args.refit_on_failure and not args.calibration:
        parser.error("--refit-on-failure requires --calibration")
    if args.batch < 1:
        parser.error("batch must be positive")
    torch.set_num_threads(4)
    split = read_json(args.split)
    seeds = [seed for part in ("train", "validation", "test") for seed in split[part]]
    if len(set(seeds)) != len(seeds):
        raise ValueError("sequence split leaks maps")
    backbone = sha256(args.backbone)
    if args.audit_output:
        write_json(args.audit_output, audit(args.corpus, split, backbone))
    dev = Sequences(args.corpus / "features/validation", backbone, split["validation"])
    scorer_digest = sha256(args.scorer)
    scorer = load_staged(args.scorer, backbone_digest=backbone)
    fit_path, gate_path = args.fit_calibration, args.output
    if args.calibration:
        result = scorer_report(scorer, read_json(args.calibration), scorer_digest, dev, args.batch)
        write_gate(gate_path, result, args.calibration)
        if not result["gate"] and args.refit_on_failure:
            fit_path = args.refit_on_failure
            gate_path = args.output.with_name("a1_refit_validation_gate.json")
    if fit_path:
        train = Sequences(args.corpus / "features/train", backbone, split["train"])
        fitted = fit_calibration(scorer, scorer_digest, train)
        report = scorer_report(scorer, fitted, scorer_digest, dev, args.batch)
        fitted.update(gate=report["gate"], validation={"a1": report["validation"]})
        write_json(fit_path, fitted)
        write_gate(gate_path, report, fit_path)


if __name__ == "__main__":
    main()
