"""Verify the proposals and energy choices on matched frozen A1 drafts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from prepare_action_dependency_corpus import OUT, PANEL, SEED_DIR, exact
from run_a1_energy_repair import MASKED
from run_a1_teacher_comparison import BACKBONE, SPLIT
from run_action_sequence_experiment import ENGINE_DIR, read_json, write_json
from world_pilot_actor_search import require_device
from world_pilot_sequence_data import Sequences, read_shard, sha256
from world_pilot_staged_sequence import (END, MASK, CalibratedScorer, canonical, evaluate_scorer,
                                         load_staged, model_input)


def load_scorer(directory, step, device):
    base = load_staged(directory / f"step_{step:05d}/sequence_scorer.pt", device)
    weights = read_json(directory / "calibration.json")["weights"]
    return CalibratedScorer(base, weights, device).eval()


def moves(codes, root, tokens):
    return (tuple(root), *(codes[i] for i in tokens if i <= END))


@torch.inference_mode()
def generate(args):
    seeds = read_json(args.split)[args.part]
    data = Sequences(args.corpus / "features" / args.part, sha256(args.checkpoint), seeds)
    models = ({"id": (args.models, "id"), "structured": (args.models, "structured")} if args.large_models is None
              else {"small": (args.models, args.representation), "large": (args.large_models, args.representation)})
    scorers = {name: load_scorer(directory / f"{rep}_scorer", args.steps, args.device)
               for name, (directory, rep) in models.items()}
    if args.phase == "scorer":
        repairers = {"id": load_staged(MASKED.with_suffix(".pt"), args.device)}
    else:
        repairers = {name: load_staged(directory / f"{rep}_repair/step_{args.steps:05d}/masked.pt", args.device)
                     for name, (directory, rep) in models.items()}
    codes = tuple(map(tuple, next(iter(repairers.values())).codes.cpu().tolist()))
    base = args.output_dir
    inputs_dir = base / "drafts"
    plans_dir = base / "plans"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    plans_dir.mkdir(exist_ok=True)
    positions = data.data["keys"]
    rng = torch.Generator().manual_seed(92041)
    for seed in seeds:
        ids = torch.from_numpy((data.seed_by_path == seed).nonzero()[0])
        selected = ids[torch.randperm(len(ids), generator=rng)[:args.roots_per_map]]
        plans, drafts = [], []
        seen = set()
        for batch_ids in selected.split(96):
            batch = data.batch(batch_ids, args.device)
            ctx = model_input(batch)
            original = canonical(batch.draft)
            scores = {name: scorer(*ctx, original) for name, scorer in scorers.items()}
            ranked = {}
            for name, actor in repairers.items():
                suspicious = (scores[name][0] > 0) & (original < END)
                logits = actor(*ctx, original.masked_fill(suspicious, MASK))
                choices = logits[..., :END].topk(3, dim=-1).indices
                ranked[name] = [torch.where(suspicious, candidate, original) for candidate in choices.unbind(-1)]
            picks = {}
            for name, scorer in scorers.items():
                candidates = ranked["id" if args.phase == "scorer" else name]
                all_energies = torch.stack([scores[name][1], *(scorer(*ctx, candidate)[1] for candidate in candidates)], 1)
                all_energies = all_energies.masked_fill(~all_energies.isfinite(), torch.inf)
                picks[name] = (all_energies.argmin(1).tolist(), [candidate.tolist() for candidate in candidates])
            keys = positions[data.data["decision"][batch_ids].long()].tolist()
            for i, (key, root, tokens) in enumerate(zip(keys, batch.root.tolist(), original.tolist(), strict=True)):
                raw = moves(codes, root, tokens)
                record = {"key": key, "raw": raw, "arms": {}}
                for name, (chosen, candidates) in picks.items():
                    pool = [raw, *(moves(codes, root, candidate[i]) for candidate in candidates)]
                    record["arms"][name] = {"chosen": chosen[i], "pool": pool}
                    for sequence in pool:
                        identity = (tuple(key), sequence)
                        if identity not in seen:
                            seen.add(identity)
                            drafts.append(dict(zip(("turn", "seat", "branch", "ply", "moves"),
                                                   (*key, sequence), strict=True)))
                plans.append(record)
        with (inputs_dir / f"{seed}.jsonl").open("w") as stream:
            for draft in drafts:
                stream.write(json.dumps(draft, separators=(",", ":")) + "\n")
        write_json(plans_dir / f"{seed}.json", plans)
    for name, scorer in scorers.items():
        metrics = evaluate_scorer(scorer, data, args.device, 128)
        write_json(base / f"{name}_score.json", metrics)
    write_json(base / "generation.json", {"phase": args.phase, "part": args.part,
                                         "arms": list(models), "roots_per_map": args.roots_per_map, "seeds": seeds})


def verify(args):
    base = args.output_dir
    exact(args, args.part, base / "verified", base / "drafts")
    names = read_json(base / "generation.json").get("arms", ("id", "structured"))
    totals = {name: Counter() for name in names}
    maps = {}
    for seed in read_json(args.split)[args.part]:
        verified = {}
        for row in read_shard(base / "verified" / f"{seed}.jsonl.gz"):
            if row["type"] != "decision":
                continue
            key = tuple(row[name] for name in ("turn", "seat", "branch", "ply"))
            for candidate in row["drafts"]:
                sequence = tuple(map(tuple, candidate["moves"]))
                verified[key, sequence] = len(candidate["states"]) - 1
        mapped = {name: Counter() for name in totals}
        for row in read_json(base / "plans" / f"{seed}.json"):
            key = tuple(row["key"])
            for name, arm in row["arms"].items():
                pool = [tuple(map(tuple, seq)) for seq in arm["pool"]]
                before, after = pool[0], pool[arm["chosen"]]
                before_prefix, after_prefix = verified[key, before], verified[key, after]
                valid_before, valid_after = before_prefix == len(before), after_prefix == len(after)
                any_valid = any(verified[key, sequence] == len(sequence) for sequence in pool[1:])
                first_edit = next((i for i, (a, b) in enumerate(zip(before, after, strict=True))
                                   if a != b), None)
                counts = mapped[name]
                counts.update({
                    "drafts": 1, "raw_legal": int(valid_before), "chosen_legal": int(valid_after),
                    "edited": int(first_edit is not None), "fixed": int(not valid_before and valid_after),
                    "broken": int(valid_before and not valid_after), "raw_prefix": before_prefix,
                    "chosen_prefix": after_prefix, "invalid": int(not valid_before),
                    "valid_proposal_on_invalid": int(not valid_before and any_valid),
                    "valid_proposal": int(any_valid),
                    "edited_only_after_failure": int(not valid_before and first_edit is not None and first_edit > before_prefix),
                })
        maps[str(seed)] = mapped
        for name, counts in mapped.items():
            totals[name].update(counts)
    write_json(base / "verification.json", {"totals": totals, "maps": maps})
    print(totals, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("scorer", "combined"), required=True)
    parser.add_argument("--part", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--corpus", type=Path, default=OUT / "corpus")
    parser.add_argument("--models", type=Path, default=OUT / "stage_a")
    parser.add_argument("--large-models", type=Path, help="compare two corpus sizes with the same representation")
    parser.add_argument("--representation", choices=("id", "structured"), default="structured")
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--checkpoint", type=Path, default=BACKBONE)
    parser.add_argument("--engine", type=Path, default=ENGINE_DIR / "target/profiling/world_pilot")
    parser.add_argument("--seed-dir", type=Path, default=SEED_DIR)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--roots-per-map", type=int, default=96)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    if args.steps < 1 or args.roots_per_map < 1:
        parser.error("checkpoint step and sample size must be positive")
    if args.large_models is not None and args.phase != "combined":
        parser.error("corpus-size comparisons use the combined repair path")
    if args.output_dir is None:
        args.output_dir = args.models / f"{args.phase}_{args.part}"
    torch.set_num_threads(4)
    if not (args.output_dir / "generation.json").is_file():
        require_device(args.device)
        generate(args)
    verify(args)


if __name__ == "__main__":
    main()
