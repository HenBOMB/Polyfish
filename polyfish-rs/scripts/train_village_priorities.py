"""Resume the two exact critics on equal-budget original and village-priority data."""

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import time

import torch

from audit_exact_strategic_critic import SEEDS, STEPS
from audit_settlement_value import encode_slates, inputs, model_for
from audit_strategic_sites import development
from continue_strategic_forecast import combine
from distill_portfolio_value_gaps import regret
from evaluate_portfolio_commitments import paired_interval
from run_portfolio_planner import PROJECT, checkpoint_identity, log_json, read_json
from run_strategic_fresh_cycles import fresh_split
from strategic_portfolio_targets import facts, load_prepared_split, regions, target
from sweep_strategic_decision_weights import read_checkpoint
from train_strategic_component_forecast import board_goal_only
from train_strategic_portfolio_forecast import expected_regret
from village_priority_panel import HORIZON, STEP, CAPTURE, board


ARMS = ("two_sided", "control")
LR = .0003
HALF_BATCH = 256


@dataclass(frozen=True)
class Slates:
    ids: list
    seeds: list
    replies: torch.Tensor
    outcomes: torch.Tensor
    live: torch.Tensor


def check_branch(row, branch, position):
    events, rounds = branch["events"], branch["rounds"]
    site = row["sites"][position] if position < 2 else None
    if (branch["priority"] != site or branch["root"] != row["id"] or branch["branch"] != position
            or (branch["seed"], branch["seat"]) != (row["seed"], row["seat"])
            or not branch["terminal"] or not 1 <= len(rounds) <= HORIZON
            or (len(rounds) != HORIZON and rounds[-1]["result"] is None)
            or branch["value"] not in (0, .5, 1) or not branch["outcome"]["ending"]):
        raise ValueError("invalid village continuation")
    if site is None:
        if events:
            raise ValueError("the baseline was intervened on")
        return
    if (not events or events[0]["exchange"] or events[0]["legal_choice"][:2] != [STEP, row["source"]]
            or len({e["exchange"] for e in events}) != len(events)):
        raise ValueError("missing matched opening move")
    for e in events:
        action = rounds[e["exchange"]]["actions"][0]
        kind, source, dest, _ = e["legal_choice"]
        if (action["moveType"] != {STEP: 1, CAPTURE: 8}[kind] or action["src"] != source
                or (kind == STEP and action["target"] != dest) or (kind == CAPTURE and source != site)):
            raise ValueError("the recorded command differs from the executed intervention")


def check_splits(panel, prior, protected):
    protocols = {item["archive"] == "strategist-opening-v1" for item in panel["selected"]}
    if len(protocols) != 1:
        raise ValueError("expected one nonempty source protocol")
    fresh = protocols.pop()
    seen = set()
    for item in panel["selected"]:
        seed, split = item["game"]["seed"], item["split"]
        if seed in seen or split not in ("train", "validation", "test"):
            raise ValueError("repeated map or unknown split")
        seen.add(seed)
        if any(seed in maps for key, maps in prior.items() if key != split):
            raise ValueError("overlap with earlier development maps")
        if fresh:
            if seed in protected or seed in prior.get(split, set()):
                raise ValueError("fresh opening overlaps the existing corpus or arena")
        elif split in prior and seed not in prior[split]:
            raise ValueError("archived map changed split")


def encode_target(row):
    start = facts([row["packed"]])
    capital = int(torch.where(start.capital[0])[0].item())
    sector, distance = regions(capital)
    return torch.stack([target(b, start, capital, sector, distance) for b in row["branches"]])


def read_forks(directory, *, compact=False):
    panel = read_json(directory / "panel.json")
    config = read_json(directory / "forks/config.json")
    if config["panel"] != checkpoint_identity(directory / "panel.json"):
        raise ValueError("source panel changed")
    cases = {row["id"]: row for row in panel["selected"]}
    splits = {s: [] for s in ("train", "validation", "test")}
    for stats in read_json(directory / "forks/complete.json"):
        path = Path(stats["file"]["path"])
        if checkpoint_identity(path) != stats["file"]:
            raise ValueError("archived gzip changed")
        with gzip.open(path, "rt") as source:
            for line in source:
                row = json.loads(line)
                case = cases.pop(row["id"])
                if (any(row[k] != case[k] for k in ("sites", "seat", "turn", "game", "source", "split"))
                        or row["seed"] != case["game"]["seed"] or len(row["branches"]) != 3):
                    raise ValueError("unmatched villages or map")
                for i, branch in enumerate(row["branches"]):
                    check_branch(row, branch, i)
                    if branch["spec"] != row["branches"][0]["spec"]:
                        raise ValueError("background strategy changed")
                if [b["events"][0]["legal_choice"][2] for b in row["branches"][:2]] != case["steps"]:
                    raise ValueError("wrong paired steps")
                if compact:
                    # Compute trajectory facts before releasing intermediate observations.
                    row["target"] = encode_target(row)
                    for branch in row["branches"]:
                        branch["rounds"] = branch["rounds"][-1:]
                splits[row["split"]].append(row)
    if cases or any(len(rows) != panel["splits"][key] for key, rows in splits.items()):
        raise ValueError("incomplete forks")
    return splits


def holdings(row):
    return [(board(x["rounds"][-1]["packed"])[31, row["sites"]] > 0).tolist() for x in row["branches"]]


def direct_swap(owned):
    return owned[0] == [True, False] and owned[1] == [False, True]


def summarize(rows):
    stats = Counter()
    for row in rows:
        a, b, c = row["branches"]
        stats["starts"] += 1
        stats["hierarchy"] += int(row["hierarchy"])
        owned = holdings(row)
        swap = direct_swap(owned)
        distinct = a["value"] != b["value"]
        stats["swap"] += int(swap)
        stats["decisive_swap"] += int(swap and distinct)
        stats["ab_disagree"] += int(distinct)
        stats["slate_disagree"] += int(len({x["value"] for x in (a, b, c)}) > 1)
        stats["all_live"] += int(all(x["rounds"][-1]["result"] is None for x in (a, b, c)))
        stats["same_count_swap"] += int(swap and a["rounds"][-1]["facts"]["cities"] == b["rounds"][-1]["facts"]["cities"])
        for i, branch in enumerate((a, b)):
            stats["target_held"] += int(owned[i][i])
            stats["other_branch_held"] += int(owned[1-i][i])
            stats["baseline_held"] += int(owned[2][i])
            stats["priority_actions"] += len(branch["events"])
            stats["overrides"] += sum(e["legal_choice"] != e["actor_choice"] for e in branch["events"])
    return dict(stats)


def village_inputs(rows, ref, saved, norm):
    labels, outcomes, live = [], [], []
    for row in rows:
        labels.append(row["target"] if "target" in row else encode_target(row))
        outcomes.append([b["value"] for b in row["branches"]])
        live.append([b["rounds"][-1]["result"] is None for b in row["branches"]])
    data = Slates([r["id"] for r in rows], [r["seed"] for r in rows], torch.stack(labels)[:, None],
                  torch.tensor(outcomes, dtype=torch.float32)[:, None], torch.tensor(live)[:, None])
    chunks = (rows[i:i+64] for i in range(0, len(rows), 64))
    batches = ((chunk, [b["rounds"] for r in chunk for b in r["branches"]]) for chunk in chunks)
    return encode_slates(data, {r["seed"]: r["game"] for r in rows}, batches, ref, saved, norm)[0]


@torch.no_grad()
def metric(model, data):
    scores = model(data.replies).squeeze(-1)
    return {"loss": float(expected_regret(scores, data.outcomes)),
            "regret": float(regret(scores[:, 0], data.outcomes[:, 0]).mean())}


def fit(arm, checkpoint, train, valid, extra, targeted_valid, mixed):
    seed = checkpoint["seed"]
    torch.manual_seed(seed)
    model = model_for(arm)
    model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    generator = torch.Generator().manual_seed(seed)
    history, best = [], None
    for step in range(STEPS + 1):
        if step % 20 == 0:
            stats = {name: metric(model, panel) for name, panel in
                     (("old_train", train), ("village_train", extra),
                      ("old_valid", valid), ("village_valid", targeted_valid))}
            history.append({"step": step, **stats})
            key = tuple(stats["old_valid"][k] + stats["village_valid"][k] for k in ("regret", "loss"))
            if best is None or key < best[0]:
                best = key, step, {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        if step == STEPS:
            break
        old = torch.randperm(len(train.ids), generator=generator)
        new = torch.randperm(len(extra.ids), generator=generator)
        n = min(HALF_BATCH, len(extra.ids), len(train.ids) // 2)
        loss = 0.
        for panel, index in ((train, old[:n]), (extra, new[:n]) if mixed else (train, old[n:2*n])):
            scores = model(panel.replies[index]).squeeze(-1)
            loss += expected_regret(scores, panel.outcomes[index]) * .5
        if not loss.isfinite():
            raise ValueError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    selected = {**checkpoint, "model": best[2], "step": best[1], "original_step": checkpoint["step"],
                "mixed": mixed}
    return selected, {**selected, "step": STEPS, "model": model.state_dict()}, history


def train(args, original, valid, manifest, saved, norm, folds, history):
    old = inputs(original.data, [(args.original, "train")], manifest, original.ref, saved, norm)[0]
    val = inputs(valid, [(args.original, "validation")], manifest, original.ref, saved, norm)[0]
    extra, vextra = [village_inputs(folds[s], original.ref, saved, norm) for s in ("train", "validation")]
    locked = {"seeds": SEEDS, "lr": LR, "batch": 2 * HALF_BATCH, "updates": STEPS, "runs": {},
              "collection": checkpoint_identity(args.root / "forks/complete.json"),
              "development": {s: summarize(folds[s]) for s in ("train", "validation")}}
    for arm in ARMS:
        for label in ("frozen", "replay", "mixed"):
            runs = []
            for seed, entry in zip(SEEDS, history["fits"][arm], strict=True):
                source = entry["checkpoint"]
                if label == "frozen":
                    runs.append({"checkpoint": source})
                    continue
                initial = read_checkpoint(source)
                if initial["seed"] != seed or initial["arm"] != arm:
                    raise ValueError("wrong starting checkpoint")
                checkpoint, final, trace = fit(arm, initial, old[arm], val[arm], extra[arm], vextra[arm], label == "mixed")
                path = args.output / f"{arm}_{label}_{seed}.pt"
                last_path = args.output / f"{arm}_{label}_{seed}_last.pt"
                torch.save(checkpoint, path)
                torch.save(final, last_path)
                runs.append({"checkpoint": checkpoint_identity(path), "step": checkpoint["step"],
                             "last": checkpoint_identity(last_path), "trace": trace})
                print(arm, label, seed, checkpoint["step"], flush=True)
            locked["runs"][f"{arm}_{label}"] = runs
    log_json(args.output / "locked.json", locked)


@torch.no_grad()
def test(batches, runs, output, label, swaps=None):
    data = batches["control"]
    outcome = data.outcomes[:, 0]
    decisive = outcome.amax(-1) != outcome.amin(-1)
    live = data.live[:, 0].all(-1) & decisive
    ab = outcome[:, 0] != outcome[:, 1]
    focus = ab & swaps if swaps is not None else None
    results = {"starts": len(data.ids), "maps": len(set(data.seeds)), "decisive": int(decisive.sum()),
               "live_decisive": int(live.sum()), "ab_disagree": int(ab.sum()), "arms": {}, "paired": {}}
    costs, scores = {}, {}
    if focus is not None:
        results["decisive_swaps"] = int(focus.sum())
    for name, variants in runs.items():
        values = []
        for run in variants:
            checkpoint = read_checkpoint(run["checkpoint"])
            arm = checkpoint["arm"]
            model = model_for(arm)
            model.load_state_dict(checkpoint["model"])
            values.append(model.eval()(batches[arm].replies)[:, 0, :, 0])
        scores[name] = torch.stack(values)
        cost = costs[name] = torch.stack([regret(x, outcome) for x in values])
        results["arms"][name] = {
            "regret": float(cost.mean()), "per_fit": cost.mean(1).tolist(),
            "live_decisive_regret": float(cost[:, live].mean()) if live.any() else None,
            "best_on_decisive": float((cost[:, decisive] == 0).float().mean()) if decisive.any() else None,
            "ab_correct": int(((scores[name][:, ab, 0] - scores[name][:, ab, 1]) *
                               (outcome[ab, 0] - outcome[ab, 1]) > 0).sum()),
            "changed_picks_vs_frozen": int((scores[name].argmax(-1) != scores[f"{arm}_frozen"].argmax(-1)).sum()),
        }
        if focus is not None and focus.any():
            # Compare A and B alone, without the unchanged branch as a third option.
            margin = (scores[name][:, focus, 0] - scores[name][:, focus, 1]) * (outcome[focus, 0] - outcome[focus, 1])
            results["arms"][name]["swap_correct_by_fit"] = (margin > 0).sum(1).tolist()
            results["arms"][name]["swap_ties_by_fit"] = (margin == 0).sum(1).tolist()
    if label.startswith("village"):
        results["unchanged_strategy_regret"] = float((outcome.amax(-1) - outcome[:, 2]).mean())
    for arm in ARMS:
        for baseline in ("replay", "frozen"):
            change = costs[f"{arm}_mixed"] - costs[f"{arm}_{baseline}"]
            results["paired"][f"{arm}_mixed_minus_{baseline}"] = {
                "delta": float(change.mean()), "better": int((change < 0).sum()), "worse": int((change > 0).sum()),
                "paired_95": paired_interval(list(zip(data.seeds, change.mean(0).tolist(), strict=True)))}
    torch.save({"ids": data.ids, "seeds": data.seeds, "outcomes": outcome, "scores": scores,
                "costs": costs, "live": data.live}, output / f"{label}_paired.pt")
    return results


def final_runs(locked):
    return {key: [{"checkpoint": entry.get("last", entry["checkpoint"])} for entry in run]
            for key, run in locked["runs"].items()}


def transfer_check(args, manifest, original, prior, saved, norm, folds):
    """Keep general evaluation maps disjoint from every targeted position."""
    lock = read_json(args.output / "locked.json")
    if lock["collection"] != checkpoint_identity(args.root / "forks/complete.json"):
        raise ValueError("village collection changed")
    panel = board_goal_only(load_prepared_split(args.original / "prepared", "test", manifest))
    excluded = {row["seed"] for rows in folds.values() for row in rows}
    for i in (1, 2):
        excluded.update(fresh_split(args.cycles, i, "test", manifest).seeds)
    if set(panel.seeds) & (prior["train"] | prior["validation"]):
        raise ValueError("transfer check overlaps development")
    keep = [i for i, seed in enumerate(panel.seeds) if seed not in excluded]
    ordinary = inputs(panel, [(args.original, "test")], manifest, original.ref, saved, norm)[0]
    chosen = {arm: Slates([panel.ids[i] for i in keep], [panel.seeds[i] for i in keep],
                          data.replies[keep], panel.outcomes[keep], panel.live[keep])
              for arm, data in ordinary.items()}
    results = test(chosen, final_runs(lock), args.output, "transfer")
    results["excluded_starts"] = len(panel.ids) - len(keep)
    log_json(args.output / "transfer.json", results)
    print(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-transfer", action="store_true")
    for name in ("root", "original", "cycles", "previous", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.root, args.output = args.root.resolve(), args.output.resolve()
    torch.set_num_threads(3)
    started = time.monotonic()
    manifest, original, valid, auxiliary = development(args)
    history = read_json(args.previous / "locked_validation.json")
    saved = read_checkpoint(history["previous"])
    checkpoint = read_checkpoint(history["fits"]["two_sided"][0]["checkpoint"])
    norm = checkpoint["norm"]
    torch.testing.assert_close(checkpoint["scale"], original.ref.scale)
    config = read_json(args.root / "forks/config.json")
    if (config["actor"] != manifest["actor"] or config["hierarchy"] != manifest["hierarchy"]
            or config["ranker"] != checkpoint_identity(Path(manifest["ranker"]))):
        raise ValueError("changed planner or actor")
    prior = {"train": set(original.data.seeds + auxiliary.seeds), "validation": set(valid.seeds)}
    sources = [root / f"batch{i}_seeds.json" for root in (args.original, args.cycles) for i in (1, 2)]
    sources.append(PROJECT / "tests/fixtures/eval_seeds.json")
    protected = {game["seed"] for path in sources for game in read_json(path)["seeds"]}
    check_splits(read_json(args.root / "panel.json"), prior, protected)
    folds = read_forks(args.root, compact=True)
    if args.check_transfer:
        transfer_check(args, manifest, original, prior, saved, norm, folds)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    train(args, original, valid, manifest, saved, norm, folds, history)
    locked = read_json(args.output / "locked.json")
    targeted = village_inputs(folds["test"], original.ref, saved, norm)
    panel = combine(*(fresh_split(args.cycles, c, "test", manifest) for c in (1, 2)))
    if set(panel.seeds) & (prior["train"] | prior["validation"]):
        raise ValueError("general evaluation overlaps training")
    paths = [(args.cycles / f"cycle_{c}/test", "test") for c in (1, 2)]
    ordinary = inputs(panel, paths, manifest, original.ref, saved, norm)[0]
    final = final_runs(locked)
    swaps = torch.tensor([direct_swap(holdings(row)) for row in folds["test"]])
    report = {"forks": {key: summarize(rows) for key, rows in folds.items()},
              "village": test(targeted, locked["runs"], args.output, "village", swaps),
              "general": test(ordinary, locked["runs"], args.output, "general"),
              "village_last": test(targeted, final, args.output, "village_last", swaps),
              "general_last": test(ordinary, final, args.output, "general_last"),
              "seconds": time.monotonic() - started}
    log_json(args.output / "report.json", report)
    print(report)


if __name__ == "__main__":
    main()
