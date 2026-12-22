"""Compare two-sided settlement values on exact archived five-exchange forks."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean
import time

import torch

from audit_exact_strategic_critic import SEEDS, STEPS
from audit_strategic_sites import SiteCritic, augment, development, prepare_features, shards
from continue_strategic_forecast import combine
from distill_portfolio_value_gaps import regret
from evaluate_portfolio_commitments import paired_interval
from run_portfolio_planner import checkpoint_identity, log_json, read_json
from run_strategic_fresh_cycles import fresh_split
from strategic_portfolio_targets import NAMES
from strategic_settlement import FIELDS, META, POOLS, SettlementCritic, anchors, public_tribes, tokens
from strategic_site_features import ARMY, clock, features, regions
from sweep_strategic_decision_weights import read_checkpoint
from train_strategic_portfolio_forecast import train_critic
from world_pilot_portfolio_train import unpack_frames


RICH = ("no_denial", "two_sided")
ARMS = ("control", "army", "hybrid", *RICH)
EXAMPLES = {"96588094:9:2": (30, 74), "96588322:12:1": (57, 91)}


def model_for(arm):
    return SettlementCritic(arm == "two_sided") if arm in RICH else SiteCritic(arm)


def normalize(rows, scale):
    meta, descriptors = rows.split((len(META), 2 * len(FIELDS)), -1)
    both = descriptors.reshape(-1, 2, len(FIELDS))
    if scale is None:
        scale = both.flatten(0, 1).std(0).clamp_min(.25)
    return torch.cat((meta, (both / scale).flatten(1)), 1), scale


def inputs(data, paths, manifest, ref, saved, norm=None):
    games = {row["seed"]: row for folder, split in paths
             for row in read_json(folder / "split_plan.json")[split]}
    return encode_slates(data, games, shards(paths, data, manifest), ref, saved, norm)


def encode_slates(data, games, batches, ref, saved, norm):
    table, probe = saved["table"], saved["probes"]["supported"]
    turns, armies, sites, descriptors, counts, examples = [], [], [], [], [], {}
    for rows, branches in batches:
        start = unpack_frames([r["packed"] for r in rows], "cpu")
        turn = clock(start)
        if turn.tolist() != [row["turn"] for row in rows]:
            raise ValueError("decision clock mismatch")
        tribes, cap = public_tribes(rows, games, start), anchors(start)
        turns.append(turn)
        for i, row in enumerate(rows):
            if row["id"] in EXAMPLES:
                # Check actual decision-time villages, independently of the future branches.
                board = start[i:i+1]
                _, old = features(board, table)
                _, _, city, neutral = regions(board)
                values, _ = tokens(board, cap[i:i+1], tribes[i:i+1], turn[i:i+1], old, probe)
                indices = (city | neutral)[0].nonzero().flatten().tolist()
                for t in EXAMPLES[row["id"]]:
                    if not neutral[0, t]:
                        raise ValueError("saved example no longer neutral")
                    examples[f"{row['id']}:{t}"] = (old[0, t, 6:9].tolist(), values[indices.index(t)])
        end = unpack_frames([b[-1]["packed"] for b in branches], "cpu")
        army, old = features(end, table)
        item, n = tokens(end, cap.repeat_interleave(3, 0), tribes.repeat_interleave(3, 0),
                         turn.repeat_interleave(3), old, probe)
        armies.append(army)
        sites.append(old)
        descriptors.append(item)
        counts.extend(n.tolist())
    extra = {"turn": torch.cat(turns), "army": torch.cat(armies), "sites": torch.cat(sites)}
    legacy, standard = prepare_features(extra, probe, None if norm is None else norm[0])
    rows, scale = normalize(torch.cat(descriptors), None if norm is None else norm[1])
    grouped = torch.nn.utils.rnn.pad_sequence(rows.split(counts), batch_first=True)
    result = {arm: augment(data, ref, legacy, arm) for arm in ARMS if arm not in RICH}
    base = result["army"].replies
    rich = replace(data, replies=torch.cat((base, grouped.reshape(*base.shape[:-1], -1)), -1))
    result.update(dict.fromkeys(RICH, rich))
    if not rich.replies.isfinite().all():
        raise ValueError("invalid settlement inputs")
    return result, (standard, scale), examples


@torch.no_grad()
def inspect_examples(examples, scale, models):
    if len(examples) != 4:
        raise ValueError("expected two documented pairs")
    report = {}
    for key, (prior, row) in examples.items():
        fields = dict(zip(FIELDS, row[len(META):].tolist()))
        x, _ = normalize(row[None], scale)
        value = torch.stack([m.values(x)[0] for m in models])
        report[key] = {"old": prior, "forest": fields["forest"],
                       "capital_distance": round(1 / fields["capital_access"] - 1),
                       "relative_scores_by_fit": value.tolist()}
    for case, tiles in EXAMPLES.items():
        a, b = [report[f"{case}:{t}"] for t in tiles]
        if a["old"] != b["old"] or (a["forest"], a["capital_distance"]) == (b["forest"], b["capital_distance"]):
            raise ValueError("saved tie did not separate")
    return report


@torch.no_grad()
def measure(models, data, batches, output):
    outcomes = data.outcomes[:, 0]
    decisive = outcomes.amax(1) != outcomes.amin(1)
    live = decisive & data.live[:, 0].all(1)
    costs, picks, scores = {}, {}, {}
    for arm, variants in models.items():
        scores[arm] = torch.stack([model(batches[arm].replies)[:, 0, :, 0] for model in variants])
        costs[arm] = torch.stack([regret(row, outcomes) for row in scores[arm]])
        picks[arm] = scores[arm].argmax(-1)
    torch.save({"ids": data.ids, "seeds": data.seeds, "outcomes": outcomes, "live": data.live,
                "scores": scores, "picks": picks, "costs": costs}, output / "paired.pt")
    results = {"starts": len(data.ids), "maps": len(set(data.seeds)), "decisive": int(decisive.sum()),
               "live_decisive": int(live.sum()), "arms": {}, "two_sided_minus": {}}
    for arm, cost in costs.items():
        results["arms"][arm] = {"regret": float(cost.mean()), "per_run": cost.mean(1).tolist(),
                                "live_decisive_regret": float(cost[:, live].mean()),
                                "optimal_decisive": float((cost[:, decisive] == 0).float().mean())}
        if arm == "two_sided":
            continue
        diff = costs["two_sided"] - cost
        results["two_sided_minus"][arm] = {
            "delta": float(diff.mean()), "interval": paired_interval(list(zip(data.seeds, diff.mean(0).tolist(), strict=True))),
            "live_decisive_delta": float(diff[:, live].mean()), "choices": diff.numel(),
            "different": int((picks["two_sided"] != picks[arm]).sum()),
            "better": int((diff < 0).sum()), "worse": int((diff > 0).sum())}
    return results


def signal_masks(neutral, held, ours, theirs, outcomes, live):
    """Count a slate once if any pair of differently labeled goals shows the contrast."""
    a, b = torch.triu_indices(3, 3, 1)
    distinct = outcomes[:, a] != outcomes[:, b]
    both_live = distinct & live[:, a] & live[:, b]
    changes = ours[:, a] ^ ours[:, b]
    transfer = (ours[:, a] & theirs[:, b]) | (ours[:, b] & theirs[:, a])
    equal_count = ours[:, a].sum(-1) == ours[:, b].sum(-1)
    swap = (ours[:, a] & changes & neutral[:, None]).any(-1) & (ours[:, b] & changes & neutral[:, None]).any(-1)
    return {
        "decisive": distinct.any(-1), "decisive_live_pair": both_live.any(-1),
        "decisive_all_live": distinct.any(-1) & live.all(-1),
        "multiple_neutrals_at_start": neutral.sum(-1) >= 2,
        "different_holdings": (both_live & changes.any(-1)).any(-1),
        "same_count_different_holdings": (both_live & equal_count & changes.any(-1)).any(-1),
        "different_retention": (both_live & (changes & held[:, None]).any(-1)).any(-1),
        "different_claim_of_known_neutral": (both_live & (changes & neutral[:, None]).any(-1)).any(-1),
        "opposite_control_of_known_neutral": (both_live & (transfer & neutral[:, None]).any(-1)).any(-1),
        "different_known_neutrals_any_result": swap.any(-1),
        "different_known_neutrals_decisive": (distinct & swap).any(-1),
        "different_known_neutrals": (both_live & swap).any(-1),
    }


def diagnose(args):
    """Inspect the available comparisons after locking the training experiment."""
    manifest, original, valid, _ = development(args)
    test = combine(*(fresh_split(args.cycles, n, "test", manifest) for n in (1, 2)))
    decisions = torch.load(args.output / "paired.pt", map_location="cpu", weights_only=True)
    if decisions["ids"] != test.ids or not torch.equal(decisions["outcomes"], test.outcomes[:, 0]):
        raise ValueError("locked decisions do not match the panel")
    reports = {}
    for split, data in (("train", original.data), ("validation", valid), ("test", test)):
        paths = ([(args.cycles / f"cycle_{n}/test", "test") for n in (1, 2)]
                 if split == "test" else [(args.original, split)])
        rows_by_shard = []
        for rows, branches in shards(paths, data, manifest):
            s, _, cities, neutral = regions(unpack_frames([row["packed"] for row in rows], "cpu"))
            e, _, end, _ = regions(unpack_frames([b[-1]["packed"] for b in branches], "cpu"))
            rows_by_shard.append((neutral, cities & (s[:, 31] > 0),
                                  (end & (e[:, 31] > 0)).reshape(len(rows), 3, -1),
                                  (end & (e[:, 31] < 0)).reshape(len(rows), 3, -1)))
        neutral, held, ours, theirs = (torch.cat(x) for x in zip(*rows_by_shard, strict=True))
        masks = signal_masks(neutral, held, ours, theirs, data.outcomes[:, 0], data.live[:, 0])
        reports[split] = {"starts": len(data.ids), **{k: int(v.sum()) for k, v in masks.items()}}
        if split == "test":
            costs = decisions["costs"]
            changes = costs["two_sided"] - costs["control"]
            reports["test_changes"] = {k: {"better": int((changes[:, v] < 0).sum()),
                                           "worse": int((changes[:, v] > 0).sum())} for k, v in masks.items()}
            before, after = [ours[torch.arange(len(data.ids)), decisions["picks"][key]]
                             for key in ("control", "two_sided")]
            same = (before == after).all(-1)
            reports["same_picked_holdings"] = {"better": int((changes[same] < 0).sum()),
                                               "worse": int((changes[same] > 0).sum())}
    log_json(args.output / "signal.json", reports)
    print(reports)


def run(args):
    started = time.monotonic()
    manifest, original, valid, auxiliary = development(args)
    if read_json(args.previous / "probe.json")["ids"] != [original.data.ids, valid.ids, auxiliary.ids]:
        raise ValueError("city-loss probe corpus changed")
    identity = checkpoint_identity(args.previous / "development.pt")
    saved = read_checkpoint(identity)
    train, norm, examples = inputs(original.data, [(args.original, "train")], manifest, original.ref, saved)
    validation, _, _ = inputs(valid, [(args.original, "validation")], manifest, original.ref, saved, norm)
    if not torch.equal(train["control"].replies, train["two_sided"].replies[..., :len(NAMES)]):
        raise ValueError("base features changed")
    args.output.mkdir(parents=True, exist_ok=False)
    fits, models = {}, {}
    for arm in ARMS:
        fits[arm], models[arm] = [], []
        for seed in SEEDS:
            model, step, history = train_critic(train[arm], validation[arm], replace(original.ref, scale=1.),
                                               STEPS, seed=seed, model_factory=lambda: model_for(arm))
            path = args.output / f"{arm}_{seed}.pt"
            torch.save({"arm": arm, "model": model.state_dict(), "step": step, "seed": seed,
                        "norm": norm, "scale": original.ref.scale, "table": saved["table"],
                        "probe": saved["probes"]["supported"]}, path)
            best = next(row["validation"] for row in history if row["update"] == step)
            fits[arm].append({"seed": seed, "step": step, "validation": best, "history": history,
                              "checkpoint": checkpoint_identity(path)})
            loaded = model_for(arm)
            loaded.load_state_dict(read_checkpoint(fits[arm][-1]["checkpoint"])["model"])
            loaded.requires_grad_(False).eval()
            torch.testing.assert_close(loaded(validation[arm].replies), model(validation[arm].replies))
            models[arm].append(loaded)
        print(arm, [(row["step"], row["validation"]["regret"]) for row in fits[arm]], flush=True)
    control = read_json(args.previous / "locked_validation.json")
    for arm in ("control", "army", "hybrid"):
        for old, new in zip(control["fits"][arm], fits[arm], strict=True):
            if old["step"] != new["step"] or old["validation"]["regret"] != new["validation"]["regret"]:
                raise ValueError(f"{arm} no longer matches the historical validation fit")
    lock = {"primary": "two_sided", "previous": identity, "fits": fits, "steps": STEPS,
            "selection": min(ARMS, key=lambda a: tuple(mean(f["validation"][k] for f in fits[a])
                                                        for k in ("regret", "expected_regret"))),
            "base": NAMES, "context": ("decision_turn", *ARMY), "site": FIELDS, "metadata": META,
            "pool": POOLS, "examples": inspect_examples(examples, norm[1], models["two_sided"]),
            "train": len(original.data.ids), "validation": len(valid.ids),
            "development_seconds": time.monotonic() - started}
    log_json(args.output / "locked_validation.json", lock)
    test = combine(*(fresh_split(args.cycles, n, "test", manifest) for n in (1, 2)))
    if set(test.seeds) & set(auxiliary.seeds + original.data.seeds + valid.seeds) or len(test.ids) != len(set(test.ids)):
        raise ValueError("test maps overlap development or duplicate test starts")
    paths = [(args.cycles / f"cycle_{n}/test", "test") for n in (1, 2)]
    batches, _, _ = inputs(test, paths, manifest, original.ref, saved, norm)
    results = measure(models, test, batches, args.output)
    results.update(archived_test=True, selected=lock["selection"], seconds=time.monotonic() - started)
    log_json(args.output / "report.json", results)
    print(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true", help="count settlement contrasts on a completed run")
    for name in ("original", "cycles", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    torch.set_num_threads(4)
    if args.diagnose:
        diagnose(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
