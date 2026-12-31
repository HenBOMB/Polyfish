"""Paired map resampling on actual winners of the complete forecast tier."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from long_fork_value import EPS, check_split, digest, dump, readout
from long_target_cache import ROOT, select
from long_target_fit import comparable, dataset, delta, require


def paired_ratio(amount, count, seeds):
    if not count.sum():
        return None
    ids, group = np.unique(seeds.numpy(), return_inverse=True)
    total = np.bincount(group, weights=amount.numpy())
    n = np.bincount(group, weights=count.numpy())
    draws = np.random.default_rng(2160).integers(len(ids), size=(10000, len(ids)))
    denom = n[draws].sum(1)
    bootstrap = total[draws].sum(1)[denom > 0] / denom[denom > 0]
    return {
        "mean": float(total.sum() / n.sum()),
        "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "maps": int((n > 0).sum()),
        "roots": int(count.sum()),
    }


def compare(view, before, after):
    changed = before != after
    old = view.old_reply[torch.stack([before, after], 1)].isfinite().all(1)
    valid = comparable(view, torch.stack([before, after], 1))
    gain = (
        (view.labels["reply"][after] - view.labels["reply"][before])
        .masked_fill(~valid, 0)
        .double()
    )
    same = (view.first[before] == view.first[after]).all(1)
    prefix = (view.prefix[before] != view.prefix[after]).any(dim=(1, 2))

    def turns(mask):
        return len(view.turns[mask].unique(dim=0))

    info = delta(view, before, after)
    info.update(
        roots=len(changed),
        turns=turns(changed),
        opening_turns=turns(changed & ~same),
        within_three=int(prefix.sum()),
        within_three_turns=turns(prefix),
        beyond_three_both=int((changed & valid & ~prefix).sum()),
        within_three_gain=paired_ratio(
            gain * prefix, valid & changed & prefix, view.seeds
        ),
        beyond_three_gain=paired_ratio(
            gain * ~prefix, valid & changed & ~prefix, view.seeds
        ),
        exact_turns=turns(changed & valid),
        all_comparable=int(valid.sum()),
        old_pair=int((changed & old).sum()),
        old_and_new=int((changed & old & valid).sum()),
        new_only=int((changed & ~old & valid).sum()),
        old_only=int((changed & old & ~valid).sum()),
        same_opening_both=int((changed & valid & same).sum()),
        opening_both=int((changed & valid & ~same).sum()),
        exact_opening_turns=turns(changed & valid & ~same),
        old_opening=int((changed & old & ~same).sum()),
        exact_same_opening_turns=turns(changed & valid & same),
        ties=int((valid & changed & (gain.abs() <= EPS)).sum()),
        old_and_new_gain=paired_ratio(
            gain * (old & changed), valid & changed & old, view.seeds
        ),
        new_only_gain=paired_ratio(
            gain * (~old & changed), valid & changed & ~old, view.seeds
        ),
        different_opening_gain=paired_ratio(
            gain * ~same, valid & changed & ~same, view.seeds
        ),
        on_comparable=paired_ratio(gain, valid, view.seeds),
        on_changes=paired_ratio(gain, valid & changed, view.seeds),
        same_opening_gain=paired_ratio(gain * same, valid & changed & same, view.seeds),
        before_pair_regret=paired_ratio(gain.clamp_min(0), valid, view.seeds),
        after_pair_regret=paired_ratio((-gain).clamp_min(0), valid, view.seeds),
    )
    return info


def report(splits, path, held=False):
    model, state = readout(path)
    panel = dataset(splits, state["scale"], fitting=False)
    if held:
        check_split(state, state["valid_maps"], panel.maps)
    base, c4, c2 = panel.selected.T
    chosen = panel.alias[panel.offset + select(panel, model)]
    by_name = {"base": base, "c4": c4, "c2": c2, "target": chosen}
    result = {
        "splits": splits,
        "maps": panel.maps,
        "source": str(path),
        "sha256": digest(path),
        "ranked": len(chosen),
        "novel": int((chosen[:, None] != panel.selected).all(1).sum()),
        "pairs": {
            a + "_" + b: compare(panel, by_name[a], by_name[b])
            for a, b in [
                ("base", "c4"),
                ("base", "c2"),
                ("base", "target"),
                ("c4", "target"),
            ]
        },
    }
    # Agreements make zero contribution to pair regret, but need a real handoff to enter the denominator.
    common = comparable(panel, torch.stack(list(by_name.values()), 1))
    result["common_disputes"] = int(
        (common & (panel.selected != chosen[:, None]).any(1)).sum()
    )
    truth = panel.labels["reply"]
    best = torch.stack([truth[i] for i in by_name.values()]).amax(0)
    result["common"] = {}
    for name, pick in by_name.items():
        gap = (best - truth[pick]).masked_fill(~common, 0).double()
        result["common"][name] = {
            "regret": paired_ratio(gap, common, panel.seeds),
            "hit": paired_ratio((gap <= EPS) * common, common, panel.seeds),
        }
    return result


def freeze(checkpoint):
    summary = json.loads((checkpoint.parent / "summary.json").read_bytes())
    digest_now = digest(checkpoint)
    require(digest_now == summary["sha256"], "changed model")
    require(summary["selected"]["epoch"] > 0, "unchanged parent")
    lock = {
        "sha256": digest_now,
        "file": str(checkpoint.resolve()),
        "epoch": summary["selected"]["epoch"],
        "summary": digest(checkpoint.parent / "summary.json"),
        "train": summary["train"],
        "valid": summary["valid"],
        "reserved": ["train19", "train20"],
        "criterion": "Mean change in visible strength after reply over all verified pairs including ties and agreements. Paired 95% resampling of maps.",
    }
    dump(ROOT / "frozen.json", lock)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--held", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.freeze:
        freeze(args.checkpoint)
        raise SystemExit(0)
    if args.held:
        lock = json.loads((ROOT / "frozen.json").read_bytes())
        require(lock["sha256"] == digest(args.checkpoint), "wrong frozen model")
    result = report(
        ["train19", "train20"] if args.held else ["valid"], args.checkpoint, args.held
    )
    dump(
        args.checkpoint.parent / ("held.json" if args.held else "assessment.json"),
        result,
    )
    for k, v in result["pairs"].items():
        print(k, v["changed"], v["both"], v["on_comparable"])
