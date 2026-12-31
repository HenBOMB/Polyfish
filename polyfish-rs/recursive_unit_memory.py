"""Test whether retaining predicted unit records helps, with no change to latent dynamics."""

import json

import numpy as np
import torch

from recursive_audit import ci
from recursive_data import OUT, collect, load
from recursive_eval import initial, next_step
from recursive_model import Dataset, System
from world_pilot_units import BOARD, OWNER_FIELD, UNIT_FIELD, eligible_attacks

MODES = ("baseline", "combat", "untouched", "move")
FRESH = OUT / "unit_memory"


def records(obs):
    return obs.categories[UNIT_FIELD], obs.categories[OWNER_FIELD], obs.hp


def carry(before, after, code, touched, combat, mode):
    if callable(mode):
        return mode(before, after, code)
    if mode == "baseline":
        return
    keep = combat if mode == "combat" else ~touched
    for old, new in zip(records(before), records(after)):
        new[keep] = old[keep]
    if mode != "move":
        return
    action, src, dst = code[:, :3].unbind(1)
    rows = torch.where((action == 2) & (src >= 0) & (src < BOARD) & (dst >= 0) & (dst < BOARD))[0]
    kind, owner, _ = records(before)
    own = (kind.flatten(1)[rows, src[rows]] != 0) & (owner.flatten(1)[rows, src[rows]] == 1)
    empty = kind.flatten(1)[rows, dst[rows]] == 0
    rows = rows[own & empty]
    for old, new in zip(records(before), records(after)):
        new[rows, src[rows] // 11, src[rows] % 11] = 0
        new[rows, dst[rows] // 11, dst[rows] % 11] = old[rows, src[rows] // 11, src[rows] % 11]


@torch.no_grad()
def run(system, data, depth, mode):
    roots = data.start_indices
    state = initial(data, roots)
    combat = torch.zeros_like(state[2].hp, dtype=torch.bool)
    forgotten = torch.zeros_like(combat)
    clean = torch.ones(len(roots), dtype=torch.bool)
    for i in range(depth):
        before = state[2]
        code = data.by_frame[roots + i]
        hit = eligible_attacks(before, code)
        touched = (code[:, 1:3, None] == torch.arange(BOARD)).any(1).view_as(combat)
        combat &= ~touched
        state = next_step(system, state, code)
        pred = state[2]
        carry(before, pred, code, touched, combat, mode)
        combat |= touched & hit[:, None, None]

        # Only the scoring block can access the future observation.
        want = data.obs.at(roots + i + 1)
        known = want.flags[:, 3] > 0.5
        mismatches = [(a != b) & known for a, b in zip(pred.categories, want.categories)]
        wrong = mismatches[UNIT_FIELD] | mismatches[OWNER_FIELD]
        exact = ~wrong.flatten(1).any(1)
        clean &= exact
        forgotten[touched] = (combat & ~wrong)[touched]

    road = ((pred.flags[:, 0] > 0.5) != (want.flags[:, 0] > 0.5)) & known
    layout = ~torch.stack([road, *mismatches]).any(0).flatten(1).any(1)
    occupied = known & (want.categories[UNIT_FIELD] != 0)
    return exact.numpy(), {
        "unit_exact": int(exact.sum()),
        "prefix_exact": int(clean.sum()),
        "layout_exact": int(layout.sum()),
        "hp_mae": float((pred.hp - want.hp).abs()[occupied].mean()),
        "misses_only_at_previously_correct_combat_tiles": int(
            (~exact & ~(wrong & ~forgotten).flatten(1).any(1)).sum()
        ),
    }, state[:2]


def compare(system, folder, split, depth):
    paths = [p for p in load(split, folder) if len(p[5]) >= depth]
    seeds = np.array([p[0] for p in paths])
    data = Dataset(system, [(*p[:4], p[4][:depth + 1], p[5][:depth], p[6][:depth + 1]) for p in paths])
    summary = {"maps": len(np.unique(seeds)), "n": len(paths)}
    for mode in MODES:
        exact, scores, latents = run(system, data, depth, mode)
        if mode == "baseline":
            baseline, reference = exact, latents
            if split == "test" and folder != FRESH:
                with np.load(folder / f"combined2_{depth}.npz") as prior:
                    order = np.argsort(prior["path"])
                    np.testing.assert_array_equal(seeds, prior["seed"][order])
                    np.testing.assert_array_equal(exact, prior["unit"][order])
                    np.testing.assert_array_equal(scores["layout_exact"], prior["layout"].sum())
                    np.testing.assert_allclose(scores["hp_mae"], prior["hp_total"].sum() / prior["hp_n"].sum(), atol=1e-6)
        else:
            assert all(torch.equal(x, y) for x, y in zip(reference, latents))
            scores["fixed"] = int((~baseline & exact).sum())
            scores["lost"] = int((baseline & ~exact).sum())
            scores["delta_and_ci"] = ci(exact.astype(int) - baseline, seeds)
        scores["unit_and_ci"] = ci(exact, seeds)
        summary[mode] = scores
        print(folder.name, split, depth, len(paths), mode, scores, flush=True)
    return summary


if __name__ == "__main__":
    torch.set_num_threads(4)
    if not (FRESH / "split.json").exists():
        collect(FRESH, {"test": 96}, 97881000)
    fresh = set(json.loads((FRESH / "split.json").read_text())["test"])
    for folder in (OUT, OUT / "confirmation"):
        for earlier in json.loads((folder / "split.json").read_text()).values():
            assert fresh.isdisjoint(earlier)
    system = System("cpu").fitted("combined2")
    results = {"validation": compare(system, OUT, "validation", 5)}
    for folder in (OUT, OUT / "confirmation", FRESH):
        results[folder.name] = {d: compare(system, folder, "test", d) for d in (5, 10)}
    (FRESH / "results.json").write_text(json.dumps(results, indent=2))
