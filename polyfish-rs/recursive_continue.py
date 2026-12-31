"""Resume the selected model or run the matched 400-update control."""

import argparse
import json

import numpy as np
import torch

from recursive_eval import DEPTHS, initial, next_step
from recursive_fit import objective, samples
from recursive_model import OUT, Dataset, System, load
from recursive_pretrain import optimize


@torch.no_grad()
def behavior(s, data):
    comparison = {}
    paths = data.windows[10]
    roots = data.start_indices[paths]
    state = initial(data, roots)
    for t in range(1, 11):
        state = next_step(s, state, data.by_frame[roots + t - 1])
        if t in DEPTHS:
            pred, truth = state[2], data.obs.at(roots + t)
            known = truth.flags[:, 3] > 0.5
            mismatch = (
                (pred.categories[2] != truth.categories[2]) | (pred.categories[3] != truth.categories[3])
            ) & known
            comparison[f"d{t}"] = float((~mismatch.flatten(1).any(1)).float().mean())
    return comparison


def run(control=False):
    torch.set_num_threads(4)
    torch.manual_seed(557)
    s = System().fitted("latent" if control else "combined")
    s.enable(s.fast)
    mirror = System("cpu").fitted()
    tr = Dataset(s, load("train"))
    paths = load("validation")
    va = Dataset(s, paths)
    check = Dataset(mirror, [p for p in paths if len(p[5]) >= 10])
    rng = np.random.default_rng(86401)
    validation = [(d, samples(va, d, 32, rng)) for d in (1, 3, 5, 10) for _ in range(2)]
    weight = json.loads((OUT / "anchors.json").read_text())["board_weight"]

    def score():
        for dst, src in zip(mirror.fast, s.fast, strict=True):
            dst.load_state_dict(src.state_dict())
        val = torch.stack([torch.stack(objective(s, va, rows, d, True)) for d, rows in validation]).mean(0)
        l, b = val.tolist()
        scores = behavior(mirror, check)
        mean = float(np.mean(list(scores.values())))
        return dict(
            score=1 - mean, val=l if control else l + weight * b, latent=l, board=b, unit_mean=mean, **scores
        )

    for cycle in (2, 3, 4):
        rng = np.random.default_rng(911 + cycle)

        def loss(rng=rng):
            d = int(rng.choice([1, 3, 5, 8, 10], p=[0.15, 0.2, 0.25, 0.2, 0.2]))
            starts = samples(tr, d, 32, rng)
            latent, board = objective(s, tr, starts, d, not control)
            return latent if control else latent + weight * board

        if control:

            def save_best(step):
                torch.save([m.state_dict() for m in s.fast], OUT / "latent2_best.pt")

            optimize("latent2", s.fast, loss, score, 400, 100, 0.00010, save_best=save_best, patience=4)
            torch.save([m.state_dict() for m in s.fast], OUT / "latent2.pt")
            return

        name = f"combined{cycle}"
        optimize(name, s.fast, loss, score, 400, 100, 0.00010, patience=2)
        log = [json.loads(row) for row in (OUT / f"{name}.jsonl").read_text().splitlines()]
        end = log[-1]
        if end["best"] < end["step"] or end["val"] > log[0]["val"]:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true")
    run(parser.parse_args().control)
