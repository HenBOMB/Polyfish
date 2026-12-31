"""Rebuild the bottom-up representation from replay observations."""

import json
import random
import time

import numpy as np
import torch

from recursive_data import OUT, load
from world_pilot_bottom_up import (
    ARM,
    Readout,
    decode_loss,
    encoder_metrics,
    reconstruction_report,
    save,
)
from world_pilot_graph_data import stack
from world_pilot_graph_input import make_model
from world_pilot_graph_train import binary_mask


def optimize(name, modules, loss, evaluate, steps, interval, lr=0.001, save_best=None, patience=3):
    params = [p for m in modules for p in m.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    start, best, last, losses = time.monotonic(), float("inf"), 0, []
    for i in range(steps + 1):
        if i:
            optimizer.zero_grad(set_to_none=True)
            value = loss()
            value.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            losses.append(value.detach())
        if i % interval and i != steps:
            continue
        with torch.no_grad():
            metrics = evaluate()
            train = float(torch.stack(losses).mean()) if losses else None
            if (train is not None and not np.isfinite(train)) or not np.isfinite(
                list(metrics.values())
            ).all():
                raise ValueError(f"{name} nonfinite")
            losses.clear()
            if metrics["score"] < best:
                best, last = metrics["score"], i
                if save_best:
                    save_best(i)
                else:
                    torch.save([m.state_dict() for m in modules], OUT / f"{name}.pt")
            row = dict(step=i, train=train, best=last, elapsed=round(time.monotonic() - start, 1), **metrics)
            print(name, row, flush=True)
            with (OUT / f"{name}.jsonl").open("a") as out:
                print(json.dumps(row), file=out)
            if i - last >= interval * patience:
                break
    if not save_best:
        for module, weights in zip(
            modules, torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True), strict=True
        ):
            module.load_state_dict(weights)


def represent():
    train = [frame for path in load("train") for frame in path[4]]
    val = random.Random(427).sample([frame for path in load("validation") for frame in path[4]], 512)
    m, r = make_model(ARM, "own").to("mps"), Readout().to("mps")
    mask = binary_mask("mps")
    rng = random.Random(330)

    def forward(data):
        t = stack(data, "mps")
        h, z, _ = m.encode_packed(t[0])
        return decode_loss(m, r, h, z, t, mask), (h, z, t)

    def validate():
        counts, losses = {}, []
        for i in range(0, len(val), 64):
            value, args = forward(val[i : i + 64])
            losses.append(value)
            for k, v in encoder_metrics(m, r, *args).items():
                counts[k] = counts.get(k, 0) + v
        rep = reconstruction_report(counts)["metrics"]
        loss = float(torch.stack(losses).mean())
        return dict(
            score=loss,
            val=loss,
            **{
                k: float(rep[k])
                for k in (
                    "exact_unit_layout",
                    "unit_type",
                    "hp_fraction_mae",
                    "stars_mae",
                    "terrain_accuracy",
                    "city_recall",
                )
            },
        )

    optimize(
        "reconstruct",
        [m, r],
        lambda: forward(rng.choices(train, k=64))[0],
        validate,
        2400,
        300,
        save_best=lambda step: save(OUT / "representation.pt", m, r, "reconstruction", step),
    )


if __name__ == "__main__":
    torch.manual_seed(127)
    represent()
