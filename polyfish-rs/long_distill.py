"""Fit only the compact actor's policy row to verified long-search preferences."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from goal_executor import OUT
from goal_executor_train import Actor, export
from long_continuation_targets import digest, require


def load(path, actor):
    groups = []
    with path.open() as f, torch.no_grad():
        for raw in f:
            row = json.loads(raw)
            target = row["targets"]["policy"]
            if target is None:
                continue
            indices = target["indices"]
            x = torch.tensor(
                [row["input"]["features"][i] for i in indices], dtype=torch.float32
            )
            op = torch.tensor(
                [row["input"]["legal"][i][3] for i in indices], dtype=torch.long
            )
            hidden = F.relu(actor.first(x) + actor.code(op))
            groups.append(
                (
                    row["id"][0],
                    hidden,
                    torch.tensor(target["probabilities"]),
                    torch.tensor(target["scores"]),
                )
            )
    if not groups:
        raise ValueError(f"no eligible preferences in {path}")
    return groups


def evaluate(groups, weight, bias):
    by_map = defaultdict(list)
    with torch.no_grad():
        for seed, h, p, scores in groups:
            logits = h @ weight + bias
            loss = -(p * F.log_softmax(logits, dim=0)).sum().item()
            choice = logits.argmax().item()
            match = float(scores[choice] >= scores.max() - 1e-5)
            regret = (scores.max() - scores[choice]).item()
            by_map[seed].append((loss, match, regret))
    map_metrics = {
        str(seed): np.mean(rows, axis=0).tolist() for seed, rows in by_map.items()
    }
    mean = np.mean(list(map_metrics.values()), axis=0)
    return {
        "loss": float(mean[0]),
        "match": float(mean[1]),
        "regret": float(mean[2]),
        "maps": len(by_map),
        "groups": len(groups),
        "by_map": map_metrics,
    }


def fit(data_dir, output, epochs=20, lr=0.001, patience=4):
    torch.set_num_threads(2)
    torch.manual_seed(87431)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / n).exists() for n in ("actor.pt", "actor.f32", "metrics.jsonl")):
        raise ValueError("student output exists")
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    require(manifest["schema"] == 1, "unsupported dataset manifest")
    teacher = manifest["teacher"]
    require(
        teacher["usage_source"] == "long1"
        and teacher["usage_device"] == "mps"
        and teacher["config"]["burst"] == 1,
        "invalid teacher provenance",
    )
    require(
        teacher["model_sha256"]["actor.f32"] == digest(OUT / "actor.f32"),
        "actor provenance mismatch",
    )
    for name, seeds in (
        ("train", set(range(98701000, 98701072))),
        ("valid", set(range(98702000, 98702024))),
    ):
        split = manifest["splits"][name]
        require(
            set(split["seeds"]) == seeds
            and split["output_sha256"] == digest(data_dir / f"{name}.jsonl"),
            "dataset provenance mismatch",
        )
    source = torch.load(OUT / "actor.pt", map_location="cpu", weights_only=True)
    actor = Actor()
    actor.load_state_dict(source["model"])
    actor.requires_grad_(False)
    train, valid = (
        load(Path(data_dir) / f"{name}.jsonl", actor) for name in ("train", "valid")
    )
    weight = torch.nn.Parameter(actor.out.weight[0].detach().clone())
    bias = actor.out.bias[0].detach()
    opt = torch.optim.Adam([weight], lr=lr)
    best, best_epoch, best_weight = float("inf"), -1, None
    best_regret, regret_epoch = float("inf"), -1
    with (output / "metrics.jsonl").open("x") as log:
        for epoch in range(epochs + 1):
            if epoch:
                for batch in torch.randperm(len(train)).split(128):
                    loss = torch.stack(
                        [
                            -(
                                train[i][2]
                                * F.log_softmax(train[i][1] @ weight + bias, dim=0)
                            ).sum()
                            for i in batch.tolist()
                        ]
                    ).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            tr, va = evaluate(train, weight, bias), evaluate(valid, weight, bias)
            if va["regret"] < best_regret - 1e-5:
                best_regret, regret_epoch = va["regret"], epoch
            record = {
                "epoch": epoch,
                "train": tr,
                "valid": va,
                "best_validation_regret": best_regret,
                "best_regret_epoch": regret_epoch,
            }
            print(json.dumps(record), file=log, flush=True)
            print(epoch, va["loss"], va["match"], va["regret"], flush=True)
            if va["loss"] < best - 1e-5:
                best, best_epoch, best_weight = (
                    va["loss"],
                    epoch,
                    weight.detach().clone(),
                )
            if epoch - best_epoch >= patience or (
                epoch - regret_epoch >= 2 and va["regret"] > best_regret + 1e-5
            ):
                break
    with torch.no_grad():
        actor.out.weight[0].copy_(best_weight)
    torch.save(
        {
            "model": actor.state_dict(),
            "selection": {"epoch": best_epoch, "validation_loss": best},
        },
        output / "actor.pt",
    )
    export(actor, directory=output)
    original = np.fromfile(OUT / "actor.f32", dtype="<f4")
    student = np.fromfile(output / "actor.f32", dtype="<f4")
    if (
        original.shape != student.shape
        or not np.array_equal(original[:7744], student[:7744])
        or not np.array_equal(original[7776:], student[7776:])
    ):
        raise ValueError("export changed floats outside policy row")
    print(
        "selected",
        best_epoch,
        "changed policy floats",
        int(np.count_nonzero(original[7744:7776] != student[7744:7776])),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    fit(args.data, args.output, args.epochs)


if __name__ == "__main__":
    main()
