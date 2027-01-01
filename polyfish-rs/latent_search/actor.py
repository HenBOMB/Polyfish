"""Fit a small action scorer, successor features, and a terminal outcome readout."""

import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .executor import OUT, SPLITS, collect
from .predictor import CHECKPOINT

N = 48
H = 32
V = 12
SCALE = np.array([20, 15, 6, 12, 40, 150, 5, 8, 30, 100, 12, 121], np.float32)
STEP = np.array([5, 2, 1, 1, 4, 12, 1, 1, 4, 12, 1, 5], np.float32)


def records(path):
    data = np.fromfile(path, dtype="<f4")
    i = 0
    while i < len(data) - 2:
        n, choice, seat, _turn = data[i : i + 4].astype(int)
        assert n > 0 and 0 <= choice < n
        i += 4
        before = data[i : i + V]
        i += V
        actions = data[i : i + (N + 1) * n].reshape(n, N + 1)
        i += n * (N + 1)
        after = data[i : i + V]
        i += V
        yield actions, choice, before, after, data[-1] * (3 - 2 * seat)
    assert i == len(data) - 2 and data[-2] == 0


def load(split):
    base, n = SPLITS[split]
    rows = [row for i in range(base, base + n) for row in records(OUT / split / f"{i}.bin")]
    moves, choice, before, after, result = zip(*rows)
    length = np.array(list(map(len, moves)))
    flat = np.concatenate(moves)
    start = np.cumsum(length) - length
    all_idx = start + choice
    print(split, "positions", len(rows), "legal options", len(flat), "largest", length.max(), flush=True)
    return {
        "x": torch.from_numpy(flat[:, 1:].copy()),
        "op": torch.from_numpy(flat[:, 0].astype(np.int64)),
        "length": torch.tensor(length),
        "start": torch.tensor(start),
        "choice": torch.tensor(np.array(choice)),
        "kind": torch.from_numpy(flat[all_idx, 1:12].argmax(1)),
        "v": torch.from_numpy(np.stack(before) / SCALE),
        "delta": torch.from_numpy((np.stack(after) - np.stack(before)) / STEP),
        "outcome": torch.tensor(result, dtype=torch.float32) * 0.5 + 0.5,
    }


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(N, H)
        self.code = nn.Embedding(193, H)
        nn.init.zeros_(self.code.weight)
        self.out = nn.Linear(H, V + 1)
        self.value = nn.Linear(V, 1, bias=False)

    def forward(self, x, opt):
        return self.out(F.relu(self.first(x) + self.code(opt)))


def batches(data, shuffle, limit=384):
    order = torch.argsort(data["length"] + (torch.rand(len(data["length"])) * 4 if shuffle else 0))
    chunks = list(order.split(limit))
    for j in torch.randperm(len(chunks)).tolist() if shuffle else range(len(chunks)):
        ids = chunks[j]
        max_len = int(data["length"][ids].max())
        k = torch.arange(max_len)
        valid = k[None, :] < data["length"][ids, None]
        ix = (data["start"][ids, None] + k[None, :]).masked_fill(~valid, 0)
        yield ids, valid, ix


def epoch(model, data, optimizer=None):
    total = np.zeros(6)
    count = np.zeros(11)
    right = np.zeros(11)
    for ids, valid, ix in batches(data, optimizer is not None):
        out = model(data["x"][ix], data["op"][ix])
        logits = out[:, :, 0].masked_fill(~valid, -1e8)
        move = data["choice"][ids]
        truth = data["delta"][ids]
        delta = out[torch.arange(len(ids)), move, 1:]
        values = model.value(data["v"][ids]).flatten()
        ce = F.cross_entropy(logits, move)
        dynamics = F.smooth_l1_loss(delta, truth, beta=0.15)
        wl = F.binary_cross_entropy_with_logits(values, data["outcome"][ids])
        loss = ce + 4 * dynamics + wl
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        correct = logits.argmax(1) == move
        kind = data["kind"][ids]
        count += torch.bincount(kind, minlength=11).numpy()
        right += torch.bincount(kind[correct], minlength=11).numpy()
        total += len(ids) * np.array(
            [
                loss.item(),
                ce.item(),
                dynamics.item(),
                wl.item(),
                correct.float().mean().item(),
                (values.sign() == (data["outcome"][ids] - 0.5).sign()).float().mean().item(),
            ]
        )
    scores = dict(
        zip(("loss", "policy", "transition", "value", "match", "outcome"), (total / count.sum()).tolist())
    )
    scores["by_kind"] = [[int(a), int(b)] for a, b in zip(right, count)]
    return scores


def export(model, directory=OUT):
    layers = [
        model.first.weight,
        model.first.bias,
        model.code.weight,
        model.out.weight,
        model.out.bias,
        model.value.weight,
        torch.from_numpy(STEP / SCALE),
    ]
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    assert checkpoint["source"] == "long1"
    for i in (0, 2, 4, 6):
        for name in ("weight", "bias"):
            layers.append(checkpoint["local"][f"net.layers.{i}.{name}"])
    flat = torch.cat([v.detach().flatten().float() for v in layers]).numpy()
    assert np.isfinite(flat).all()
    flat.astype("<f4").tofile(directory / "actor.f32")
    print("exported floats", len(flat), "value", model.value.weight.detach().tolist(), flush=True)


def train():
    torch.set_num_threads(4)
    torch.manual_seed(654009)
    OUT.mkdir(parents=True, exist_ok=True)
    for filename in ("fit.jsonl", "actor.pt", "actor.f32"):
        if (OUT / filename).exists():
            raise FileExistsError(OUT / filename)
    for split in ("train", "valid"):
        collect(split)
    data, valid = load("train"), load("valid")
    model = Actor()
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    best = float("inf")
    saved = None
    with (OUT / "fit.jsonl").open("x") as log:
        for i in range(31):
            if i == 19:
                for group in opt.param_groups:
                    group["lr"] = 0.003
            fit = epoch(model, data, opt) if i else None
            with torch.no_grad():
                check = epoch(model, valid)
            row = {"epoch": i, "train": fit, "valid": check}
            print(json.dumps(row), file=log, flush=True)
            if i % 4 == 0:
                print(
                    i,
                    "loss/policy/transition/value/match/outcome",
                    *[round(x, 4) for x in list(check.values())[:6]],
                    flush=True,
                )
            if check["loss"] < best - 1.0e-4:
                best = check["loss"]
                saved = i
                torch.save({"model": model.state_dict(), "metrics": row}, OUT / "actor.pt")
            elif saved is None or i - saved >= 5:
                break
    if saved is None:
        raise ValueError("no finite validation checkpoint")
    chosen = torch.load(OUT / "actor.pt", weights_only=True)
    print("selected", chosen["metrics"]["epoch"], chosen["metrics"]["valid"], flush=True)
    model.load_state_dict(chosen["model"])
    export(model)


if __name__ == "__main__":
    train()
