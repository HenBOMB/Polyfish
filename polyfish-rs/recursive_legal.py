"""Can a frozen readout tell whether a candidate action is still available?"""

import torch
from torch import nn
from torch.nn import functional as F

from recursive_model import DEV, Dataset, System, load
from recursive_pretrain import optimize


class Legality(nn.Module):
    def __init__(self):
        super().__init__()
        self.option = nn.Embedding(193, 16)
        self.score = nn.Sequential(
            nn.Linear(32 * 2 + 256 + 12 + 16, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(self, h, z, queries):
        i, k, a, b, c = queries.unbind(1)
        spatial = h.flatten(2).transpose(1, 2)

        def local(tile):
            return spatial[i, tile.clamp_max(120)] * (tile != 121)[:, None]

        return self.score(
            torch.cat((local(a), local(b), z[i], F.one_hot(k, 12), self.option(c)), 1)
        ).flatten()


def questions(paths, offsets, device, depth=None):
    rows = []
    for p, start in zip(paths, offsets):
        root = set(p[6][0])
        for t in range(1, len(p[6])) if depth is None else [depth]:
            current = set(p[6][t])
            for code in sorted(current | root):
                if code[0] in range(1, 10):
                    rows.append((start + t if depth is None else start, *code, code in current))
    return torch.as_tensor(rows, device=device, dtype=torch.long).reshape(-1, 6)


def fit():
    torch.manual_seed(621)
    s = System()
    probe = Legality().to(DEV)

    def data(part):
        x = Dataset(s, load(part))
        return x.h, x.z, questions(x.paths, x.start_indices, DEV)

    tr, va = data("train"), data("validation")
    ids = torch.randperm(len(va[2]), device=DEV)[:12288]

    def objective(d, idx):
        query = d[2][idx]
        out = probe(d[0], d[1], query[:, :5])
        return F.binary_cross_entropy_with_logits(out, query[:, 5].float()), (
            (out > 0) == query[:, 5]
        ).float().mean()

    def evaluate():
        loss, acc = objective(va, ids)
        return {"score": float(loss), "val": float(loss), "accuracy": float(acc)}

    optimize(
        "legality",
        [probe],
        lambda: objective(tr, torch.randint(len(tr[2]), (1024,), device=DEV))[0],
        evaluate,
        1400,
        200,
    )


if __name__ == "__main__":
    fit()
