"""Identify the support of observed edits before choosing a local transition."""

from collections import Counter

import torch

from recursive_hour import paths_for
from world_pilot_bottom_up import labels
from world_pilot_fast_experiment import ACTIONS
from world_pilot_graph import VISIBILITY
from world_pilot_graph_data import stack
from world_pilot_graph_train import board


def audit():
    paths = paths_for("train0")
    pairs = [(p[4][i], p[4][i+1], a) for p in paths for i, a in enumerate(p[5])]
    counts = {a: Counter() for a in ACTIONS}
    special = Counter()
    for i in range(0, len(pairs), 256):
        a,b,c = zip(*pairs[i:i+256])
        actions = torch.tensor(c)
        tiles = board(stack(a+b, "cpu")[0])
        f = torch.stack([*labels(tiles), tiles[:,10], tiles[:,26], tiles[:,45], tiles[:,46]], 1).flatten(2)
        old, new = f.chunk(2)
        known = tiles[:len(a),VISIBILITY].flatten(1) > .5
        diff = (old != new) & known[:,None]
        touched = (actions[:,1:3,None] == torch.arange(121)).any(1)
        for k, name in enumerate(ACTIONS):
            ids = actions[:,0] == k
            if not ids.any():
                continue
            d = diff[ids]
            counts[name]["n"] += int(ids.sum())
            for j, field in enumerate(("terrain","structure","kind","owner","city","resource","road","hp","vet","kills")):
                counts[name][field] += int(d[:,j].any(1).sum())
                count = int((d[:,j] & ~touched[ids]).any(1).sum())
                if count:
                    counts[name][f"remote_{field}"] += count
        rows = torch.where((actions[:,0] == 4) | (actions[:,0] == 5))[0]
        for j in rows.tolist():
            op, src, dst, arg = c[j]
            if src < 121:
                special[op, arg, int(old[j,2,src]), int(new[j,2,src]), round(float(new[j,7,src]),3)] += 1
    print({name: {k:n for k,n in counter.items() if n} for name,counter in counts.items() if counter})
    print(special.most_common(24))


if __name__ == "__main__":
    torch.set_num_threads(4)
    audit()
