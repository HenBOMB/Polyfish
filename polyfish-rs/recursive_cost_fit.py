"""Learn per-action cost splits and city production changes on unused training maps."""

import json
from collections import Counter, defaultdict

import numpy as np
import torch

from recursive_balances import balances, evaluate
from recursive_hour import paths_for
from recursive_hour_data import RUN, OUT
from world_pilot_graph import OBS, TECH_BEGIN


def site(before, after, tile):
    if tile >= 121:
        return 0
    level = int(round(10 * float(before[0][32*121+tile])))
    capital = int(before[0][34*121+tile])
    owner = int(after[0][31*121+tile]) % 3
    occupant = int(after[0][25*121+tile]) % 3
    return ((level * 2 + capital) * 3 + owner) * 3 + occupant if level else 0


def fit(names):
    production = defaultdict(Counter)
    changes = defaultdict(list)
    n = 0
    for name in names:
        for path in paths_for(name):
            for i, (a, src, dst, arg) in enumerate(path[5]):
                before, after = path[4][i:i+2]
                u, v = balances(before), balances(after)
                key = (a, arg, site(before, after, src), site(before, after, dst))
                production[key][int(v[1]-u[1])] += 1
                if a == 8:
                    changes[(arg, int(u[2]))].append((before[0][TECH_BEGIN:OBS-1].copy(), int(v[0]-u[0])))
                n += 1
    costs = []
    for key, data in changes.items():
        flags = np.stack([r[0] for r in data]).astype(bool)
        values = np.asarray([r[1] for r in data])
        base = max(Counter(values).values())
        choice, best = None, base
        for bit, mask in enumerate(flags.T):
            if min(mask.sum(), (~mask).sum()) < 4:
                continue
            l, r = [Counter(values[idx]).most_common(1)[0] for idx in (~mask,mask)]
            if l[1] + r[1] > best:
                best = l[1] + r[1]
                choice = [*key, bit, int(l[0]), int(r[0])]
        if best >= base + 3:
            costs.append(choice)
    income = [[*key,counts.most_common(1)[0][0]] for key,counts in production.items()
              if sum(counts.values()) >= 4]
    values = json.loads((RUN / "balances.json").read_text())
    values.update(income=income, research=costs, cost_sources=names, transitions=n)
    (RUN / "costs.json").write_text(json.dumps(values, indent=2))
    print("train",n,"income entries",len(income),"bank splits",len(costs), flush=True)
    return values


if __name__ == "__main__":
    torch.set_num_threads(4)
    params = fit([f"train{i}" for i in range(24,32)])
    for folder in (OUT, RUN/"validation"):
        for d in (5,10):
            evaluate(params, folder, d)
