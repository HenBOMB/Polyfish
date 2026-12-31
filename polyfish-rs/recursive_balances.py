"""Fit observable technology and economy changes on self-play action codes."""

import json
from collections import Counter, defaultdict

import numpy as np
import torch

from recursive_hour import paths_for
from recursive_hour_data import RUN, load
from recursive_local import Local, view
from world_pilot_graph import OBS, TECH_BEGIN


def balances(frame):
    return tuple(np.rint(frame[1] * [30.,20.,10.,20.]).astype(int))


def fit(names):
    costs, techs = defaultdict(Counter), defaultdict(Counter)
    examples = 0
    for name in names:
        for path in paths_for(name):
            for i, (a, _, _, option) in enumerate(path[5]):
                before, after = path[4][i:i+2]
                u, v = balances(before), balances(after)
                key = (a, option)
                delta = (int(v[0]-u[0]), int(v[1]-u[1]))
                costs[key][delta] += 1
                costs[key + (int(u[2]),)][delta] += 1
                change = np.where(before[0][TECH_BEGIN:OBS-1] != after[0][TECH_BEGIN:OBS-1])[0]
                techs[key][tuple(int(x) for x in change)] += 1
                examples += 1
    changes = {key: counts.most_common(1)[0][0] for key, counts in costs.items()}
    toggles = {key: counts.most_common(1)[0][0] for key, counts in techs.items()}
    params = {"sources": names, "n": examples,
              "balances": [[*k,*v] for k,v in changes.items()],
              "toggle": [[*k,*v] for k,v in toggles.items() if v]}
    (RUN / "balances.json").write_text(json.dumps(params, indent=2))
    print("training actions",examples,"table entries",len(changes),"research options",len(params["toggle"]))
    return params


class Balances:
    def __init__(self, params):
        self.lookup = torch.zeros(12, 193, 122, 2)
        self.toggle = torch.zeros(12, 193, OBS-TECH_BEGIN-1, dtype=torch.bool)
        for row in sorted(params["balances"], key=len):
            action, option, *rest = row
            if len(rest) == 2:
                self.lookup[action, option, :] = torch.tensor(rest)
            else:
                self.lookup[action, option, rest[0]] = torch.tensor(rest[1:])
        for action, option, *changed in params["toggle"]:
            self.toggle[action, option, changed] = True
        self.production = {tuple(key): value for *key, value in params.get("income", [])}
        self.research = {(arg, n): (bit, lo, hi) for arg, n, bit, lo, hi in params.get("research", [])}

    def refine(self, delta, tech, code, board, count):
        rows = torch.arange(len(board))
        def site(tile):
            x = board[rows, tile.clamp(0,120)]
            level = (10 * x[:, 22]).round().long()
            key = ((level * 2 + x[:, 20].long()) * 3 + x[:, 4].long()) * 3 + x[:, 3].long()
            return torch.where((level > 0) & (tile < 121), key, 0)
        src, dst = (site(tile).tolist() for tile in code[:, 1:3].unbind(1))
        for i, (a, _, _, opt) in enumerate(code.tolist()):
            key = (a, opt, src[i], dst[i])
            if key in self.production:
                delta[i, 1] = self.production[key]
            if a == 8:
                split = self.research.get((opt, int(count[i])))
                if split:
                    bit, lo, hi = split
                    delta[i, 0] = hi if tech[i, bit] else lo

    def advance(self, economy, tech, code, board):
        action, option = code[:, 0], code[:, 3]
        count = (economy[:, 2] * 10).round().long().clamp(0, 121)
        delta = self.lookup[action, option, count]
        if self.production:
            self.refine(delta, tech, code, board, count)
        new = economy.clone()
        new[:, :2] = (economy[:, :2] + delta / torch.tensor([30.,20.])).clamp_min(0.)
        new[:, 2] = (board[:, :, 4] == 1).sum(1) / 10
        new[:, 3] = (board[:, :, 3] == 1).sum(1) / 20
        return new, tech.bool() ^ self.toggle[action, option]


def evaluate(params, folder, d):
    paths = [p for p in load("validation", folder) if len(p[5]) >= d]
    s = Local.restore(RUN / "battle1.pt")
    model = Balances(params)
    board = view([p[4][0] for p in paths])
    def at(i):
        return (torch.tensor(np.stack([p[4][i][1] for p in paths])),
                torch.tensor(np.stack([p[4][i][0][TECH_BEGIN:OBS-1] for p in paths])).bool())
    base, tech = at(0)
    for i in range(d):
        codes = torch.tensor([p[5][i] for p in paths])
        board = s(board, codes)
        base, tech = model.advance(base, tech, codes, board)
    truth, target = at(d)
    error = ((base-truth).abs() * torch.tensor([30.,20.,10.,20.]))
    print(folder.name,d,len(paths),"MAE",error.mean(0).tolist(),"exact",(error < .01).float().mean(0).tolist(),
          "tech",float((tech == target).all(1).float().mean()))


if __name__ == "__main__":
    from recursive_data import OUT
    torch.set_num_threads(4)
    params = fit(["base", "train0", "train1", "train2", "train3", "train4", "train5"])
    for directory in [OUT, RUN / "validation"]:
        for depth in (5,10):
            evaluate(params, directory, depth)
