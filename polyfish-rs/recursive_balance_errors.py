"""Audit economic prediction errors by action on held-out replay sequences."""

import json
from collections import Counter

import torch

from recursive_balances import Balances
from recursive_hour_data import RUN, load
from recursive_local import Local, view


@torch.no_grad()
def audit():
    model = Local.restore(RUN / "battle1.pt")
    bal = Balances(json.loads((RUN / "balances.json").read_text()))
    paths = [p for p in load("validation", RUN / "validation") if len(p[5]) >= 5]
    start = [p[4][0] for p in paths]
    mem = view(start)
    eco = torch.tensor([p[1].tolist() for p in start])
    tech = torch.zeros(len(paths), bal.toggle.shape[-1], dtype=torch.bool)
    errors = [Counter(), Counter()]
    correct = torch.ones(len(paths), 2, dtype=torch.bool)
    examples = []
    for i in range(5):
        code = torch.tensor([p[5][i] for p in paths])
        new = model(mem, code)
        updated, tech = bal.advance(eco, tech, code, new)
        actual = torch.tensor([p[4][i+1][1].tolist() for p in paths])
        incorrect = ((updated - actual)[:, :2].abs() * torch.tensor([30.,20.])) > .5
        for j in (0,1):
            for r in torch.where(incorrect[:,j] & correct[:,j])[0].tolist():
                a,src,dst,arg = code[r].tolist()
                delta = int(round(float((actual[r,j] - eco[r,j]) * (20 if j else 30))))
                errors[j][a,arg,delta] += 1
                if len(examples)<10 and j:
                    old = [(int(mem[r,k,4]),int(mem[r,k,3]),int(new[r,k,3]),
                            round(10*float(start[r][0][32*121+k])),round(10*float(start[r][0][33*121+k])))
                           for k in (src,dst) if k<121]
                    examples.append([a,arg,delta,old])
        correct &= ~incorrect
        mem, eco = new, updated
    for err in errors:
        print(err.most_common(24))
    print(examples)


if __name__ == "__main__":
    torch.set_num_threads(4)
    audit()
