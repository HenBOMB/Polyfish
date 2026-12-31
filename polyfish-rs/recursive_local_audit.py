"""Report first failures across complete five-step validation prefixes."""

from collections import Counter
import sys

import torch

from recursive_hour_data import RUN, load
from recursive_local import Local
from recursive_local_fit import panel


@torch.no_grad()
def audit(name, folder):
    s = Local.restore(RUN / f"{name}.pt")
    paths = load("validation", folder) if folder else load("validation")
    board, code, known, labels = panel(paths, 5)
    clean = torch.ones(len(board),dtype=torch.bool)
    errors = Counter()
    sites = Counter()
    health = Counter()
    for t, target in enumerate(labels):
        moves = code[:, t]
        after = s(board, moves)
        bad = ((after[:, :, 2:4] != target[:, :, 2:4]).any(2) & known).any(1)
        hp_error = ((after[:,:,7] - target[:,:,7]).abs() > .06) & known & (target[:,:,2]!=0)
        for i in torch.where(hp_error.any(1) & clean & ~bad)[0]:
            health[tuple(moves[i,[0,3]].tolist())]+=1
        for i in torch.where(clean & bad)[0].tolist():
            a, src, dst, arg = moves[i].tolist()
            errors[a, arg] += 1
            prev = tuple(int(board[i,j,2]) for j in (src,dst) if j<121)
            pred = tuple(int(after[i,j,2]) for j in (src,dst) if j<121)
            truth = tuple(int(target[i,j,2]) for j in (src,dst) if j<121)
            sites[a,prev,pred,truth] += 1
        board = after
        clean &= ~bad
    print(name,len(board),"misses",errors.most_common(10),"hp",health.most_common(8),"top",sites.most_common(8))


if __name__ == "__main__":
    torch.set_num_threads(4)
    for n in sys.argv[1:]:
        audit(n, None)
        audit(n, RUN / "validation")
