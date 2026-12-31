"""Cross-map validation of the saved predictor and the online vs cached memory path."""

import sys

import torch

from recursive_data import load
from recursive_feedback import Feedback, advance_all, construct, encode, training_data, unroll
from recursive_hour import behavior, heldout, system
from recursive_hour_data import RUN
from recursive_local import Local, view
from recursive_local_fit import metrics, panel
from world_pilot_fast_experiment import decoded, predict


@torch.no_grad()
def verify(local, trained=None):
    torch.manual_seed(29)
    s = system()
    s.feedback = Feedback().eval()
    s.local = Local.restore(RUN / f"{local}.pt")
    if trained:
        s = construct("cpu", trained, local, True)
    paths = [p for p in load("validation") if len(p[5]) >= 10][:60]
    data = training_data(s, paths)
    roots = data.start_indices[data.windows[10]]
    ids = torch.tensor(roots)[None] + torch.arange(11)[:, None]
    h, z = data.h[roots], data.z[roots]
    initial = data.obs.at(roots)
    amounts = (initial.economy, initial.tech)
    memory = view([data.frames[i] for i in roots])
    cached_h, cached_z = unroll(s, data, ids)
    for i in range(10):
        code = data.by_frame[roots+i]
        same_h, same_z = predict(s.model, s.routes, h, z, code)
        h, z, memory, amounts, raw, observed = advance_all(s, h, z, code, memory, initial, amounts)
        if not trained:
            torch.testing.assert_close(h, same_h)
            torch.testing.assert_close(z, same_z)
        else:
            torch.testing.assert_close(data.balances[roots+i+1], torch.cat(amounts, 1))
        torch.testing.assert_close(h, cached_h[i+1], atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(z, cached_z[i+1], atol=1e-5, rtol=1e-5)
        cached = decoded(s.model, s.read, cached_h[i+1], cached_z[i+1], s.stars)
        for a,b in zip(raw.categories, cached.categories):
            torch.testing.assert_close(a,b)
        torch.testing.assert_close(data.messages[roots+i+1], encode(memory))
    print("cached vs live rollout checked", trained, len(roots), flush=True)


@torch.no_grad()
def run(names):
    mirror = system()
    data = heldout(mirror, RUN / "validation")
    for name in names:
        if name.startswith("battle"):
            verify(name)
            model = Local.restore(RUN / f"{name}.pt")
            paths = load("validation", RUN / "validation")
            print(name, *(metrics(model, panel(paths,d)) for d in (5,10)), flush=True)
        else:
            print(name, behavior(system("cpu",name),data), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "verify":
        verify("battle1", sys.argv[2])
    else:
        run(sys.argv[1:])
