"""Condition fast latent dynamics on the model's own predicted spatial edits."""

import json
import torch
from torch import nn
from torch.nn import functional as F

from recursive_balances import Balances
from recursive_hour import apply, system, weights
from recursive_hour_data import RUN
from recursive_local import FIELDS, Local, decode, view
from recursive_model import Dataset
from world_pilot_fast_experiment import decoded, predict
from world_pilot_graph import TECHS


def encode(mem):
    def bits(i, n):
        value = mem[:, :, i].long()
        return (value.unsqueeze(2) >> torch.arange(n)) & 1

    def category(i, n):
        return F.one_hot(mem[:, :, i].long(), n).float()

    planes = torch.cat((category(0, 9), bits(1, 6), bits(2, 6), category(3, 3),
                        category(4, 3), category(5, 10), mem[:, :, 6:FIELDS]), 2)
    return planes.transpose(1, 2).reshape(len(mem), -1, 11, 11).contiguous()


class Feedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.before = nn.Conv2d(64 + 53 * 2 + 2, 64, 1)
        self.diffuse = nn.Sequential(nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(64, 64, 3, padding=1))
        self.output = nn.Sequential(nn.SiLU(), nn.Conv2d(64, 32, 3, padding=1))
        self.pool = nn.Sequential(nn.Linear(64 + 256 * 2, 192), nn.SiLU(), nn.Linear(192, 256))
        for layer in (self.output[-1], self.pool[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, s, h, z, action, previous, current):
        proposal, summary = predict(s.model, s.routes, h, z, action)
        source = s.model.tile_plane(action[:, 1])
        target = s.model.tile_plane(action[:, 2])
        inputs = torch.cat((h, proposal - h, current, current - previous, source, target), dim=1)
        x = self.before(inputs)
        y = x + self.diffuse(x)
        delta = self.output(y)
        context = torch.cat((y.mean((2, 3)), z, summary - z), dim=1)
        return proposal + delta, summary + .1 * self.pool(context)


class GlobalCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(512 + 2 * (TECHS + 4), 256), nn.SiLU(),
                                 nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, new, previous, current):
        return new + .1 * self.net(torch.cat((z, new-z, current, current-previous), 1))


def heads(s):
    return [s.read, s.model.board_decoder, s.model.tech_decoder]


def construct(dev, parent, local, global_update=False):
    saved = None if parent.startswith("expand") or parent in ("combined2", "extra", "control") else torch.load(
        RUN / f"{parent}.pt", map_location="cpu", weights_only=True)
    s = system(dev, parent if saved is None else "combined2")
    s.feedback = Feedback().to(dev)
    s.local = Local.restore(RUN / f"{local}.pt")
    if saved is not None:
        apply(s, saved["transition"])
        s.feedback.load_state_dict(saved["feedback"])
        s.local.load_state_dict(saved["local"])
        if "heads" in saved:
            for layer, tensors in zip(heads(s), saved["heads"], strict=True):
                layer.load_state_dict(tensors)
    if global_update or (saved and "finance" in saved):
        s.finance = GlobalCorrection().to(dev)
        if saved and "finance" in saved:
            s.finance.load_state_dict(saved["finance"])
            s.params = saved["balances"]
        else:
            s.params = json.loads((RUN / "balances.json").read_text())
        s.balances = Balances(s.params)
    return s


def checkpoint(s):
    state = {"transition": weights(s), "feedback": s.feedback.state_dict(), "local": s.local.state_dict()}
    state["heads"] = [layer.state_dict() for layer in heads(s)]
    if hasattr(s, "finance"):
        state.update(finance=s.finance.state_dict(), balances=s.params)
    return state


def roll(s, h, z, code, mem):
    new = s.local(mem, code)
    h, z = s.feedback(s, h, z, code, encode(mem), encode(new))
    return h, z, new


def observe(s, h, z, mem, root):
    raw = decoded(s.model, s.read, h, z, s.stars)
    raw.flags[:, 3] = root.flags[:, 3]
    return raw, decode(mem, raw)


def advance_all(s, h, z, code, mem, root, amounts):
    h, new_z, mem = roll(s, h, z, code, mem)
    if hasattr(s, "finance"):
        previous = torch.cat(amounts, 1)
        amounts = s.balances.advance(*amounts, code, mem)
        new_z = s.finance(z, new_z, previous, torch.cat(amounts, 1))
    raw, local = observe(s, h, new_z, mem, root)
    if hasattr(s, "finance"):
        local.economy, local.tech = amounts
    return h, new_z, mem, amounts, raw, local


def segments(paths):
    for p in paths:
        for i in range(0, len(p[5]), 10):
            yield (*p[:3], p[3]+i, p[4][i:i+11], p[5][i:i+10], p[6][i:i+11])


@torch.no_grad()
def cache_memory(s, data):
    ids = data.start_indices
    start = [data.frames[i] for i in ids]
    state = torch.cat([view(start[i:i+256]) for i in range(0, len(start), 256)])
    actions = data.by_frame.cpu()
    cache = torch.empty(len(data.frames), 53, 11, 11)
    cache[ids] = encode(state)
    if hasattr(s, "finance"):
        amounts = (data.obs.economy[ids].cpu(), data.obs.tech[ids].cpu())
        balances = torch.empty(len(data.frames), TECHS + 4)
        balances[ids] = torch.cat(amounts, 1)
    for depth in range(1, 11):
        n = len(data.windows[depth])
        if n == 0:
            break
        positions = ids[:n] + depth
        state = s.local(state[:n], actions[positions-1])
        cache[positions] = encode(state)
        if hasattr(s, "finance"):
            amounts = s.balances.advance(amounts[0][:n], amounts[1][:n], actions[positions-1], state)
            balances[positions] = torch.cat(amounts, 1)
    if hasattr(s, "finance"):
        data.balances = balances.to(s.dev)
    return cache.to(s.dev)


def training_data(s, paths):
    data = Dataset(s, sorted(segments(paths), key=lambda p: -len(p[5])))
    data.messages = cache_memory(s, data)
    return data


def sample(data, depth, n, rng):
    ids = rng.integers(len(data.windows[depth]), size=n)
    return data.start_indices[ids]


def unroll(s, data, indices):
    h, z = data.h[indices[0]], data.z[indices[0]]
    hs, zs = [h], [z]
    memory = data.messages[indices].float()
    if hasattr(s, "finance"):
        accounts = data.balances[indices]
    for t, code in enumerate(data.by_frame[indices[:-1]].unbind(0)):
        h, z = s.feedback(s, h, z, code, memory[t], memory[t+1])
        if hasattr(s, "finance"):
            z = s.finance(zs[-1], z, accounts[t], accounts[t+1])
        hs.append(h)
        zs.append(z)
    return torch.stack(hs), torch.stack(zs)
