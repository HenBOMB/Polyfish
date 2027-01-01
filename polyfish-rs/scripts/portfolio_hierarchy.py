"""Five-turn goals and a goal-conditioned residual for whole-turn portfolios."""

import torch
from torch import nn

from evaluate_portfolio_commitments import FACT_SCALES, EndpointCritic, fact_vector
from run_portfolio_planner import make_slate
from train_portfolio_ranker import encode_panels, resolve_panels
from world_pilot_common import mlp
from world_pilot_portfolio_model import MAX_ORDERS, SAVE_FOR_TECH, TECHNOLOGY_COUNT
from world_pilot_portfolio_train import unpack_frames


HORIZON = 5
PROPOSALS = 3
LATENT_WIDTH = 192
KINDS = {"normal": 0, "expand": 1, "defend_capital": 2}


def goal_key(spec):
    return spec.get("strategy", "normal"), spec["target"], spec.get("paced", False)


def goal_catalog(row, incumbent=None):
    goals = [{"target": None, "keep": 0}, {"strategy": "expand", "target": None, "keep": HORIZON}]
    if any(order[0] == 3 and order[2] == row["commitment_capital"] for order in row["candidates"]):
        goals.append({"strategy": "defend_capital", "target": None, "keep": HORIZON})
    for option in row["commitments"][:2]:
        target = option["target"]
        goals.append({"target": target, "keep": HORIZON, "paced": True})
    if incumbent is not None and all(goal_key(g) != goal_key(incumbent) for g in goals):
        goals.append(incumbent)
    return goals


def choose_with_inertia(indices, logits, incumbent, margin):
    """Return proposal slots, preserving an incumbent on ties and small gains."""
    best = logits.argmax(dim=1)
    if incumbent is None:
        return best
    has_incumbent = incumbent >= 0
    matches = indices == incumbent.unsqueeze(1)
    if not (matches.any(dim=1) | ~has_incumbent).all():
        raise ValueError("the proposal shortlist omitted a live incumbent")
    keep = matches.long().argmax(dim=1)
    values = logits.sigmoid()
    best_value = values.gather(1, best.unsqueeze(1)).squeeze(1)
    keep_value = values.gather(1, keep.unsqueeze(1)).squeeze(1)
    # A logit/sigmoid round trip can put a tie just above the margin.
    switch = best_value > keep_value + margin + torch.finfo(values.dtype).eps
    return torch.where(has_incumbent & ~switch, keep, best)


def goal_tensor(groups):
    width = max(map(len, groups))
    codes = torch.zeros((len(groups), width, 3), dtype=torch.long)
    valid = torch.zeros((len(groups), width), dtype=torch.bool)
    for i, goals in enumerate(groups):
        for j, spec in enumerate(goals):
            strategy, target, paced = goal_key(spec)
            codes[i, j] = torch.tensor([3 if target is not None else KINDS[strategy],
                                        target or 0, int(paced)])
            valid[i, j] = True
    return codes, valid


def conditioning_order(row):
    index = row["commitment_order"]
    if index is not None:
        return index[0]
    strategy = row["commitment_spec"]["strategy"]
    if strategy == "expand":
        return next((i for i, order in enumerate(row["candidates"]) if order[0] in (0, 1, 2)), None)
    if strategy == "defend_capital":
        return next((i for i, order in enumerate(row["candidates"])
                     if order[0] == 3 and order[2] == row["commitment_capital"]), None)
    return None


def append_order(row, plan, index):
    orders = row["candidates"]
    kind, source, target = orders[index]
    kept = [j for j in plan if j != index]
    if kind == SAVE_FOR_TECH:
        kept = [j for j in kept if orders[j][0] != SAVE_FOR_TECH]
    else:
        kept = [j for j in kept if orders[j][0] == SAVE_FOR_TECH or
                (orders[j][1] != source and orders[j][2] != target)]
    return [*kept[:MAX_ORDERS - 1], index]


def conditional_slate(row):
    injected = row["commitment_order"]
    base = {**row, "candidates": row["candidates"][:-1]} if injected and injected[1] else row
    portfolios = make_slate(base)["portfolios"]
    forced = conditioning_order(row)
    if forced is not None:
        portfolios = [append_order(row, p, forced) for p in portfolios]
    seen = set()
    distinct = []
    for plan in portfolios:
        key = tuple(sorted(plan))
        if key not in seen:
            distinct.append(plan)
            seen.add(key)
    return {**row, "portfolios": distinct}


class Hierarchy(nn.Module):
    def __init__(self, base_width, portfolio_width=70):
        super().__init__()
        self.goal_kind = nn.Embedding(4, 16)
        self.goal_tech = nn.Embedding(TECHNOLOGY_COUNT, 24)
        self.pacing = nn.Embedding(2, 8)
        goal_width = 48
        self.proposal = mlp(base_width + goal_width, 128, 1)
        self.forecast = mlp(base_width + goal_width, 256, LATENT_WIDTH)
        self.value = mlp(LATENT_WIDTH, 64, 1)
        self.lower = mlp(base_width + portfolio_width + goal_width + LATENT_WIDTH + 1, 128, 1)
        self.endpoint_ranker = None
        nn.init.zeros_(self.lower[-1].weight)
        nn.init.zeros_(self.lower[-1].bias)

    def goals(self, code):
        kind, tech, paced = code.unbind(-1)
        return torch.cat((self.goal_kind(kind), self.goal_tech(tech), self.pacing(paced)), dim=-1)

    def context(self, state, code):
        embedding = self.goals(code)
        return torch.cat((state.unsqueeze(1).expand(-1, code.size(1), -1), embedding), dim=-1)

    def all_forecasts(self, state, code):
        features = self.context(state, code)
        return self.forecast(features).tanh(), self.proposal(features).squeeze(-1)

    def plan(self, state, code, valid, incumbent=None, spatial=None):
        if incumbent is None and not (valid.sum(dim=-1) >= PROPOSALS).all():
            raise ValueError("the high planner needs three valid strategies")
        proposals = self.proposal(self.context(state, code)).squeeze(-1)
        if incumbent is not None:
            retained = torch.arange(code.size(1), device=code.device) == incumbent.unsqueeze(1)
            if (retained & ~valid).any() or not (valid.sum(dim=-1) >= 2).all():
                raise ValueError("a live goal review needs valid proposals and incumbent")
            proposals = proposals.masked_fill(retained, torch.inf)
        indices = proposals.masked_fill(~valid, -torch.inf).topk(min(PROPOSALS, code.size(1)), dim=-1).indices
        chosen_codes = code.gather(1, indices.unsqueeze(-1).expand(-1, -1, code.size(-1)))
        context = self.context(state, chosen_codes)
        targets = self.forecast(context).tanh()
        if self.endpoint_ranker is None:
            scores = self.value(targets)
        else:
            scores = self.endpoint_ranker(context, spatial)
        scores = scores.squeeze(-1).masked_fill(~valid.gather(1, indices), -torch.inf)
        return indices, targets, scores

    def lower_scores(self, state, portfolios, prior, code, target, remaining):
        size = portfolios.size(1)
        context = torch.cat((state, self.goals(code), target, remaining.unsqueeze(-1)), dim=-1)
        features = torch.cat((portfolios, context.unsqueeze(1).expand(-1, size, -1)), dim=-1)
        return prior + self.lower(features).squeeze(-1)


@torch.no_grad()
def board_embeddings(model, frames):
    return torch.cat([model.core.encode_packed(unpack_frames(frames[i:i + 64], "cpu"))[1]
                      for i in range(0, len(frames), 64)])


@torch.no_grad()
def board_features(model, frames):
    features = [model.core.encode_packed(unpack_frames(frames[i:i + 64], "cpu"))[:2]
                for i in range(0, len(frames), 64)]
    return tuple(torch.cat(values) for values in zip(*features, strict=True))


class EndpointForecast(nn.Module):
    def __init__(self, context_width, use_map=False):
        super().__init__()
        self.map_projection = nn.Conv2d(32, 8, 1) if use_map else None
        self.transition = mlp(context_width + (8 * 121 if use_map else 0), 256, LATENT_WIDTH)

    def forward(self, context, spatial=None):
        if self.map_projection is not None:
            if spatial is None:
                raise ValueError("the spatial forecaster needs the current map features")
            tiles = self.map_projection(spatial).flatten(1)
            context = torch.cat((context, tiles[:, None, :].expand(-1, context.size(1), -1)), dim=-1)
        return self.transition(context).tanh()


class EndpointRanker(nn.Module):
    def __init__(self, context_width, use_map):
        super().__init__()
        self.forecast = EndpointForecast(context_width, use_map)
        self.value = mlp(LATENT_WIDTH, 64, 1)

    def forward(self, context, spatial):
        return self.value(self.forecast(context, spatial))


def load_hierarchy(payload, base_width):
    network = Hierarchy(base_width)
    network.load_state_dict(payload["state"])
    if "endpoint_ranker" in payload:
        ranker = payload["endpoint_ranker"]
        if ranker["version"] != 1:
            raise ValueError("unsupported endpoint ranker version")
        network.endpoint_ranker = EndpointRanker(network.forecast[0].in_features, ranker["use_map"])
        network.endpoint_ranker.forecast.load_state_dict(ranker["forecast"])
        network.endpoint_ranker.value.load_state_dict(ranker["critic"])
    return network.eval().requires_grad_(False)


@torch.no_grad()
def planner_board_inputs(network, model, frames):
    if network.endpoint_ranker is not None and network.endpoint_ranker.forecast.map_projection is not None:
        spatial, state = board_features(model, frames)
        return state, spatial
    return board_embeddings(model, frames), None


@torch.no_grad()
def portfolio_features(model, ranker, rows):
    state, kinds, local, active, valid = encode_panels(model, rows, resolve_panels(rows))
    portfolios = ranker.portfolio(kinds, local, active)
    prior, _ = ranker(state, kinds, local, active)
    return state, portfolios, prior, valid


def load_state_encoder(path):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if (payload["arm"], payload["horizon"], payload["embedding_width"]) != ("coarse", HORIZON, LATENT_WIDTH):
        raise ValueError("the hierarchy needs the frozen coarse five-exchange state encoder")
    critic = EndpointCritic(payload["input_width"], LATENT_WIDTH)
    critic.load_state_dict(payload["state"])
    return critic.encoder.eval().requires_grad_(False)


@torch.no_grad()
def encode_endpoint(encoder, states):
    return encoder(torch.tensor([fact_vector(row) for row in states], dtype=torch.float32))
