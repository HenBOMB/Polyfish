"""Coarse, observation-only targets for five-exchange goal forks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from distill_portfolio_value_gaps import gather
from evaluate_portfolio_commitments import endpoint
from export_portfolio_latents import goal_name
from portfolio_hierarchy import HORIZON, board_embeddings, goal_key, goal_tensor
from run_portfolio_planner import checkpoint_identity
from train_live_portfolio_critic import read_reply_rows, read_rows
from train_spatial_portfolio_endpoint import tile_labels
from world_pilot_graph import BOARD, MAP, NODE, NODES, OBS
from world_pilot_portfolio_model import SAVE_FOR_TECH
from world_pilot_portfolio_train import unpack_frames

DIRECTIONS = ("north", "east", "south", "west")
TECH = {"chivalry": 3, "roads": 4, "farming": 8, "forestry": 16, "mathematics": 17, "smithery": 24}
REGIONAL_STATS = ("reach", "explored", "controlled", "friendly_units")
FIELDS = {
    "regional": tuple(f"{region}_{stat}" for region in DIRECTIONS for stat in REGIONAL_STATS),
    "settlement": ("neutral_villages_near_capital", "newly_seen_villages_near_capital",
                   "confirmed_villages_captured_near_capital", "new_cities_held_near_capital"),
    "economy": ("stars", "income", "cities", "units"),
    "contact": ("visible_enemy_units", "near_contact_fraction"),
    "preparation": ("units_near_enemy_city", "positioned_near_unsieged_enemy_city", *TECH),
    "payoff": ("observed_enemy_city_siege", "confirmed_enemy_city_captures"),
    "capital": ("capital_owned", "capital_sieged"),
}
NAMES = tuple(name for group in FIELDS.values() for name in group)
BINARY = ("positioned_near_unsieged_enemy_city", *TECH, "observed_enemy_city_siege", "capital_owned", "capital_sieged")
TILE = torch.arange(BOARD)
X, Y = TILE % 11, TILE // 11
NEAR = (torch.maximum((X[:, None] - X).abs(), (Y[:, None] - Y).abs()) <= 2).float()
CAPTURE = 8


@dataclass(frozen=True)
class BoardFacts:
    known: torch.Tensor
    own_units: torch.Tensor
    enemy_units: torch.Tensor
    own_cities: torch.Tensor
    enemy_cities: torch.Tensor
    neutral: torch.Tensor
    control: torch.Tensor
    capital: torch.Tensor
    economy: torch.Tensor
    technology: torch.Tensor


@dataclass(frozen=True)
class Dataset:
    seeds: list[int]
    ids: list[str]
    contexts: torch.Tensor
    start: torch.Tensor
    opportunities: torch.Tensor
    orders: torch.Tensor
    goals: np.ndarray
    replies: torch.Tensor
    outcomes: torch.Tensor
    live: torch.Tensor
    current: torch.Tensor


def load_prepared_split(directory, split, manifest):
    part = manifest["splits"][split]
    path = Path(directory) / f"{split}.pt"
    if checkpoint_identity(path)["sha256"] != part["checkpoint"]["sha256"]:
        raise ValueError(f"{path}: prepared strategic targets changed")
    values = torch.load(path, weights_only=True, map_location="cpu")
    values["goals"] = np.asarray(values["goals"])
    data = Dataset(**values)
    if (len(data.seeds), len(set(data.seeds)), data.outcomes.numel()) != (
            part["roots"], part["maps"], part["goal_targets"]):
        raise ValueError(f"{path}: prepared target counts differ from the manifest")
    return data


def facts(frames):
    packed = unpack_frames(frames, "cpu")
    labels, known = tile_labels(packed)
    map_data = packed[:, :MAP].reshape(-1, 70, BOARD)
    graph = packed[:, OBS:OBS + NODES * NODE].reshape(-1, NODES, NODE)
    owner, city_owner = map_data[:, 12], map_data[:, 31]
    city = labels[:, 8] & known
    own, enemy = labels[:, 0] & known, labels[:, 1] & known
    own_city, enemy_city = city & (city_owner > 0), city & (city_owner < 0)
    neutral = labels[:, 9] & known & (owner == 0) & ~city
    economy = graph[:, 0, 4:8] * packed.new_tensor([30, 20, 10, 20])
    tech = (graph[:, :, 0] == 3) & (graph[:, :, 1] > 0) & (graph[:, :, 5] > 0.5)
    tech_ids = packed.new_tensor(tuple(TECH.values()))
    technology = ((graph[:, :, 3:4] == tech_ids) & tech[:, :, None]).any(1)
    return BoardFacts(known, own, enemy, own_city, enemy_city, neutral, (owner > 0) & known,
                      own_city & (map_data[:, 34] > 0.5), economy, technology)


def regions(capital):
    dx, dy = X - X[capital], Y - Y[capital]
    distance = torch.maximum(dx.abs(), dy.abs())
    horizontal = dx.abs() >= dy.abs()
    sector = torch.where(horizontal, torch.where(dx >= 0, 1, 3), torch.where(dy >= 0, 2, 0))
    return sector, distance


def summarize(board, capital, sector, distance):
    areas = (sector == torch.arange(4)[:, None]) & (distance != 0)
    occupied_enemy = board.enemy_cities & board.own_units
    close_city = board.enemy_cities.float() @ NEAR > 0
    close_unsieged = (board.enemy_cities & ~occupied_enemy).float() @ NEAR > 0
    regional = torch.stack(((board.known[:, None] * areas * distance).amax(2),
                            (board.known[:, None] & areas).sum(2),
                            (board.control[:, None] & areas).sum(2),
                            (board.own_units[:, None] & areas).sum(2)), dim=-1).flatten(1)
    milestone_zeros = board.economy.new_zeros((len(board.known), 3))
    values = torch.cat((regional, (board.neutral & (distance <= 4)).sum(1, keepdim=True), milestone_zeros,
                        board.economy, board.enemy_units.sum(1, keepdim=True),
                        (board.enemy_units & (board.own_units.float() @ NEAR > 0)).any(1, keepdim=True),
                        (board.own_units & close_city).sum(1, keepdim=True),
                        (board.own_units & close_unsieged).any(1, keepdim=True), board.technology,
                        occupied_enemy.any(1, keepdim=True), milestone_zeros[:, :1],
                        board.control[:, capital:capital + 1], board.enemy_units[:, capital:capital + 1]), dim=1)
    if values.size(1) != len(NAMES):
        raise ValueError("the strategic target layout changed")
    return values


def target(branch, start, capital, sector, distance):
    rounds = branch["rounds"][:HORIZON]
    board = facts([row["packed"] for row in rounds])
    sequence = summarize(board, capital, sector, distance)
    result = sequence[-1].clone()
    nearby = distance <= 4
    newly_seen = board.neutral.any(0) & ~start.known[0]
    result[NAMES.index("newly_seen_villages_near_capital")] = (newly_seen & nearby).sum()
    result[NAMES.index("new_cities_held_near_capital")] = (board.own_cities[-1] & ~start.own_cities[0] & nearby).sum()
    result[NAMES.index("near_contact_fraction")] = sequence[:, NAMES.index("near_contact_fraction")].mean()
    result[NAMES.index("observed_enemy_city_siege")] = sequence[:, NAMES.index("observed_enemy_city_siege")].max()
    captured_villages = torch.zeros(BOARD, dtype=torch.bool)
    captured_enemy = torch.zeros_like(captured_villages)
    prev_village, prev_enemy = start.neutral[0], start.enemy_cities[0]
    for i, round_ in enumerate(rounds):
        captures = torch.zeros_like(captured_villages)
        for action in round_["actions"]:
            site = action.get("src")
            if action["moveType"] == CAPTURE and isinstance(site, int) and 0 <= site < BOARD:
                captures[site] = True
        acquired = captures | board.own_cities[i]
        captured_villages |= prev_village & acquired
        captured_enemy |= prev_enemy & acquired
        prev_village, prev_enemy = board.neutral[i], board.enemy_cities[i]
    result[NAMES.index("confirmed_villages_captured_near_capital")] = (captured_villages & nearby).sum()
    result[NAMES.index("confirmed_enemy_city_captures")] = captured_enemy.sum()
    return result


def order_features(plan, sector, distance):
    vector = torch.zeros(5, 6)
    for kind, _, destination in plan:
        area = 4 if kind == SAVE_FOR_TECH or distance[destination] == 0 else int(sector[destination])
        vector[area, kind] += 1
    return vector.flatten()


def opportunities(start, sector):
    areas = sector == torch.arange(4)[:, None]
    near_units = start.own_units[0].float() @ NEAR > 0
    return torch.stack(((areas & start.neutral[0] & near_units).sum(1),
                        (areas & ~start.known[0] & near_units).sum(1),
                        (areas & start.enemy_cities[0]).sum(1)), dim=1).flatten().float()


@torch.no_grad()
def load_split(split, paths, source, ranker, hierarchy, actor, _coarse):
    if len(paths) == 1:
        sides = (read_reply_rows(split, paths[0], source, ranker, "strategist"),)
    elif len(paths) == 2:
        sides = read_rows(split, paths, source, ranker)
    else:
        raise ValueError("a strategic split needs Strategist replies and optionally Greedy replies")
    first = sides[0]
    codes, valid = goal_tensor([[branch["spec"] for branch in row["branches"]] for row in first])
    start = board_embeddings(actor, [row["packed"] for row in first])
    indices, forecast, _ = hierarchy.plan(start, codes, valid)
    if len(paths) == 2 and not (codes[..., 0].gather(1, indices) == 1).any(dim=1).all():
        raise ValueError("the fixed shortlist needs Expansion as a common baseline")
    contexts = gather(hierarchy.context(start, codes), indices)
    starts, extras, plans, goals, labels, outcomes, live = [], [], [], [], [], [], []
    for pair, selected in zip(zip(*sides, strict=True), indices.tolist(), strict=True):
        board = facts([pair[0]["packed"]])
        capital = torch.where(board.capital[0])[0]
        if len(capital) != 1:
            raise ValueError(f"{pair[0]['id']}: expected one own capital at the planning start")
        capital = int(capital[0])
        sector, distance = regions(capital)
        starts.append(summarize(board, capital, sector, distance)[0])
        extras.append(opportunities(board, sector))
        shortlist = [[row["branches"][j] for j in selected] for row in pair]
        if [goal_key(branch["spec"]) for branch in shortlist[0]] != [goal_key(spec) for spec in pair[0]["proposal"]["goals"]]:
            raise ValueError(f"{pair[0]['id']}: the frozen proposer changed the archived shortlist")
        goals.append([goal_name(branch["spec"]) for branch in shortlist[0]])
        plans.append(torch.stack([order_features(branch["rounds"][0]["orders"], sector, distance)
                                  for branch in shortlist[0]]))
        labels.append(torch.stack([torch.stack([target(branch, board, capital, sector, distance) for branch in side])
                                   for side in shortlist]))
        outcomes.append([[branch["value"] for branch in side] for side in shortlist])
        live.append([[endpoint(branch, HORIZON)["result"] is None for branch in side] for side in shortlist])
    current = hierarchy.value(forecast).squeeze(-1).sigmoid()
    return Dataset([row["seed"] for row in first], [row["id"] for row in first], contexts, torch.stack(starts),
                   torch.stack(extras), torch.stack(plans), np.asarray(goals), torch.stack(labels),
                   torch.tensor(outcomes, dtype=torch.float32), torch.tensor(live), current)
