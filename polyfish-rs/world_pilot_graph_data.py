"""Read complete graph-pilot games and index their exact alternatives."""

import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from world_pilot_common import parse_json
from world_pilot_graph import BOARD, NODES, SCHEMA, goal_codes, pack


def compact(frame):
    enemy = np.zeros(BOARD, dtype=np.bool_)
    enemy[frame["enemy"]] = True
    return pack(frame).astype(np.float16), np.asarray(frame["strategic"], dtype=np.float32), enemy


class Corpus:
    def __init__(self, paths, split_path=None, *, train_only=False, compact_graph=False):
        self.turns = []
        self.moves = []
        self.groups = defaultdict(list)
        self.graph_extent = (2, 1) if compact_graph else None
        results = {}
        for path in paths:
            with gzip.open(path, "rb") as stream:
                for raw in stream:
                    record = parse_json(raw)
                    if record["schema"] != SCHEMA:
                        raise ValueError(f"unsupported corpus schema in {path}")
                    if record["type"] == "result":
                        if record["id"] in results:
                            raise ValueError(f"repeated game {record['id']}")
                        results[record["id"]] = record["result"]
                        continue
                    self.add(record)
        seeds = {row["seed"] for row in self.turns}
        manifest = Path(__file__).parent / "tests" / "fixtures" / "eval_seeds.json"
        fixed = json.loads(manifest.read_text())["seeds"]
        fixed = {row["seed"] if isinstance(row, dict) else row for row in fixed}
        if seeds & fixed:
            raise ValueError("corpus overlaps the fixed arena seeds")
        if train_only:
            if split_path or not seeds:
                raise ValueError("online shards need training seeds and no split file")
            self.split = {"train": sorted(seeds), "validation": [], "test": []}
        elif split_path:
            self.split = json.loads(Path(split_path).read_text())
        else:
            maps = sorted(seeds)
            random.Random(64521).shuffle(maps)
            n = max(1, len(maps) // 5)
            self.split = {"train": maps[:-2 * n], "validation": maps[-2 * n:-n], "test": maps[-n:]}
        assigned = [set(self.split[key]) for key in ("train", "validation", "test")]
        if (not train_only and any(not group for group in assigned)) or len(set.union(*assigned)) != sum(map(len, assigned)) \
                or set.union(*assigned) != seeds:
            raise ValueError("corpus split must partition all map seeds into three nonempty groups")
        for row in self.turns:
            if row["id"] not in results:
                raise ValueError(f"incomplete game {row['id']}")
            if row["factual"]:
                row["result"] = results[row["id"]]
        self.turns.sort(key=lambda row: (row["seed"], row["seat"], row["root"], row["chosen"]))
        self.moves = [(row, i) for row in self.turns for i in range(len(row["plies"]))]
        for key, group in self.groups.items():
            first = group[0]
            if sum(row["factual"] for row in group) != 1 or len({row["chosen"] for row in group}) != len(group):
                raise ValueError(f"duplicate or missing intervention at {key}")
            if any(row["catalog"] != first["catalog"] or not np.array_equal(
                    row["states"][0][0], first["states"][0][0]) for row in group):
                raise ValueError(f"fork starts from a different observation at {key}")
            policies = ("root_policy", "goal_executor", "continuation_policy")
            if any(row.get(field) != first.get(field) for row in group for field in policies):
                raise ValueError(f"fork mixes execution policies at {key}")

    def compact_frame(self, frame):
        packed = compact(frame)
        if self.graph_extent is not None:
            nodes, units = self.graph_extent
            # Every active unit row has a nonzero owner in the packed board.
            units = max(units, int(np.count_nonzero(packed[0][25 * BOARD:26 * BOARD])))
            self.graph_extent = (max(nodes, len(frame["nodes"])), units)
        return packed

    def add(self, record):
        turn = record.pop("turn")
        states = [self.compact_frame(frame) for frame in turn["states"]]
        plies = turn["plies"]
        if len(states) != len(plies) + 1 or not 0 <= turn["pre_end"] < len(states):
            raise ValueError("invalid turn boundaries")
        actions = {a["ply"]: (a["action"], self.compact_frame(a["successor"])) for a in record.pop("actions", [])}
        catalog = goal_codes(record["catalog"])
        row = {**record, "states": states, "reply": self.compact_frame(turn["reply"]), "catalog": catalog,
               "goal": catalog[record["chosen"]], "pre": states[turn["pre_end"]],
               "outcomes": turn["outcomes"], "mobility": turn["mobility"], "plies": plies,
               "actions": actions}
        self.turns.append(row)
        self.groups[(row["seed"], row["seat"], row["root"])].append(row)

    def parts(self, part):
        seeds = set(self.split[part])
        turns = [row for row in self.turns if row["seed"] in seeds]
        moves = [pair for pair in self.moves if pair[0]["seed"] in seeds]
        groups = [self.groups[key] for key in sorted(self.groups)
                  if key[0] in seeds and len(self.groups[key]) > 1]
        return turns, moves, groups

    def graph_limits(self):
        if self.graph_extent is None:
            return NODES, BOARD
        nodes, units = self.graph_extent
        return min(NODES, (nodes + 15) // 16 * 16), min(BOARD, (units + 7) // 8 * 8)


def stack(frames, dev):
    obs, eco, enemy = zip(*frames)
    return (torch.from_numpy(np.stack(obs).astype(np.float32)).to(dev),
            torch.from_numpy(np.stack(eco)).to(dev), torch.from_numpy(np.stack(enemy)).to(dev))


def turn_batch(turns, dev):
    return (stack([t["states"][0] for t in turns], dev), stack([t["pre"] for t in turns], dev),
            stack([t["reply"] for t in turns], dev), torch.tensor([t["goal"] for t in turns], device=dev),
            torch.tensor([t["result"] for t in turns], dtype=torch.float32, device=dev),
            torch.tensor([t["outcomes"] for t in turns], dtype=torch.float32, device=dev))


class CompactMovePolicy(NamedTuple):
    actual: torch.Tensor
    codes: torch.Tensor
    owners: torch.Tensor
    slots: torch.Tensor
    valid: torch.Tensor
    targets: torch.Tensor


def move_batch(moves, dev, *, completion_targets=False, compact_policy=False, policy_alignment=0):
    width = max(len(row["plies"][i]["legal"]) for row, i in moves)
    if compact_policy and policy_alignment:
        width = (width + 31) // 32 * 32
    count = len(moves)
    codes = np.zeros((count, width, 4), dtype=np.int64)
    mask = np.zeros((count, width), dtype=np.bool_)
    labels = []
    targets = np.zeros_like(mask) if completion_targets or compact_policy else None
    for j, (row, i) in enumerate(moves):
        ply = row["plies"][i]
        length = len(ply["legal"])
        codes[j, :length] = ply["legal"]
        mask[j, :length] = True
        labels.append(ply["chosen"])
        if targets is not None:
            starts = ply.get("completion_starts") or [ply["chosen"]]
            if ply["chosen"] not in starts or any(not 0 <= index < length for index in starts):
                raise ValueError("invalid action-sequence teacher indices")
            targets[j, :length] = (
                codes[j, :length, None] == codes[j, starts][None, :]
            ).all(axis=-1).any(axis=-1)
    states = stack([r["states"][i] for r, i in moves], dev)
    after = stack([r["states"][i + 1] for r, i in moves], dev)
    roots = stack([r["states"][0] for r, _ in moves], dev)[0]
    goals = torch.tensor([r["goal"] for r, _ in moves], device=dev)
    if compact_policy:
        owners, columns = mask.nonzero()
        legal_codes = codes[owners, columns]
        slots = owners * width + columns
        if policy_alignment:
            padding = -len(owners) % policy_alignment
            legal_codes = np.pad(legal_codes, ((0, padding), (0, 0)))
            owners = np.pad(owners, (0, padding))
            slots = np.concatenate((slots, count * width + np.arange(padding, dtype=slots.dtype)))
        policy = CompactMovePolicy(*(torch.from_numpy(array).to(dev) for array in (
            codes[np.arange(count), labels], legal_codes, owners, slots, mask, targets)))
        return states, after, roots, goals, policy
    batch = (states, after, roots, goals, torch.from_numpy(codes).to(dev),
             torch.from_numpy(mask).to(dev), torch.tensor(labels, device=dev))
    return batch if targets is None else (*batch, torch.from_numpy(targets).to(dev))
