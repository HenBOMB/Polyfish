"""Reconstruct matched pre-action boards from exact Rust draft replays."""

import json
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from world_pilot_graph import BOARD, MAP, OBS, VISIBILITY, goal_codes, pack
from world_pilot_sequence_data import ACTION_IDS, read_shard, sha256
from world_pilot_sequence_model import END, FOLLOWUPS, VOCAB

SCHEMA = "polyfish-intermediate-boards-v1"
PARTS = ("train", "validation", "test")
ARMS = ("starting", "exact", "predicted")
NO_ACTION = -1


def apply_delta(before, delta):
    observed = before.copy()
    observed["observation"] = list(before["observation"])
    observed["village"] = list(before["village"])
    for key in ("observation", "village"):
        for index, value in delta[key]:
            observed[key][index] = value
    observed["nodes"] = delta.get("nodes", before["nodes"])
    observed["strategic"] = delta["strategic"]
    if "enemy" in before or "enemy" in delta:
        raise ValueError("the exact board must contain only acting-player observations")
    return observed


def reveal_kind(before, current):
    initial = np.asarray(before["observation"][:MAP]).reshape(-1, BOARD)
    observed = np.asarray(current["observation"][:MAP]).reshape(-1, BOARD)
    if ((initial[VISIBILITY] < .5) & (observed[VISIBILITY] > .5)).any():
        return "terrain"
    # These are the resource, unit-owner and city-owner planes in Rust's world-pilot observation.
    if ((initial[16:25] < .5) & (observed[16:25] > .5)).any():
        return "resource"
    if ((initial[[25, 31]] >= 0) & (observed[[25, 31]] < 0)).any():
        return "enemy"
    return None


@dataclass
class Rows:
    frames: list = field(default_factory=list)
    parents: list = field(default_factory=list)
    moves: list = field(default_factory=list)
    depths: list = field(default_factory=list)
    goal: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    queries: list = field(default_factory=list)
    drafts: list = field(default_factory=list)
    faults: list = field(default_factory=list)
    complete_valid: list = field(default_factory=list)
    ends_on_fault: list = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)

    def board(self, frame, parent, move, depth):
        index = len(self.frames)
        self.frames.append(pack(frame))
        self.parents.append(parent)
        self.moves.append(move)
        self.depths.append(depth)
        return index

    def add(self, row):
        key = tuple(row[name] for name in ("turn", "seat", "branch", "ply"))
        index = len(self.keys)
        self.keys.append(key)
        goal, = goal_codes([row["goal"]])
        self.goal.append(goal)
        states = row["states"]
        allowed = [set(map(tuple, node["legal"])) for node in states]
        before = row["before"]
        if "enemy" in before or len(before["observation"]) != OBS:
            raise ValueError(f"invalid observed board at {key}")
        start = self.board(before, NO_ACTION, (0, 0, 0, 0), 0)
        encoded = {0: start}
        context = {}
        seen = set()
        for draft in row["drafts"]:
            moves = tuple(map(tuple, draft["moves"]))
            if moves in seen:
                self.counts["duplicate_drafts"] += 1
                continue
            seen.add(moves)
            self.counts["distinct_drafts"] += 1
            fault = draft["first_invalid"]
            steps = len(moves) if fault is None else fault
            nodes = draft["states"]
            self.validate_draft(moves, fault, nodes, allowed, key)
            if fault is not None:
                self.counts[f"archived_error_depth_{fault}"] += 1
                self.counts["excluded_after_first_error_actions"] += len(moves) - fault - 1
            episode = []
            observed_fault = 0
            last = len(moves) if fault is None else fault + 1
            for depth in range(1, last):
                node = nodes[depth]
                code = moves[depth]
                token = ACTION_IDS.get(code)
                if token is None:
                    raise ValueError(f"unsupported exact draft action at {key}")
                if token == END:
                    self.counts["excluded_end_turn_queries"] += 1
                    break
                if not allowed[node]:
                    self.counts[f"censored_terminal_depth_{depth}"] += 1
                    break
                if node not in encoded:
                    current = apply_delta(before, states[node]["delta"])
                    reveal = reveal_kind(before, current)
                    if reveal:
                        self.counts[f"censored_{reveal}_depth_{depth}"] += 1
                        break
                    encoded[node] = self.board(current, encoded[nodes[depth - 1]], moves[depth - 1], depth)
                candidate = tuple(ACTION_IDS[move] for move in moves[1:depth + 1])
                illegal = depth == fault
                replacement = NO_ACTION
                if illegal:
                    observed_fault = depth
                    replacement = self.replacement(row, draft, moves, nodes, depth, allowed, key)
                query_key = (moves[0], candidate)
                query = context.get(query_key)
                if query is None:
                    query = len(self.queries)
                    context[query_key] = query
                    self.queries.append((index, start, encoded[node], moves[0], candidate, illegal, replacement))
                    self.counts[f"queries_depth_{depth}"] += 1
                    self.counts[f"eligible_error_depth_{depth}"] += int(illegal)
                    self.counts[f"paired_depth_{depth}"] += int(replacement >= 0)
                elif self.queries[query][2:] != (encoded[node], moves[0], candidate, illegal, replacement):
                    raise ValueError(f"one causal prefix has inconsistent replay evidence at {key}")
                episode.append(query)
            if episode:
                self.drafts.append(episode)
                self.faults.append(observed_fault)
                length = steps - 1 - int(moves[-1][0] == 10)
                self.complete_valid.append(fault is None and len(episode) == length)
                self.ends_on_fault.append(observed_fault > 0 and observed_fault == len(moves) - 1)

    @staticmethod
    def validate_draft(moves, fault, nodes, allowed, key):
        if not 1 <= len(moves) <= FOLLOWUPS + 1:
            raise ValueError(f"invalid draft length at {key}")
        if fault is not None and not 1 <= fault < len(moves):
            raise ValueError(f"invalid first error index at {key}")
        steps = len(moves) if fault is None else fault
        if (len(nodes) != steps + 1 or nodes[0] != 0
                or not all(type(node) is int and 0 <= node < len(allowed) for node in nodes)
                or any(move not in allowed[node] for move, node in zip(moves[:steps], nodes))
                or (fault is not None and moves[fault] in allowed[nodes[fault]])):
            raise ValueError(f"inconsistent verified legal prefix at {key}")

    @staticmethod
    def replacement(row, draft, moves, nodes, depth, allowed, key):
        repair = row["paths"][draft["repair"]]
        repaired = tuple(map(tuple, repair["moves"]))
        if repaired[:depth] != moves[:depth] or repair["states"][:depth + 1] != nodes:
            raise ValueError(f"Rust repair diverges before the first error at {key}")
        if len(repaired) == depth:
            return NO_ACTION
        code = repaired[depth]
        if code not in allowed[nodes[depth]]:
            raise ValueError(f"Rust replacement is illegal at {key}")
        token = ACTION_IDS.get(code, END)
        return token if token < END else NO_ACTION

    def tensors(self):
        decision, start, exact, root, candidate, illegal, replacement = zip(*self.queries)
        return {
            "keys": torch.tensor(self.keys, dtype=torch.int32),
            "goal": torch.tensor(self.goal, dtype=torch.int16),
            "decision": torch.tensor(decision, dtype=torch.int32),
            "start": torch.tensor(start, dtype=torch.int32),
            "exact": torch.tensor(exact, dtype=torch.int32),
            "root": torch.tensor(root, dtype=torch.int16),
            "draft": padded(candidate, VOCAB, torch.int16),
            "depth": torch.tensor(list(map(len, candidate)), dtype=torch.int8),
            "illegal": torch.tensor(illegal),
            "replacement": torch.tensor(replacement, dtype=torch.int16),
            "episode": padded(self.drafts, NO_ACTION, torch.int32),
            "fault": torch.tensor(self.faults, dtype=torch.int8),
            "complete_valid": torch.tensor(self.complete_valid),
            "ends_on_fault": torch.tensor(self.ends_on_fault),
        }


def padded(rows, value, dtype):
    result = [list(row) + [value] * (FOLLOWUPS - len(row)) for row in rows]
    return torch.tensor(result, dtype=dtype).reshape(-1, FOLLOWUPS)


@torch.inference_mode()
def encode(backbone, rows, device, batch):
    exact_h, exact_z = [], []
    for start in range(0, len(rows.frames), batch):
        packed = torch.from_numpy(np.stack(rows.frames[start:start + batch])).to(device)
        h, z, _ = backbone.encode_packed(packed)
        exact_h.append(h)
        exact_z.append(z)
    h, z = torch.cat(exact_h), torch.cat(exact_z)
    fast_h, fast_z = h.clone(), z.clone()
    depth = torch.tensor(rows.depths)
    parents = torch.tensor(rows.parents, device=device)
    moves = torch.tensor(rows.moves, device=device)
    for level in range(1, FOLLOWUPS + 1):
        for selected in torch.where(depth == level)[0].split(batch):
            if len(selected):
                selected = selected.to(device)
                indices = parents[selected]
                next_h, next_z = backbone.fast_state(fast_h[indices], fast_z[indices], moves[selected])
                fast_h[selected], fast_z[selected] = next_h, next_z
    return {name: tensor.to("cpu", dtype=torch.float16)
            for name, tensor in (("h", h), ("z", z), ("fast_h", fast_h), ("fast_z", fast_z))}


def prepare(corpus, output, backbone, backbone_digest, device, batch):
    sources = {part: sorted((corpus / part).glob("*.jsonl.gz")) for part in PARTS}
    seeds = [int(path.name.split(".")[0]) for part in PARTS for path in sources[part]]
    if len(seeds) != len(set(seeds)) or not all(sources.values()):
        raise ValueError("Stage B requires three disjoint, nonempty map splits")
    output.mkdir(parents=True, exist_ok=True)
    encoded = {"schema": SCHEMA, "backbone_sha256": backbone_digest, "device": device}
    manifest = {**encoded, "shards": {}}
    for part in PARTS:
        folder = output / part
        folder.mkdir(exist_ok=True)
        shards = {}
        for path in sources[part]:
            seed = path.name.split(".")[0]
            identity = {**encoded, "source_sha256": sha256(path)}
            dest = folder / f"{seed}.safetensors"
            receipt = dest.with_suffix(".json")
            if receipt.exists():
                summary = json.loads(receipt.read_text())
                if not dest.is_file() or any(summary.get(k) != value for k, value in identity.items()):
                    raise ValueError(f"pre-action feature cache provenance differs for map {seed}")
            else:
                rows = Rows()
                for row in read_shard(path):
                    if row["type"] == "decision":
                        rows.add(row)
                if len(set(rows.keys)) != len(rows.keys):
                    raise ValueError(f"archive contains duplicate turn/seat/branch/ply keys on map {seed}")
                if rows.queries:
                    tensors = {**rows.tensors(), **encode(backbone, rows, device, batch)}
                else:
                    tensors = {"depth": torch.empty(0, dtype=torch.int8)}
                save_file(tensors, dest.with_suffix(".staging"))
                dest.with_suffix(".staging").replace(dest)
                summary = {**identity, "decisions": len(rows.keys), "queries": len(rows.queries),
                           "episodes": len(rows.drafts), "boards": len(rows.frames), **rows.counts}
                receipt.write_text(json.dumps(summary, indent=2) + "\n")
                print(json.dumps({"encoded": seed, "part": part, "queries": len(rows.queries)}), flush=True)
            shards[seed] = summary
        manifest["shards"][part] = shards
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


class States:
    def __init__(self, path, part, manifest):
        self.parts = []
        self.seeds = list(map(int, manifest["shards"][part]))
        for seed in self.seeds:
            self.parts.append(load_file(path / part / f"{seed}.safetensors"))
        sizes = [len(part["depth"]) for part in self.parts]
        if not any(sizes):
            raise ValueError(f"{part} has no eligible pre-action queries")
        self.offset = np.cumsum([0, *sizes])
        self.seed_ids = np.repeat(self.seeds, sizes)
        self.metadata = {}
        for key in ("depth", "illegal", "replacement", "root", "draft"):
            self.metadata[key] = torch.cat([part[key] for part in self.parts if len(part["depth"])])
        self.episodes = torch.cat([torch.where(part["episode"] >= 0,
                                       part["episode"] + int(self.offset[i]), NO_ACTION)
                                   for i, part in enumerate(self.parts) if len(part["depth"])])
        self.fault = torch.cat([part["fault"] for part in self.parts if len(part["depth"])])
        self.complete_valid = torch.cat([part["complete_valid"] for part in self.parts if len(part["depth"])])
        self.ends_on_fault = torch.cat([part["ends_on_fault"] for part in self.parts if len(part["depth"])])

    def __len__(self):
        return len(self.seed_ids)

    def batch(self, indices, arm, device):
        which = np.searchsorted(self.offset[1:], indices.numpy(), side="right")
        blocks = []
        restore = []
        for i in np.unique(which):
            positions = np.flatnonzero(which == i)
            restore.extend(positions.tolist())
            selected = indices[positions] - int(self.offset[i])
            part = self.parts[i]
            h_key, z_key = ("fast_h", "fast_z") if arm == "predicted" else ("h", "z")
            state = part["start" if arm == "starting" else "exact"][selected].long()
            goal = part["goal"][part["decision"][selected].long()]
            blocks.append((part[h_key][state], part[z_key][state], goal))
        order = np.argsort(restore)
        h, z, goal = (torch.cat(block)[order] for block in zip(*blocks, strict=True))
        keys = ("root", "draft", "depth", "illegal", "replacement")
        return (h.to(device, dtype=torch.float32), z.to(device, dtype=torch.float32),
                goal.to(device, dtype=torch.long),
                *(self.metadata[key][indices].to(device, dtype=torch.long) for key in keys))
