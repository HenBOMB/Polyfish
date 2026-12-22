"""Read verified sequence shards, cache frozen representations, and form matched batches."""

import argparse
import gzip
import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from world_pilot_common import parse_json
from world_pilot_graph import goal_codes, pack
from world_pilot_latent_proposals import candidate_table
from world_pilot_sequence_model import END, FOLLOWUPS, PAD, VOCAB

CORPUS_SCHEMA = "polyfish-action-sequences-v2"
FEATURE_SCHEMA = "polyfish-action-sequence-features-v1"
ACTION_IDS = {code: index for index, code in enumerate(candidate_table()[1])}
SENTINEL = VOCAB
SOURCES = ("strategist", "directed", "random", "perturbed", "model_repair")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_shard(path):
    with gzip.open(path, "rb") as stream:
        for line in stream:
            row = parse_json(line)
            if row["schema"] != CORPUS_SCHEMA or row["seed"] != int(path.name.split(".")[0]):
                raise ValueError(f"invalid sequence shard {path}")
            yield row


def guided_repairs(row, codes, legal, target):
    corrections = row.get("corrections", [])
    error = f"invalid guided correction on seed {row['seed']} turn {row['turn']} ply {row['ply']}"
    if not isinstance(corrections, list):
        raise ValueError(error)
    seen = set()
    for correction in corrections:
        if not isinstance(correction, dict):
            raise ValueError(error)
        slot = correction.get("slot")
        preferred = correction.get("preferred")
        committed = correction.get("committed")
        if (type(slot) is not int or not 1 <= slot < len(codes) or slot in seen
                or committed != list(codes[slot]) or any(type(value) is not int for value in committed)
                or not isinstance(preferred, list)
                or len(preferred) != 4 or any(type(value) is not int for value in preferred)):
            raise ValueError(error)
        token = ACTION_IDS.get(tuple(preferred))
        if token is None or token in legal[slot - 1]:
            raise ValueError(error)
        seen.add(slot)
        # Only the committed prefix locates the failed proposal's exact legality check.
        draft = target[:slot - 1] + [token] + [PAD] * (FOLLOWUPS - slot)
        yield draft, slot


def decision_paths(row):
    states = row["states"]
    exact = [set(map(tuple, node["legal"])) for node in states]
    paths = row["paths"]
    guided = row.get("teacher") == "guided"
    if guided and (len(paths) != 1 or paths[0]["source"] != "strategist" or row.get("drafts")):
        raise ValueError(f"invalid guided decision on seed {row['seed']}")
    if not guided and "corrections" in row:
        raise ValueError(f"a guided correction has the wrong teacher on seed {row['seed']}")
    seen = set()
    drafts = defaultdict(list)
    for draft in row.get("drafts", ()):
        codes = tuple(map(tuple, draft["moves"]))
        ids = [ACTION_IDS[code] for code in codes[1:]]
        drafts[draft["repair"]].append((codes[0], ids + [PAD] * (FOLLOWUPS - len(ids)),
                                       draft["first_invalid"]))
    for index, path in enumerate(paths):
        codes = tuple(map(tuple, path["moves"]))
        nodes = path["states"]
        valid_nodes = all(type(node) is int and 0 <= node < len(exact) for node in nodes)
        if (not 1 <= len(codes) <= FOLLOWUPS + 1 or len(nodes) != len(codes) + 1
                or nodes[0] != 0 or codes in seen or not valid_nodes
                or any(c not in exact[node] for c, node in zip(codes, nodes[:-1], strict=True))):
            raise ValueError(f"invalid verified sequence on seed {row['seed']}")
        if guided and (len(nodes) != len(states) or nodes != list(range(len(nodes)))):
            raise ValueError(f"guided decision lacks consecutive states on seed {row['seed']}")
        seen.add(codes)
        ids = [ACTION_IDS[code] for code in codes[1:]]
        if END in ids[:-1] or codes[0][0] == 10 and ids:
            raise ValueError("a sequence continued past EndTurn")
        legal = [sorted(ACTION_IDS[c] for c in exact[node] if c in ACTION_IDS)
                 for node in nodes[1:-1]]
        for level in range(len(legal), FOLLOWUPS):
            legal.append([PAD])
        target = ids + [PAD] * (FOLLOWUPS - len(ids))
        references = drafts.get(index, [(codes[0], target, None)])
        repairs = list(guided_repairs(row, codes, legal, target)) if guided else ()
        end = states[nodes[-1]]["progress"]
        for root, draft, invalid in references:
            if root != codes[0]:
                raise ValueError("model draft repair changed the root move")
            yield (codes[0], target, legal, end,
                   SOURCES.index(path["source"]), draft, -1 if invalid is None else invalid)
        for draft, slot in repairs:
            yield codes[0], target, legal, end, SOURCES.index("model_repair"), draft, slot


@torch.inference_mode()
def encode_frames(backbone, frames, device, batch_size):
    for offset in range(0, len(frames), batch_size):
        board = torch.from_numpy(np.stack(frames[offset:offset + batch_size])).to(device)
        h, z, _ = backbone.encode_packed(board)
        yield h.to("cpu", dtype=torch.float16), z.to("cpu", dtype=torch.float16)


def prepare_split(corpus, split_seeds, output, backbone, backbone_digest, device, batch_size,
                  reference_directory=None):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    started = time.monotonic()
    summary = {"schema": FEATURE_SCHEMA, "backbone_sha256": backbone_digest,
               "seeds": list(split_seeds), "shards": {}}
    if reference_directory is not None:
        reference_manifest = reference_directory / "manifest.json"
        trusted = json.loads(reference_manifest.read_text())
        if trusted["backbone_sha256"] != backbone_digest or trusted["seeds"] != list(split_seeds):
            raise ValueError("the frozen reference features use a different model or split")
        summary["reference_sha256"] = sha256(reference_manifest)
    for seed in split_seeds:
        source = corpus / f"{seed}.jsonl.gz"
        dest = output / f"{seed}.safetensors"
        source_digest = sha256(source)
        if dest.is_file():
            with safe_open(dest, framework="pt") as f:
                cached = json.loads(f.metadata()["manifest"])
            if cached["source_sha256"] != source_digest or cached["backbone_sha256"] != backbone_digest:
                raise ValueError(f"cached features differ from corpus or backbone on {seed}")
            summary["shards"][str(seed)] = cached
            continue
        frames, goals, starts, keys = [], [], [], []
        roots, targets, runs, ends, kinds, records, drafts, invalid = [], [], [], [], [], [], [], []
        source_counts = Counter()
        for row in read_shard(source):
            if row["type"] != "decision":
                continue
            decision = len(frames)
            frames.append(pack(row["before"]) if reference_directory is None else None)
            goals.extend(goal_codes([row["goal"]]))
            starts.append(row["states"][0]["progress"])
            keys.append([row[k] for k in ("turn", "seat", "branch", "ply")])
            for code, ids, legal, end, kind, draft, first_illegal in decision_paths(row):
                records.append(decision)
                roots.append(code)
                targets.append(ids)
                runs.append(legal)
                ends.append(end)
                kinds.append(kind)
                drafts.append(draft)
                invalid.append(first_illegal)
                source_counts[SOURCES[kind]] += 1
        width = max((len(ids) for path in runs for ids in path), default=1)
        legal = np.full((len(targets), FOLLOWUPS, width), SENTINEL, np.int16)
        for i, path in enumerate(runs):
            for j, ids in enumerate(path):
                legal[i, j, :len(ids)] = ids
        if reference_directory is None:
            components = list(encode_frames(backbone, frames, device, batch_size))
            h, z = (torch.cat(values) for values in zip(*components, strict=True))
        else:
            reference = load_file(reference_directory / f"{seed}.safetensors")
            keyed = {tuple(key): i for i, key in enumerate(reference["keys"].tolist())}
            rows = torch.tensor([keyed[tuple(key)] for key in keys], dtype=torch.long)
            h, z = reference["h"][rows], reference["z"][rows]
            if reference["goal"][rows].tolist() != goals or reference["start"][rows].tolist() != starts:
                raise ValueError(f"draft feature request disagrees with the archived state on map {seed}")
        tensors = {"h": h, "z": z, "goal": torch.tensor(goals, dtype=torch.int16).reshape(-1, 3),
                   "start": torch.tensor(starts, dtype=torch.int16), "keys": torch.tensor(keys, dtype=torch.int16).reshape(-1, 4),
                   "root": torch.tensor(roots, dtype=torch.int16).reshape(-1, 4),
                   "target": torch.tensor(targets, dtype=torch.int16).reshape(-1, FOLLOWUPS),
                   "legal": torch.from_numpy(legal), "end": torch.tensor(ends, dtype=torch.int16),
                   "kind": torch.tensor(kinds, dtype=torch.int16), "decision": torch.tensor(records, dtype=torch.int32),
                   "draft": torch.tensor(drafts, dtype=torch.int16).reshape(-1, FOLLOWUPS),
                   "invalid": torch.tensor(invalid, dtype=torch.int16)}
        stats = {"source_sha256": source_digest, "backbone_sha256": backbone_digest,
                 "decisions": len(frames), "paths": len(records), "sources": dict(source_counts)}
        temp = dest.with_suffix(".staging")
        save_file(tensors, temp, metadata={"manifest": json.dumps(stats)})
        temp.replace(dest)
        summary["shards"][str(seed)] = stats
        print(json.dumps({"encoded": seed, **stats}), flush=True)
    summary["seconds"] = time.monotonic() - started
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


@dataclass
class SequenceBatch:
    h: torch.Tensor
    z: torch.Tensor
    goal: torch.Tensor
    root: torch.Tensor
    target: torch.Tensor
    legal: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor
    kind: torch.Tensor
    draft: torch.Tensor
    invalid: torch.Tensor


class Sequences:
    def __init__(self, directory, backbone_digest, split_seeds):
        self.manifest = json.loads((directory / "manifest.json").read_text())
        if (self.manifest["schema"] != FEATURE_SCHEMA or self.manifest["backbone_sha256"] != backbone_digest
                or self.manifest["seeds"] != split_seeds):
            raise ValueError("feature cache split or backbone mismatch")
        self.parts = [load_file(directory / f"{seed}.safetensors") for seed in split_seeds]
        self.board_by_seed = np.cumsum([0] + [len(part["h"]) for part in self.parts])
        self.seed_by_path = np.repeat(split_seeds, [len(part["root"]) for part in self.parts])
        table = {}
        for key in self.parts[0]:
            if key == "decision":
                table[key] = torch.cat([part[key] + int(self.board_by_seed[i]) for i, part in enumerate(self.parts)])
            elif key == "legal":
                width = max(part[key].shape[-1] for part in self.parts)
                table[key] = torch.cat([torch.nn.functional.pad(part[key],
                                      (0, width - part[key].shape[-1]), value=SENTINEL) for part in self.parts])
            else:
                table[key] = torch.cat([part[key] for part in self.parts])
        self.data = table
        del self.parts

    def __len__(self):
        return len(self.data["root"])

    def batch(self, rows, device):
        d = self.data
        boards = d["decision"][rows].long()
        root, target, legal, end, kind = (d[key][rows].to(device=device, dtype=torch.long)
                                         for key in ("root", "target", "legal", "end", "kind"))
        return SequenceBatch(d["h"][boards].to(device=device, dtype=torch.float32),
                             d["z"][boards].to(device=device, dtype=torch.float32),
                             d["goal"][boards].to(device=device, dtype=torch.long), root, target, legal,
                             d["start"][boards].to(device=device, dtype=torch.long), end, kind,
                             d["draft"][rows].to(device=device, dtype=torch.long),
                             d["invalid"][rows].to(device=device, dtype=torch.long))


def main():
    from world_pilot_actor_search import require_device
    from world_pilot_graph_eval import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--part", choices=("train", "validation", "test", "train-validation"), required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--reuse-features", type=Path, help="reuse frozen embeddings for exact archived draft roots")
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("batch size must be positive")
    if args.reuse_features is None:
        require_device(args.device)
    torch.set_num_threads(4)
    split = json.loads(args.split.read_text())
    seeds = [seed for part in ("train", "validation", "test") for seed in split[part]]
    if len(set(seeds)) != len(seeds):
        raise ValueError("sequence split leaks maps")
    backbone = None if args.reuse_features is not None else load(args.checkpoint, args.device)[0]
    parts = ("train", "validation") if args.part == "train-validation" else (args.part,)
    digest = sha256(args.checkpoint)
    for part in parts:
        reference = None if args.reuse_features is None else args.reuse_features / part
        prepare_split(args.corpus / part, split[part], args.output / part, backbone, digest,
                      args.device, args.batch, reference)


if __name__ == "__main__":
    main()
