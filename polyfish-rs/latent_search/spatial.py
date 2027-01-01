"""Batched Metal inference for tied sequences with shared prefixes."""

import base64
from collections import Counter
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .executor import OUT, RUN
from .graph import BOARD, OBS, PACKED, TECH_BEGIN, structure_packed
from .predictor import CHECKPOINT, Predictor
from .transitions import encode, view


def unpack(row):
    x = np.frombuffer(base64.b64decode(row["packed"]), dtype="<f4")
    packed = np.zeros(PACKED, np.float16)
    packed[: len(x) - BOARD] = x[:-BOARD]
    packed[-BOARD:] = x[-BOARD:]
    return packed, x[OBS + 4 : OBS + 8].copy(), np.zeros(BOARD, bool)


def frame(row):
    x = row["packed"]
    if isinstance(x, np.ndarray):
        return x.astype(np.float16), x[OBS + 4 : OBS + 8], None
    return unpack(row)


def frontier(rows):
    roots, paths = [], []
    for i, row in enumerate(rows):
        for line in row["lines"][: row["tie"]]:
            if not 0 <= line["n"] <= min(len(line["path"]), 10):
                raise ValueError("invalid prefix length")
            roots.append(i)
            paths.append(line["path"][: line["n"]])
    endpoints = roots.copy()
    parents = roots.copy()
    offset = len(rows)
    levels = []
    for t in range(10):
        children = {}
        indices = []
        codes = []
        for j, path in enumerate(paths):
            if t >= len(path):
                continue
            code = tuple(path[t])
            key = (parents[j], code)
            child = children.get(key)
            if child is None:
                kind, src, dst, opt = code
                if not (1 <= kind <= 8 and 0 <= src <= 121 and 0 <= dst <= 121 and 0 <= opt <= 192):
                    raise ValueError("unsupported action sent to long1")
                child = children[key] = len(indices)
                indices.append(parents[j])
                codes.append(code)
            parents[j] = child
            endpoints[j] = offset + child
        if not codes:
            break
        levels.append((torch.tensor(indices), torch.tensor(codes, dtype=torch.long)))
        offset += len(codes)
    return levels, torch.tensor(endpoints), torch.tensor(roots)


class Spatial:
    def __init__(self, device="mps", *, optimized=True):
        torch.set_num_threads(4)
        self.device = device
        self.model = Predictor(CHECKPOINT)
        assert self.model.name == "long1"
        self.s = self.model.s
        for key in ("model", "read", "routes", "stars", "feedback", "finance"):
            getattr(self.s, key).to(device)
        self.steps = Counter()
        self.kinds = Counter()
        self.optimized = optimized and device == "mps"
        self.pending = []
        self.shader = (
            torch.mps.compile_shader(Path(__file__).with_name("inference.metal").read_text())
            if self.optimized
            else None
        )
        m = self.s.model
        if self.optimized:
            for layer in m.graph_layers:
                layer.spread_missing_edges = True
        self.embeddings = (m.move_type.weight, m.move_source.weight, m.move_dest.weight, m.move_option.weight)

    def upload(self, x):
        if not self.optimized:
            return x.to(self.device)
        # MPS can still be reading from the CPU storage after the upload returns.
        x = x.contiguous()
        self.pending.append(x)
        return x.to(self.device, non_blocking=True)

    def batch(self, x):
        # Bucket MPS graph shapes. Every padded row is independent and discarded before selection.
        width = max(16, 1 << (len(x) - 1).bit_length())
        if width != len(x):
            x = torch.cat((x, x[:1].expand(width - len(x), *x.shape[1:])))
        return self.upload(x)

    def start(self, frames):
        packed = torch.from_numpy(np.stack([x[0] for x in frames]).astype(np.float32))
        economy = torch.from_numpy(np.stack([x[1] for x in frames])).float()
        amounts = torch.cat((economy, packed[:, TECH_BEGIN : OBS - 1]), 1)
        mem = view(frames)
        model = self.s.model
        if self.optimized:
            # Reuse the terrain, resource, structure and unit IDs decoded for sparse edits.
            cats = self.batch(mem[:, :, [0, 5, 1, 2]].transpose(1, 2))
            h, z, _ = model.encode(structure_packed(self.batch(packed), model.graph_node_limit, cats))
        else:
            h, z, _ = model.encode_packed(self.batch(packed))
        return h, z, mem, amounts, self.batch(encode(mem))

    def transition(self, h, z, code, previous, current):
        # The fast, routing and feedback blocks all use the same action and local features.
        m, routes, feedback = self.s.model, self.s.routes, self.s.feedback
        inputs = h.new_empty((len(h), 80))
        sites = h.new_empty((len(h), 64))
        p = h.new_empty((len(h), 1, 11, 11))
        q = torch.empty_like(p)
        self.shader.action_inputs(inputs, sites, p, q, h, code, *self.embeddings, threads=p.numel())
        move = m.move_fc(inputs)
        local = torch.cat((move, sites), 1)
        context = m.move_map(move)[:, :, None, None].expand(-1, -1, 11, 11)
        proposal = h + m.fast_map(torch.cat((h, p, q, context), 1))
        summary = z + m.fast(torch.cat((z, local), 1))
        left, right = routes.message(local).reshape(-1, 64, 1, 1).chunk(2, 1)
        routed = left * p + right * q
        proposal = proposal + (routed + routes.refine(routed))
        x = feedback.before(torch.cat((h, proposal - h, current, current - previous, p, q), 1))
        y = x + feedback.diffuse(x)
        context = torch.cat((y.mean((2, 3)), z, summary - z), 1)
        return proposal + feedback.output(y), summary + 0.1 * feedback.pool(context)

    def advance(self, state, ids, code):
        h, z, mem, amounts, previous = state
        s = self.s
        ix = self.batch(ids)
        h, z = h.index_select(0, ix), z.index_select(0, ix)
        old = amounts.index_select(0, ids)
        mem = s.local._advance_private(mem.index_select(0, ids), code)
        if self.shader is not None:
            moves = self.batch(code)
            current = h.new_empty((len(h), 53, 11, 11))
            self.shader.update_board(current, self.batch(mem), previous, ix, moves, threads=len(h) * 121)
            h, next_z = self.transition(h, z, moves, previous.index_select(0, ix), current)
        else:
            current = self.batch(encode(mem))
            h, next_z = s.feedback(s, h, z, self.batch(code), previous.index_select(0, ix), current)
        new = torch.cat(s.balances.advance(old[:, :4], old[:, 4:], code, mem), 1)
        next_z = s.finance(z, next_z, self.batch(old), self.batch(new))
        return h, next_z, mem, new, current

    def read(self, h, z):
        s = self.s
        raw, eco, tech = s.model.decode(h, z)
        logits = s.read(h)
        owner = logits[3].softmax(1)[:, 1:]
        city = logits[4].softmax(1)[:, 1:]
        health = raw[:, 26:27].clamp(0, 1)
        unit = logits[2].softmax(1)
        # Keep soft counts to avoid turning marginal class flips into whole-unit swings.
        army = torch.bmm(owner.flatten(2), unit.flatten(2).transpose(1, 2))
        resources = logits[5].softmax(1).sum((2, 3))
        return torch.cat(
            (
                z,
                h.mean((2, 3)),
                h.square().mean((2, 3)),
                s.stars(z)[:, None] / 30,
                eco[:, 1:],
                tech.sigmoid().sum(1, keepdim=True),
                city.sum((2, 3)),
                owner.sum((2, 3)),
                (owner * health).sum((2, 3)),
                army.flatten(1),
                resources,
            ),
            1,
        )

    @torch.inference_mode()
    def features(self, rows):
        levels, end, roots = frontier(rows)
        if self.pending:
            torch.mps.synchronize()
            self.pending.clear()
        state = self.start([frame(r) for r in rows])
        hs, zs = [state[0][: len(rows)]], [state[1][: len(rows)]]
        for t, (index, code) in enumerate(levels, 1):
            self.steps[t] += len(index)
            self.kinds.update(code[:, 0].tolist())
            state = self.advance(state, index, code)
            hs.append(state[0][: len(index)])
            zs.append(state[1][: len(index)])
        unique, ids = torch.unique(torch.cat((end, roots)), return_inverse=True)
        ix = self.batch(unique)
        if self.shader is not None:
            h, z = hs[0].new_empty((len(ix), 32, 11, 11)), zs[0].new_empty((len(ix), 256))
            self.shader.endpoints(h, z, torch.cat(hs), torch.cat(zs), ix, threads=h.numel())
            readout = self.read(h, z)
            summary = h.new_empty((len(end), readout.size(1)))
            self.shader.difference(
                summary, readout, self.upload(ids), len(end), readout.size(1), threads=summary.numel()
            )
            return summary
        h, z = torch.cat(hs).index_select(0, ix), torch.cat(zs).index_select(0, ix)
        readout = self.read(h, z)
        left, right = self.upload(ids).chunk(2)
        return readout.index_select(0, left) - readout.index_select(0, right)


@torch.inference_mode()
def parity():
    model = Spatial()
    with np.load(CHECKPOINT.with_name("example.npz")) as data:
        frames = list(
            zip(data["packed"], data["economy"], np.zeros((len(data["packed"]), 121), bool), strict=True)
        )
        state = model.start(frames)
        worst_h = worst_z = 0.0
        ref = Predictor(CHECKPOINT)
        truth = ref.start(frames)
        for t, actions in enumerate(data["actions"]):
            state = model.advance(
                state, torch.arange(len(frames)), torch.as_tensor(actions, dtype=torch.long)
            )
            truth = ref.step(truth, actions)
            h, z, mem, amounts, _ = state
            np.testing.assert_array_equal(mem[:, :, 2].long().reshape(-1, 11, 11), data["kind"][t])
            np.testing.assert_array_equal(mem[:, :, 3].long().reshape(-1, 11, 11), data["owner"][t])
            torch.testing.assert_close(amounts, torch.cat((truth.board.economy, truth.board.tech), 1))
            torch.testing.assert_close(h.cpu(), truth.h, atol=0.0002, rtol=0.0001)
            torch.testing.assert_close(z.cpu(), truth.z, atol=0.0002, rtol=0.0001)
            worst_h = max(worst_h, float((h.cpu() - truth.h).abs().max()))
            worst_z = max(worst_z, float((z.cpu() - truth.z).abs().max()))
        np.testing.assert_allclose(state[0].cpu(), data["h"], atol=0.0002, rtol=0.0001)
        np.testing.assert_allclose(state[1].cpu(), data["z"], atol=0.0002, rtol=0.0001)
        print("long1 parity", len(frames), t + 1, worst_h, worst_z)


def check_actor(actor):
    if actor == OUT:
        return
    data = (actor / "actor.f32").read_bytes()
    base = (OUT / "actor.f32").read_bytes()
    start, end = 7744 * 4, 7776 * 4
    if len(data) != 106059 * 4 or len(base) != len(data):
        raise ValueError("invalid actor size")
    if data[:start] != base[:start] or data[end:] != base[end:]:
        raise ValueError("only the compact policy readout may differ")
    if not np.isfinite(np.frombuffer(data, dtype="<f4")).all():
        raise ValueError("nonfinite actor")


class Reranker:
    def __init__(self, rank, actor, *, optimized=True, readout=None):
        from .ranking import regressor

        if rank not in ("full", "full2"):
            raise ValueError(rank)
        check_actor(actor)
        self.spatial = Spatial(optimized=optimized)
        data = torch.load(
            readout or RUN / ("readout2.pt" if rank == "full2" else "readout.pt"),
            map_location="cpu",
            weights_only=True,
        )
        assert data["source"] == self.spatial.model.name
        self.scale = data["scale"].to(self.spatial.device)
        self.head = regressor(len(self.scale))
        self.head.load_state_dict(data["model"])
        self.head.to(self.spatial.device).eval()
        self.weight = 1.0
        self.changed = self.first = self.calls = self.n = self.candidates = 0
        self.seconds = 0.0
        self.lengths = Counter()
        self.row = data["row"]

    @torch.inference_mode()
    def choose(self, rows, *, with_scores=False, return_features=False):
        start = perf_counter()
        if any(set(row) != {"packed", "lines", "tie"} or row["tie"] != len(row["lines"]) for row in rows):
            raise ValueError("unexpected data in live request")
        self.calls += 1
        self.n += len(rows)
        x = self.spatial.features(rows)
        value = self.head((x / self.scale).clamp(-8, 8)).flatten().cpu().numpy()
        self.spatial.pending.clear()
        if not np.isfinite(value).all():
            raise ValueError("nonfinite strength")
        self.candidates += len(value)
        picks = []
        k = 0
        for row in rows:
            scores = []
            for line in row["lines"]:
                self.lengths[line["n"]] += 1
                adjustment = self.weight * (float(value[k]) - line["base"]) if line["n"] else 0.0
                scores.append(line["score"] + adjustment)
                k += 1
            if not all(isfinite(score) for score in scores):
                raise ValueError("nonfinite candidate score")
            j = scores.index(max(scores))
            self.changed += int(j != 0)
            self.first += int(row["lines"][j]["path"][0] != row["lines"][0]["path"][0])
            picks.append((j, scores) if with_scores else j)
        self.seconds += perf_counter() - start
        return (picks, x.cpu()) if return_features else picks

    def report(self):
        return {
            "source": "long1",
            "device": self.spatial.device,
            "epoch": self.row["epoch"],
            "calls": self.calls,
            "roots": self.n,
            "candidates": self.candidates,
            "lengths": dict(self.lengths),
            "changed": self.changed,
            "first": self.first,
            "seconds": self.seconds,
            "steps": dict(self.spatial.steps),
            "kinds": dict(self.spatial.kinds),
        }


if __name__ == "__main__":
    parity()
