"""Learn the visible outcome of a full set of orders from paired Strategist turns."""

import argparse
import gzip
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import PILOT, arena, load_seed_file
from .corpus import board
from .evaluate import ci
from .graph import BOARD, OBS, TECH_BEGIN, TECHS
from .observations import ECO_UNITS, FIELDS, labels, prepare
from .predictor import CHECKPOINT, Predictor
from .spatial import unpack

WIDTHS = [w for _, w, _ in FIELDS] + [2, 2]
SCALES = torch.tensor(ECO_UNITS)
ORDER_LIMIT = 7
TILE_CHANNELS = (*range(39), *range(43, 47), *range(54, 56))


def panels(count, seed, holdout=False):
    """Interleave training and validation batches, then reserve the last quarter for testing."""
    if count < 8:
        raise ValueError("need at least eight maps")
    rng = random.Random(seed)
    tribes = (
        "Imperius Bardur Oumaji Kickoo XinXi Zebasi AiMo Vengir Luxidoor Quetzali Hoodrick Yadakk".split()
    )
    seeds = rng.sample(range(1403000000, 1473000000), count)
    reserved = {arena.map_key(s) for s in load_seed_file()}
    if reserved.intersection(seeds):
        raise ValueError("map overlaps evaluation panel, change the seed")
    size = min(48, count // 8)
    for i, offset in enumerate(range(0, count, size)):
        split = "test" if holdout or offset >= count * 3 // 4 else ("val" if i % 6 == 1 else "train")
        rows = []
        for number in seeds[offset : offset + size]:
            left, right = rng.sample(tribes, 2)
            rows.append(dict(seed=number, tribe1=left, tribe2=right))
        yield split, i, rows


def collect(folder, count, seed, holdout=False):
    checksum = arena.digest(PILOT)
    cfg = dict(arena.config("strategist", "might"), goal_forks=4)
    folder.mkdir(parents=True, exist_ok=False)
    suite = folder / "batch.json"
    for split, i, entries in panels(count, seed, holdout):
        if arena.digest(PILOT) != checksum:
            raise ValueError("collector changed during collection")
        path = folder / f"{split}_{i:03d}.json.gz"
        suite.write_text(json.dumps(dict(seeds=entries)))
        data = arena.request(None, cfg, workers=12, games=len(entries), seed_file=suite)
        arena.check_games(data, "strategist", "might")
        games = data["games"]
        arena.paired_results(games, entries)
        arena.goal_fork_stats(games, 4)
        roots = [dict(seed=g["seed"], seat=g["seat"], **g["goal_fork"]) for g in games if "goal_fork" in g]
        payload = dict(sha=checksum, config=cfg, split=split, entries=entries, roots=roots)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", compresslevel=1) as f:
            json.dump(payload, f, separators=(",", ":"), allow_nan=False)
        tmp.replace(path)
        print(path.name, len(entries), "maps", len(roots), "roots", flush=True)
    suite.unlink()
    info = dict(count=count, seed=seed, sha=checksum, config=cfg)
    if holdout:
        info["holdout"] = True
    save_json(folder / "collection.json", info)


def collection(folder):
    path = folder / "collection.json"
    if not path.is_file():
        raise ValueError("missing completed goal collection")
    info = json.loads(path.read_text())
    expected = {
        f"{split}_{i:03d}.json.gz": entries
        for split, i, entries in panels(info["count"], info["seed"], info.get("holdout", False))
    }
    if {p.name for p in folder.glob("*.json.gz")} != set(expected):
        raise ValueError("incomplete or mixed goal collection")
    return info, expected


def outcome(frames):
    x = torch.from_numpy(np.stack([row[0] for row in frames])).float()
    tiles = board(x)
    cells = torch.stack((*labels(tiles), tiles[:, 10], tiles[:, 38]), 1)
    economy = torch.from_numpy(np.stack([row[1] for row in frames]))
    return cells.byte(), economy, x[:, TECH_BEGIN : OBS - 1]


def proposals(model, frames, choices):
    """Encode each visible root once and route the ordered assignments to source and target squares."""
    owners = torch.arange(len(frames)).repeat_interleave(torch.tensor([len(group) for group in choices]))
    orders = [orders for group in choices for orders in group]
    _, (h, z) = prepare(model, frames, "cpu")
    cells, economy, tech = outcome(frames)
    x = torch.from_numpy(np.stack([frame[0] for frame in frames])).float()
    tiles = board(x)
    h = h / 3
    spatial = torch.cat((h, tiles[:, TILE_CHANNELS]), 1)[owners]
    base = cells[owners]
    prior = base.clone()
    route = torch.zeros(len(orders), 46, BOARD)
    save = torch.zeros(len(orders), 128)
    for i, plan in enumerate(orders):
        for j, (kind, src, dst) in enumerate(plan):
            priority = (ORDER_LIMIT - j) / ORDER_LIMIT
            if kind == 4:
                save[i, dst] = priority
                continue
            route[i, kind, src] = 1
            route[i, kind + 6, dst] = 1
            route[i, 12, src] = priority
            route[i, 13, dst] = priority
            route[i, 14:, dst] = h[owners[i]].flatten(1)[:, src]
            if kind in (1, 2, 3) and src != dst:
                units = prior[i, 2:4].flatten(1)
                units[:, src] = 0
                units[:, dst] = base[i, 2:4].flatten(1)[:, src]
    return {
        "spatial": torch.cat((spatial, route.reshape(len(orders), -1, 11, 11)), 1).half(),
        "global": torch.cat((z[owners], economy[owners], tech[owners], save), 1),
        "prior": prior,
        "base": base,
        "eco": economy[owners],
        "tech": tech[owners],
    }


def action_targets(branches):
    """Whole-turn presence of action kinds, options and typed source/target squares."""
    spatial = np.zeros((len(branches), 18, BOARD), dtype=np.uint8)
    global_ = np.zeros((len(branches), 9 + 192), dtype=np.uint8)
    for i, branch in enumerate(branches):
        for kind, src, dst, option in branch["moves"]:
            if kind == 10:
                continue
            if not (1 <= kind <= 9 and 0 <= src <= BOARD and 0 <= dst <= BOARD and 0 <= option <= 192):
                raise ValueError("invalid action supervision")
            global_[i, kind - 1] = 1
            if option != 192:
                global_[i, 9 + option] = 1
            if src != BOARD:
                spatial[i, kind - 1, src] = 1
            if dst != BOARD:
                spatial[i, kind + 8, dst] = 1
    return dict(sites=torch.from_numpy(spatial).reshape(-1, 18, 11, 11), kinds=torch.from_numpy(global_))


def encode(model, roots, actions=False):
    choices = [[b["orders"] for b in r["branches"]] for r in roots]
    data = proposals(model, [unpack(r["before"]) for r in roots], choices)
    branches = [b for r in roots for b in r["branches"]]
    if actions:
        data.update(action_targets(branches))
    cells, eco, tech = outcome([unpack(b["after"]) for b in branches])
    data.update(
        target=cells,
        end_eco=eco,
        end_tech=tech,
        terminal=torch.tensor([b["terminal_action"] for b in branches]),
        actions=torch.tensor([len(b["moves"]) - int(not b["terminal_action"]) for b in branches]),
        result=torch.tensor([b["result"] for b in branches], dtype=torch.float),
        seeds=torch.tensor([r["seed"] for r in roots for b in r["branches"]]),
        slot=torch.tensor([i for group in choices for i in range(len(group))]),
    )
    return data


def merge(rows):
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def load(folder, split, encoder, limit=None, actions=False):
    info, expected = collection(folder)
    paths = sorted(folder.glob(f"{split}_*.json.gz"))[:limit]
    if not paths:
        raise ValueError(f"no {split} data")
    reserved = {arena.map_key(s) for s in load_seed_file()}
    seen, parts = set(), []
    for path in paths:
        with gzip.open(path) as f:
            payload = json.load(f)
        if any(payload[k] != info[k] for k in ("sha", "config")) or payload["entries"] != expected[path.name]:
            raise ValueError(f"collector, config or maps changed in {path}")
        keys = [arena.map_key(row["seed"]) for row in payload["entries"]]
        current = set(keys)
        if len(current) != len(keys) or current & (seen | reserved) or payload["split"] != split:
            raise ValueError(f"invalid maps in {path}")
        seen.update(current)
        roots = payload["roots"]
        if any(arena.map_key(r["seed"]) not in current for r in roots):
            raise ValueError("unregistered root")
        if roots:
            parts.append(encode(encoder, roots, actions))
    if not parts:
        raise ValueError("no goal forks")
    data = merge(parts)
    print(
        split,
        len(seen),
        "maps",
        int((data["slot"] == 0).sum()),
        "roots",
        len(data["slot"]),
        "branches",
        flush=True,
    )
    return data, seen


class ActionHead(nn.Module):
    """Training only. The live predictor uses neither the head nor its labels."""

    def __init__(self, width=48):
        super().__init__()
        self.sites = nn.Sequential(nn.Conv2d(width, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 18, 1))
        self.kinds = nn.Linear(width * 3 + 16, 9 + 192)

    def forward(self, h, pooled):
        return self.sites(h), self.kinds(pooled)


def action_loss(prediction, batch):
    sites, kinds = prediction

    def balanced(x, target, weight):
        y = target.float()
        w = 1 + (weight - 1) * y
        return F.binary_cross_entropy_with_logits(x, y, weight=w, reduction="sum") / w.sum()

    return (
        balanced(sites, batch["sites"], 40)
        + 0.5 * balanced(kinds[:, :9], batch["kinds"][:, :9], 1)
        + 0.5 * balanced(kinds[:, 9:], batch["kinds"][:, 9:], 12)
    )


class GoalPredictor(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(256 + 4 + TECHS + 128, 64), nn.SiLU(), nn.Linear(64, 16))
        self.local = nn.Conv2d(123, width, 1)
        self.body = nn.Sequential(
            nn.Conv2d(width + 16, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )
        self.tiles = nn.Conv2d(width, sum(WIDTHS), 1)
        self.read = nn.Sequential(nn.Linear(width * 3 + 16, 96), nn.SiLU(), nn.Linear(96, 4 + TECHS))
        self.value = nn.Sequential(
            nn.Linear(width * 3 + 16 + 4, 64), nn.SiLU(), nn.Dropout(0.02), nn.Linear(64, 1)
        )

    def forward(self, x, context, bias, actor=None):
        g = self.context(context)
        h = self.local(x)
        h = F.silu(h + self.body(torch.cat((h, g[:, :, None, None].expand(-1, -1, 11, 11)), 1)))
        maps = self.tiles(h) + bias
        focus = x[:, 77:89].sum(1, keepdim=True)
        specific = (h * focus).sum((2, 3)) / focus.sum((2, 3)).clamp_min(1)
        pooled = torch.cat((g, h.mean((2, 3)), h.amax((2, 3)), specific), 1)
        change = self.read(pooled)
        score = self.value(torch.cat((pooled, change[:, :4]), 1)).squeeze(1)
        result = maps, change[:, :4].contiguous(), change[:, 4:].contiguous(), score
        return result if actor is None else (result, actor(h, pooled))


def onehot(prior):
    return torch.cat([F.one_hot(p.long(), k) for p, k in zip(prior.unbind(1), WIDTHS)], -1).permute(
        0, 3, 1, 2
    )


def batch(data, index, device):
    b = {k: x[index].to(device) for k, x in data.items() if k not in ("seeds", "terminal", "actions", "base")}
    b["bias"] = onehot(data["prior"][index]).float().to(device) * 4
    return b


def forecast(model, b, actor=None):
    return model(b["spatial"].float(), b["global"], b["bias"], actor)


def contrast_loss(maps, cells, ref, prior=None):
    """Supervise both forecasts on actual changes and optionally on unfulfilled routes."""
    visible = cells[:, 7].bool()
    changed = (cells[:, 2:4] != cells[ref, 2:4]).any(1)
    if prior is not None:
        changed |= (prior[:, 2:4] != prior[ref, 2:4]).any(1)
    mask = changed & visible & visible[ref]
    errors = sum(
        F.cross_entropy(logits, cells[:, j], reduction="none")
        for j, logits in enumerate(maps.split(WIDTHS, 1)[2:4], 2)
    )
    return ((errors + errors[ref]) * mask).sum() / (2 * mask.sum().clamp_min(1))


def objective(out, b, contrast=0.0, include_routes=False):
    maps, change, tech, value = out
    losses = []
    cells = b["target"].long()
    for j, logits in enumerate(maps.split(WIDTHS, 1)):
        error = F.cross_entropy(logits, cells[:, j], reduction="none")
        weight = 1 + 4 * (cells[:, j] != b["prior"][:, j]).float()
        if j != 7:
            weight = weight * cells[:, 7]
        losses.append((error * weight).sum() / weight.sum().clamp_min(1))
    eco = F.smooth_l1_loss(change, b["end_eco"] - b["eco"], beta=0.05)
    tech_loss = F.binary_cross_entropy_with_logits(tech - 4, b["end_tech"], reduction="none")
    tech_loss = (tech_loss * (1 - b["tech"]) * (1 + 8 * b["end_tech"])).mean()
    ref = torch.arange(len(value), device=value.device) - b["slot"]
    diff = (b["result"] - b["result"][ref]) / 2
    ranking = ((value - value[ref] - diff).square() * (1 + 2 * diff.abs())).mean()
    loss = sum(losses) + 2 * eco + tech_loss + 0.6 * ranking
    if contrast:
        paired = contrast_loss(
            maps + (math.log(5) / 4) * b["bias"], cells, ref, b["prior"] if include_routes else None
        )
        return torch.stack((loss + contrast * paired, sum(losses), eco, tech_loss, ranking, paired))
    return torch.stack((loss, sum(losses), eco, tech_loss, ranking))


def groups(data):
    starts = torch.where(data["slot"] == 0)[0].tolist() + [len(data["slot"])]
    return list(zip(starts, starts[1:]))


def batches(data, shuffle=False, count=40):
    windows = groups(data)
    if shuffle:
        random.shuffle(windows)
    for i in range(0, len(windows), count):
        yield torch.tensor([j for a, b in windows[i : i + count] for j in range(a, b)])


def layout(data, pred):
    truth = data["target"]
    start = data["base"]
    visible = truth[:, 7].bool()
    known = start[:, 7].bool()
    different = pred != truth

    def exact(error, mask):
        return ~(error & mask).flatten(1).any(1)

    def mean(x):
        return float(x.float().mean()) if x.numel() else None

    def units(a, b):
        return (a[:, 2:4] != b[:, 2:4]).any(1)

    edit = units(start, truth) & visible
    changed = units(start, pred) & visible
    wrong = units(pred, truth)
    correct = int((edit & ~wrong).sum())
    revealed = (visible & ~known).flatten(1).any(1)
    board_error = different[:, :7].any(1)
    unit_exact = exact(wrong, visible)
    board_exact = exact(board_error, visible)
    ref = torch.arange(len(pred)) - data["slot"]
    common = visible & visible[ref]
    siblings = units(truth, truth[ref]) & common
    proposed = units(pred, pred[ref]) & common
    paired = int((siblings & ~wrong & ~wrong[ref]).sum())
    return dict(
        unit=mean(unit_exact),
        unit_known=mean(exact(wrong, known & visible)),
        unit_reveal=mean(unit_exact[revealed]),
        unit_no_reveal=mean(unit_exact[~revealed]),
        reveal_n=int(revealed.sum()),
        layout=mean(board_exact),
        layout_known=mean(exact(board_error, known & visible)),
        full_layout=mean(board_exact & exact(different[:, 7], torch.ones_like(visible))),
        city=mean(exact(different[:, 4], visible)),
        changed_cells=int(edit.sum()),
        recovered=correct / max(1, int(edit.sum())),
        precision=correct / max(1, int(changed.sum())),
        false_edits=int((changed & ~edit).sum()),
        sibling_cells=int(siblings.sum()),
        sibling_recovered=int((siblings & ~wrong).sum()) / max(1, int(siblings.sum())),
        paired_recall=paired / max(1, int(siblings.sum())),
        paired_precision=paired / max(1, int(proposed.sum())),
        paired_f1=2 * paired / max(1, int(siblings.sum() + proposed.sum())),
        false_differences=int((proposed & ~siblings).sum()),
    )


def choose_indices(windows, scores, margin):
    scores = np.asarray(scores)
    if scores.shape != (windows[-1][1],) or not np.isfinite(scores).all() or not 0 <= margin < math.inf:
        raise ValueError("invalid goal scores")
    idx = np.array([a for a, b in windows])
    best = np.array([a + scores[a:b].argmax() for a, b in windows])
    return idx, np.where(scores[best] > scores[idx] + margin, best, idx)


def selection(data, scores, margin=0.0, interval=False):
    result = data["result"].numpy()
    windows = groups(data)
    idx, pick = choose_indices(windows, scores, margin)
    base, chosen = result[idx], result[pick]
    delta = chosen - base
    oracle = np.array([result[a:b].max() for a, b in windows])
    mixed = oracle > np.array([result[a:b].min() for a, b in windows])
    uniform = np.array([result[a:b].mean() for a, b in windows])
    gain = delta / 2
    report = dict(
        roots=len(idx),
        switches=int((pick != idx).sum()),
        wdl=arena.wdl(chosen),
        control_wdl=arena.wdl(base),
        better_same_worse=arena.wdl(np.sign(gain)),
        mixed=int(mixed.sum()),
        mixed_best=int((mixed & (chosen == oracle)).sum()),
        mixed_control_best=int((mixed & (base == oracle)).sum()),
        opportunities=int((oracle > base).sum()),
        best_including_ties=int((oracle == chosen).sum()),
        mean_regret=float((oracle - chosen).mean() / 2),
        oracle_delta=float((oracle - base).mean() / 2),
        points_delta=float(gain.mean()),
        uniform_delta=float((uniform - base).mean() / 2),
    )
    if interval:
        report["map_ci"] = ci(gain, data["seeds"].numpy()[idx])
    return report


def position_features(maps, eco, tech, spatial, effects=False):
    """Summarize the forecast without reading the played turn or its outcome."""
    fields = maps.split(WIDTHS, 1)
    visible = fields[7].softmax(1)[:, 1]
    own, enemy = (fields[3].softmax(1)[:, 1:] * visible[:, None]).unbind(1)
    cities = fields[4].softmax(1)[:, 1:]
    city, rival = (cities * visible[:, None]).unbind(1)
    # Count one visibility event per tile for expected effects. Keep legacy value features unchanged.
    own_city, enemy_city = cities.unbind(1) if effects else (city, rival)

    def observed(channel):
        return spatial[:, 32 + TILE_CHANNELS.index(channel)]

    capital = observed(34)
    village = observed(43) * (observed(12) == 0)

    def near(x):
        return F.max_pool2d(x[:, None], 3, 1, 1).squeeze(1)

    positions = torch.stack(
        [
            own,
            enemy,
            city,
            rival,
            visible,
            own * enemy_city,
            enemy * own_city,
            own * enemy_city * capital,
            enemy * own_city * capital,
            own * village,
            own * near(village),
            own * near(rival),
            enemy * near(city),
            own * near(enemy),
            own * near(rival * capital),
            enemy * near(city * capital),
        ],
        dim=1,
    ).sum((2, 3))
    return torch.cat([positions, eco, tech.sum(1, keepdim=True)], 1)


def effect_errors(features, b):
    """Signed errors in the change from the original plan, plus a no-change baseline."""
    truth = b["target"]
    visible = truth[:, 7].bool()
    own = (truth[:, 3] == 1) & visible
    enemy = (truth[:, 3] == 2) & visible
    city = (truth[:, 4] == 1) & visible
    rival = (truth[:, 4] == 2) & visible
    village = (b["spatial"][:, 32 + TILE_CHANNELS.index(43)] > 0) & (
        b["spatial"][:, 32 + TILE_CHANNELS.index(12)] == 0
    )
    fields = [own, enemy, city, rival, visible, own & rival, enemy & city, own & village]
    counts = torch.stack(fields, 1).float().sum((2, 3))
    actual = torch.cat((counts, b["end_eco"][:, :2], b["end_tech"].sum(1, keepdim=True)), 1)
    forecast = torch.cat((features[:, :7], features[:, 9:10], features[:, 16:18], features[:, -1:]), 1)
    # One unit of error corresponds to five tiles of vision, five stars or one of any other quantity.
    scale = features.new_tensor([1, 1, 1, 1, 0.2, 1, 1, 1, ECO_UNITS[0] / 5, ECO_UNITS[1], 1])
    ref = torch.arange(len(features), device=features.device) - b["slot"]
    delta = (actual - actual[ref]) * scale
    return (forecast - forecast[ref]) * scale - delta, delta


def fit_value(features, data, regret=False):
    """Fit relative game points within a root, giving each position equal weight."""
    x, y = [], []
    for a, b in groups(data):
        gain = data["result"][a:b] / 2
        x.append((features[a:b] - features[a:b].mean(0)) / math.sqrt(b - a))
        y.append((gain - gain.mean()) / math.sqrt(b - a))
    x, y = torch.cat(x).double(), torch.cat(y).double()
    scale = x.norm(dim=0).clamp_min(0.05 * math.sqrt(len(data["result"])))
    x = x / scale
    coef = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1]), x.T @ y)
    if regret:
        # A pair contributes in proportion to the points forfeited by reversing its order.
        pairs = [(i, j, b - a) for a, b in groups(data) for i in range(a, b) for j in range(a, i)]
        if pairs:
            i, j, size = torch.tensor(pairs).T
            dx = (features[i] - features[j]).double() / scale
            gap = (data["result"][i] - data["result"][j]).double() / 2
            weight = gap.abs() / size.square()
            coef.requires_grad_()
            optimizer = torch.optim.LBFGS([coef], max_iter=40, line_search_fn="strong_wolfe")

            def closure():
                optimizer.zero_grad()
                cost = F.softplus(-gap.sign() * (dx @ coef) / 0.1)
                base = (x @ coef - y).square().sum() + coef.square().sum()
                loss = base + 0.4 * (weight * cost).sum()
                loss.backward()
                return loss

            optimizer.step(closure)
    return (coef.detach() / scale).float()


def position(out, b, effects=False):
    maps, change, tech, _ = out
    # Correct for the higher training weights on board edits and technology acquisitions.
    calibrated = maps + (math.log(5) / 4) * b["bias"]
    economy = change + b["eco"]
    acquired = torch.maximum((tech - 4 - math.log(9)).sigmoid(), b["tech"])
    features = position_features(calibrated, economy, acquired, b["spatial"].float(), effects)
    return features, calibrated, economy, acquired


def decode(out, b):
    features, calibrated, economy, acquired = position(out, b)
    pred = torch.stack([x.argmax(1) for x in calibrated.split(WIDTHS, 1)], 1).byte()
    pred[:, 2:4] *= ((pred[:, 2] != 0) & (pred[:, 3] != 0))[:, None]
    return dict(
        pred=pred.cpu(),
        score=out[-1].cpu(),
        economy=economy.cpu(),
        tech=(acquired > 0.5).cpu(),
        features=features.cpu(),
        effects=position_features(calibrated, economy, acquired, b["spatial"].float(), effects=True).cpu(),
    )


class GoalSelector:
    def __init__(self, path, seeds):
        state = torch.load(path, map_location="cpu", weights_only=True)
        check_split(state, {arena.map_key(s) for s in seeds})
        if state["encoder"] != arena.digest(CHECKPOINT):
            raise ValueError("action encoder changed")
        torch.set_num_threads(4)
        self.encoder = Predictor(CHECKPOINT).s.model
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = GoalPredictor().eval()
        self.model.load_state_dict(state["weights"])
        self.model.to(self.device)
        self.coef, self.margin = state["coef"], state["margin"]
        self.calls = self.roots = self.branches = self.switches = 0

    @torch.inference_mode()
    def choose(self, rows, with_scores=False):
        if with_scores:
            raise ValueError("goal selection returns indices only")
        choices = [row["choices"] for row in rows]
        data = proposals(self.encoder, [unpack(row) for row in rows], choices)
        offsets = np.cumsum([0] + [len(c) for c in choices])
        windows = list(zip(offsets[:-1], offsets[1:]))
        features = []
        for i in range(0, offsets[-1], 256):
            b = batch(data, slice(i, i + 256), self.device)
            features.append(position(forecast(self.model, b), b)[0].cpu())
        scores = torch.cat(features) @ self.coef
        starts, picks = choose_indices(windows, scores, self.margin)
        self.calls += 1
        self.roots += len(rows)
        self.branches += len(scores)
        self.switches += int((picks != starts).sum())
        return (picks - starts).tolist()

    def report(self):
        return dict(device=self.device, calls=self.calls, roots=self.roots,
                    branches=self.branches, switches=self.switches, margin=self.margin)


@torch.no_grad()
def evaluate(model, data, device, contrast=0.0, include_routes=False, actor=None):
    model.eval()
    outputs, losses, aux = [], [], []
    if actor is not None:
        actor.eval()
    for ids in batches(data):
        b = batch(data, ids, device)
        out = forecast(model, b, actor)
        if actor is not None:
            out, predictions = out
            aux.append(action_loss(predictions, b).cpu() * len(ids))
        losses.append(objective(out, b, contrast, include_routes).cpu() * len(ids))
        outputs.append(decode(out, b))
    y = merge(outputs)
    report = layout(data, y["pred"])
    effects = torch.stack(effect_errors(y["effects"], data))
    error, zero = effects.square().sum(1) / (data["slot"] > 0).sum().clamp_min(1)
    report["effect_mse"] = float(error.mean())
    report["effect_zero_mse"] = float(zero.mean())
    report["effect_errors"] = error.tolist()
    if aux:
        report["action_loss"] = float(sum(aux) / len(data["slot"]))
    report["economy_copy_mae"] = ((data["eco"] - data["end_eco"]).abs() * SCALES).mean(0).tolist()
    report["tech_copy_exact"] = float((data["tech"] == data["end_tech"]).all(1).float().mean())
    report.update(
        losses=(sum(losses) / len(data["slot"])).tolist(),
        economy_mae=((y["economy"] - data["end_eco"]).abs() * SCALES).mean(0).tolist(),
        tech_exact=float((y["tech"] == data["end_tech"]).all(1).float().mean()),
        terminal=int(data["terminal"].sum()),
        mean_actions=float(data["actions"].float().mean()),
        branches=len(data["slot"]),
        selection=selection(data, y["score"]),
    )
    return report, y


def save_json(path, row):
    path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


def fit(model, train, valid, device, dest, epochs, lr, record, symmetry=False, actor=None):
    contrast = record.get("contrast", 0.0)
    include_routes = record.get("include_routes", False)
    effect_weight = record.get("effect_weight", 0.0)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    if actor is not None:
        opt.add_param_group(dict(params=actor.parameters(), lr=5 * lr))
        params.extend(actor.parameters())
    best = float("inf")
    stale = 0
    for epoch in range(epochs + 1):
        t = time.monotonic()
        train_loss = None
        if epoch:
            model.train()
            if actor is not None:
                actor.train()
            losses = []
            for ids in batches(train, shuffle=True):
                b = batch(train, ids, device)
                if symmetry:
                    k = random.randrange(4)
                    reflect = random.randrange(2)
                    for key in ("spatial", "bias", "target", "prior", "sites"):
                        if key not in b:
                            continue
                        tensor = torch.rot90(b[key], k, (2, 3))
                        b[key] = (tensor.flip(3) if reflect else tensor).contiguous()
                opt.zero_grad(set_to_none=True)
                out = forecast(model, b, actor)
                if actor is not None:
                    out, predictions = out
                loss = objective(out, b, contrast, include_routes)
                total = loss[0]
                if effect_weight:
                    errors, _ = effect_errors(position(out, b, effects=True)[0], b)
                    effect = errors.square().mean(1).sum() / (b["slot"] > 0).sum().clamp_min(1)
                    total = total + effect_weight * effect
                    loss = torch.cat((loss, effect[None]))
                if actor is not None:
                    auxiliary = action_loss(predictions, b)
                    total = total + record["actor_weight"] * auxiliary
                    loss = torch.cat((loss, auxiliary[None]))
                total.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(loss.detach())
            train_loss = torch.stack(losses).mean(0).tolist()
        val, _ = evaluate(model, valid, device, contrast, include_routes, actor)
        validation_total = (
            val["losses"][0] + record.get("actor_weight", 0) * val.get("action_loss", 0)
            + effect_weight * val["effect_mse"]
        )
        target = {"loss": validation_total, "paired": -val["paired_f1"], "effect": val["effect_mse"]}[
            record.get("select_by", "loss")
        ]
        if not all(math.isfinite(x) for x in (*val["losses"], val.get("action_loss", 0), val["effect_mse"], target)):
            raise FloatingPointError("nonfinite validation loss")
        if target < best:
            best = target
            stale = 0
            state = dict(weights=model.state_dict(), epoch=epoch, metrics=val, **record)
            if actor is not None:
                state["actor"] = actor.state_dict()
            torch.save(state, dest / "best.pt")
        else:
            stale += 1
        entry = dict(epoch=epoch, train_loss=train_loss, validation=val, seconds=time.monotonic() - t)
        entry["validation_total"] = validation_total
        if train_loss is not None:
            if actor is not None:
                entry["train_action_loss"] = train_loss.pop()
            if effect_weight:
                entry["train_effect_loss"] = train_loss.pop()
            entry["train_total"] = (
                train_loss[0] + record.get("actor_weight", 0) * entry.get("train_action_loss", 0)
                + effect_weight * entry.get("train_effect_loss", 0)
            )
        with (dest / "epochs.jsonl").open("a") as f:
            print(json.dumps(entry, allow_nan=False), file=f)
        print(
            epoch,
            round(entry["seconds"], 1),
            "loss",
            round(val["losses"][0], 4),
            "unit",
            round(val["unit"], 3),
            "known",
            round(val["unit_known"], 3),
            "layout",
            round(val["layout"], 3),
            "edits",
            round(val["recovered"], 3),
            "precision",
            round(val["precision"], 3),
            "paired_f1",
            round(val["paired_f1"], 4),
            "effect",
            round(val["effect_mse"], 5),
            "rank",
            val["selection"]["better_same_worse"],
            "*" if stale == 0 else "",
            flush=True,
        )
        if stale == 2:
            for group in opt.param_groups:
                group["lr"] *= 0.35
        if stale >= 4:
            break
    return torch.load(dest / "best.pt", map_location="cpu", weights_only=True)


def compare(data, y, coef, margin):
    scores = y["features"] @ coef
    control = torch.arange(len(scores)) - data["slot"]
    metrics = {
        "copy": layout(data, data["base"]),
        "route": layout(data, data["prior"]),
        "repeat_control_forecast": layout(data, y["pred"][control]),
        "value": selection(data, scores, interval=True),
        "policy": selection(data, scores, margin, interval=True),
        "margin": margin,
    }
    for key, mask in (("control", data["slot"] == 0), ("alternative", data["slot"] > 0)):
        if mask.any():
            subset = {k: data[k][mask] for k in ("base", "target")}
            subset["slot"] = torch.zeros_like(data["slot"][mask])
            result = layout(subset, y["pred"][mask])
            metrics[key] = {
                k: v for k, v in result.items()
                if not k.startswith(("sibling_", "paired_")) and k != "false_differences"
            }
    return metrics


def calibrate(model, train, valid, output, device, regret=False):
    _, trained = evaluate(model, train, device)
    coef = fit_value(trained["features"], train, regret)
    scores = output["features"] @ coef
    sweep = [(m, selection(valid, scores, m)) for m in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 1e6)]
    margin, _ = max(sweep, key=lambda pair: (pair[1]["points_delta"], -pair[1]["switches"], -pair[0]))
    return coef, margin, sweep


def check_split(state, keys):
    if (set(state["train"]) | set(state["validation"]) | set(state.get("prior_maps", []))) & keys:
        raise ValueError("test maps overlap fitting or selection maps")


def evaluate_checkpoint(state, model, data, device):
    return evaluate(model, data, device, state.get("contrast", 0.0), state.get("include_routes", False))


def confirm(path, folder, encoder, model, device, dest):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["encoder"] != arena.digest(CHECKPOINT):
        raise ValueError("action encoder changed")
    source = state["collection"]
    info, expected = collection(folder)
    if info != source:
        if not info.get("holdout") or any(info[k] != source[k] for k in ("sha", "config")):
            raise ValueError("goal collection changed")
        original = {row["seed"] for _, _, rows in panels(source["count"], source["seed"]) for row in rows}
        if original.intersection(row["seed"] for rows in expected.values() for row in rows):
            raise ValueError("fresh confirmation overlaps original collection")
    test, seeds = load(folder, "test", encoder)
    check_split(state, seeds)
    model.load_state_dict(state["weights"])
    metrics, y = evaluate_checkpoint(state, model, test, device)
    metrics.update(
        compare(test, y, state["coef"], state["margin"]), maps=len(seeds), checkpoint=arena.digest(path)
    )
    print(json.dumps(metrics, allow_nan=False))
    dest.mkdir(parents=True, exist_ok=False)
    save_json(dest / "test.json", metrics)
    save_scores(dest / "test.pt", y, test, state["coef"], state["margin"])


def save_scores(path, output, data, coef, margin):
    torch.save(
        dict(
            selector_scores=output["features"] @ coef,
            head_scores=output["score"],
            margin=margin,
            result=data["result"],
            slot=data["slot"],
            seeds=data["seeds"],
        ),
        path,
    )


def transfer_maps(old, source, expected, prior, compatible):
    if old["config"] != source["config"]:
        raise ValueError("goal collection configuration changed")
    if old["sha"] != source["sha"] and compatible != old["sha"]:
        raise ValueError("verify collector compatibility and pass the original --compatible-collector SHA")
    prior.update(r["seed"] for _, _, rows in panels(old["count"], old["seed"]) for r in rows)
    if prior.intersection(r["seed"] for rows in expected.values() for r in rows):
        raise ValueError("transfer maps overlap prior collection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=4135087)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--contrast", type=float, default=0.0, help="weight on paired unit forecasts")
    parser.add_argument("--regret", action="store_true", help="train the position value on all order pairs")
    parser.add_argument("--actor-weight", type=float, default=0.0, help="training-only action supervision")
    parser.add_argument("--effect-weight", type=float, default=0.0, help="predict relative position changes")
    parser.add_argument("--select-by", choices=("loss", "paired", "effect"), default="loss")
    parser.add_argument("--include-routes", action="store_true", help="also contrast unrealized route changes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=int, metavar="MAPS")
    mode.add_argument("--holdout", type=int, metavar="MAPS", help="collect a fresh test-only panel")
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--init", type=Path, help="transfer a checkpoint to a fresh, disjoint collection")
    parser.add_argument("--compatible-collector", help="verified original collector SHA for --init")
    mode.add_argument("--test", type=Path)
    parser.add_argument("--symmetry", action="store_true")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if args.compatible_collector and not args.init:
        parser.error("--compatible-collector requires --init")
    if not math.isfinite(args.effect_weight) or args.effect_weight < 0:
        parser.error("--effect-weight must be finite and nonnegative")
    if not math.isfinite(args.actor_weight) or args.actor_weight < 0:
        parser.error("--actor-weight must be finite and nonnegative")
    if not math.isfinite(args.contrast) or args.contrast < 0:
        parser.error("--contrast must be finite and nonnegative")
    if args.include_routes and not args.contrast:
        parser.error("--include-routes requires --contrast")
    if args.collect is not None:
        return collect(args.data, args.collect, args.seed)
    if args.holdout is not None:
        return collect(args.data, args.holdout, args.seed, holdout=True)
    if args.output is None:
        parser.error("provide a new --output directory for training or evaluation")
    random.seed(78032)
    torch.manual_seed(78032)
    torch.set_num_threads(4)
    device = args.device
    encoder = Predictor(CHECKPOINT).s.model
    model = GoalPredictor().to(device)
    if args.test:
        return confirm(args.test, args.data, encoder, model, device, args.output)
    source, expected = collection(args.data)
    with torch.random.fork_rng(devices=[]):
        actor = ActionHead().to(device) if args.actor_weight else None
    train, training_seeds = load(args.data, "train", encoder, args.limit, actor is not None)
    valid, validation_seeds = load(args.data, "val", encoder, args.limit, actor is not None)
    if training_seeds & validation_seeds:
        raise ValueError("map overlap")
    prior = set()
    if args.resume or args.init:
        state = torch.load(args.resume or args.init, map_location="cpu", weights_only=True)
        prior.update(state.get("prior_maps", []))
        if args.init:
            transfer_maps(state["collection"], source, expected, prior, args.compatible_collector)
        elif state["collection"] != source:
            raise ValueError("goal collection changed")
        if state["encoder"] != arena.digest(CHECKPOINT):
            raise ValueError("action encoder changed")
        if set(state["train"]) & validation_seeds or set(state["validation"]) & training_seeds:
            raise ValueError("checkpoint training and validation overlap")
        training_seeds.update(state["train"])
        validation_seeds.update(state["validation"])
        model.load_state_dict(state["weights"])
        if actor is not None and "actor" in state:
            actor.load_state_dict(state["actor"])
        elif args.resume and actor is not None and state.get("actor_weight"):
            raise ValueError("resume the training-only action head from best.pt, not selector.pt")
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(
        compatible_collector=args.compatible_collector,
        parent=arena.digest(args.resume or args.init) if args.resume or args.init else None,
        train=sorted(training_seeds),
        validation=sorted(validation_seeds),
        encoder=arena.digest(CHECKPOINT),
        collection=source,
        contrast=args.contrast,
        regret=args.regret,
        include_routes=args.include_routes,
        actor_weight=args.actor_weight,
        effect_weight=args.effect_weight,
        select_by=args.select_by,
        prior_maps=sorted(prior),
    )
    print("copy", layout(valid, valid["base"]), flush=True)
    print("route", layout(valid, valid["prior"]), flush=True)
    state = fit(model, train, valid, device, args.output, args.epochs, args.lr, record, args.symmetry, actor)
    state.pop("actor", None)
    model.load_state_dict(state["weights"])
    metrics, output = evaluate_checkpoint(state, model, valid, device)
    coef, margin, sweep = calibrate(model, train, valid, output, device, args.regret)
    metrics.update(compare(valid, output, coef, margin), sweep=sweep)
    torch.save(dict(state, coef=coef, margin=margin), args.output / "selector.pt")
    print("selected", state["epoch"], metrics, flush=True)
    save_json(args.output / "validation.json", metrics)
    save_scores(args.output / "validation.pt", output, valid, coef, margin)


if __name__ == "__main__":
    main()
