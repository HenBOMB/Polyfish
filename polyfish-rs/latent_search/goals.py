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


def panels(count, seed):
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
        split = "test" if offset >= count * 3 // 4 else ("val" if i % 6 == 1 else "train")
        rows = []
        for number in seeds[offset : offset + size]:
            left, right = rng.sample(tribes, 2)
            rows.append(dict(seed=number, tribe1=left, tribe2=right))
        yield split, i, rows


def collect(folder, count, seed):
    checksum = arena.digest(PILOT)
    cfg = dict(arena.config("strategist", "might"), goal_forks=4)
    folder.mkdir(parents=True, exist_ok=False)
    suite = folder / "batch.json"
    for split, i, entries in panels(count, seed):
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
    save_json(folder / "collection.json", dict(count=count, seed=seed, sha=checksum, config=cfg))


def collection(folder):
    path = folder / "collection.json"
    if not path.is_file():
        raise ValueError("missing completed goal collection")
    info = json.loads(path.read_text())
    expected = {
        f"{split}_{i:03d}.json.gz": entries for split, i, entries in panels(info["count"], info["seed"])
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


def encode(model, roots):
    choices = [[b["orders"] for b in r["branches"]] for r in roots]
    data = proposals(model, [unpack(r["before"]) for r in roots], choices)
    branches = [b for r in roots for b in r["branches"]]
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


def load(folder, split, encoder, limit=None):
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
            parts.append(encode(encoder, roots))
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

    def forward(self, x, context, bias):
        g = self.context(context)
        h = self.local(x)
        h = F.silu(h + self.body(torch.cat((h, g[:, :, None, None].expand(-1, -1, 11, 11)), 1)))
        maps = self.tiles(h) + bias
        focus = x[:, 77:89].sum(1, keepdim=True)
        specific = (h * focus).sum((2, 3)) / focus.sum((2, 3)).clamp_min(1)
        pooled = torch.cat((g, h.mean((2, 3)), h.amax((2, 3)), specific), 1)
        change = self.read(pooled)
        score = self.value(torch.cat((pooled, change[:, :4]), 1)).squeeze(1)
        return maps, change[:, :4].contiguous(), change[:, 4:].contiguous(), score


def onehot(prior):
    return torch.cat([F.one_hot(p.long(), k) for p, k in zip(prior.unbind(1), WIDTHS)], -1).permute(
        0, 3, 1, 2
    )


def batch(data, index, device):
    b = {k: x[index].to(device) for k, x in data.items() if k not in ("seeds", "terminal", "actions", "base")}
    b["bias"] = onehot(data["prior"][index]).float().to(device) * 4
    return b


def forecast(model, b):
    return model(b["spatial"].float(), b["global"], b["bias"])


def objective(out, b):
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
    siblings = units(truth, truth[ref]) & visible & visible[ref]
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
    )


def selection(data, scores, margin=0.0, interval=False):
    result = data["result"].numpy()
    windows = groups(data)
    scores = np.asarray(scores)
    if scores.shape != result.shape or not np.isfinite(scores).all():
        raise ValueError("invalid goal scores")
    idx = np.array([a for a, b in windows])
    best = np.array([a + scores[a:b].argmax() for a, b in windows])
    pick = np.where(scores[best] > scores[idx] + margin, best, idx)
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


def position_features(maps, eco, tech, spatial):
    """Summarize the forecast without reading the played turn or its outcome."""
    fields = maps.split(WIDTHS, 1)
    visible = fields[7].softmax(1)[:, 1]
    own, enemy = (fields[3].softmax(1)[:, 1:] * visible[:, None]).unbind(1)
    city, rival = (fields[4].softmax(1)[:, 1:] * visible[:, None]).unbind(1)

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
            own * rival,
            enemy * city,
            own * rival * capital,
            enemy * city * capital,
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


def fit_value(features, data):
    """Fit relative game points within a root, giving each position equal weight."""
    x, y = [], []
    for a, b in groups(data):
        gain = data["result"][a:b] / 2
        x.append((features[a:b] - features[a:b].mean(0)) / math.sqrt(b - a))
        y.append((gain - gain.mean()) / math.sqrt(b - a))
    x, y = torch.cat(x).double(), torch.cat(y).double()
    scale = x.norm(dim=0).clamp_min(0.05 * math.sqrt(len(data["result"])))
    x = x / scale
    return (torch.linalg.solve(x.T @ x + torch.eye(x.shape[1]), x.T @ y) / scale).float()


def decode(out, b):
    maps, change, tech, value = out
    # Correct for the higher training weights on board edits and technology acquisitions.
    calibrated = maps + (math.log(5) / 4) * b["bias"]
    pred = torch.stack([x.argmax(1) for x in calibrated.split(WIDTHS, 1)], 1).byte()
    pred[:, 2:4] *= ((pred[:, 2] != 0) & (pred[:, 3] != 0))[:, None]
    economy = change + b["eco"]
    acquired = torch.maximum((tech - 4 - math.log(9)).sigmoid(), b["tech"])
    features = position_features(calibrated, economy, acquired, b["spatial"].float())
    return dict(
        pred=pred.cpu(),
        score=value.cpu(),
        economy=economy.cpu(),
        tech=(acquired > 0.5).cpu(),
        features=features.cpu(),
    )


@torch.no_grad()
def evaluate(model, data, device):
    model.eval()
    outputs, losses = [], []
    for ids in batches(data):
        b = batch(data, ids, device)
        out = forecast(model, b)
        losses.append(objective(out, b).cpu() * len(ids))
        outputs.append(decode(out, b))
    y = merge(outputs)
    report = layout(data, y["pred"])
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


def fit(model, train, valid, device, dest, epochs, lr, record, symmetry=False):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best = float("inf")
    stale = 0
    for epoch in range(epochs + 1):
        t = time.monotonic()
        train_loss = None
        if epoch:
            model.train()
            losses = []
            for ids in batches(train, shuffle=True):
                b = batch(train, ids, device)
                if symmetry:
                    k = random.randrange(4)
                    reflect = random.randrange(2)
                    for key in ("spatial", "bias", "target", "prior"):
                        tensor = torch.rot90(b[key], k, (2, 3))
                        b[key] = (tensor.flip(3) if reflect else tensor).contiguous()
                opt.zero_grad(set_to_none=True)
                loss = objective(forecast(model, b), b)
                loss[0].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.detach())
            train_loss = torch.stack(losses).mean(0).tolist()
        val, _ = evaluate(model, valid, device)
        target = val["losses"][0]
        if not math.isfinite(target):
            raise FloatingPointError("nonfinite validation loss")
        if target < best:
            best = target
            stale = 0
            torch.save(dict(weights=model.state_dict(), epoch=epoch, metrics=val, **record), dest / "best.pt")
        else:
            stale += 1
        entry = dict(epoch=epoch, train_loss=train_loss, validation=val, seconds=time.monotonic() - t)
        with (dest / "epochs.jsonl").open("a") as f:
            print(json.dumps(entry, allow_nan=False), file=f)
        print(
            epoch,
            round(entry["seconds"], 1),
            "loss",
            round(target, 4),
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
            metrics[key] = {k: v for k, v in result.items() if not k.startswith("sibling_")}
    return metrics


def calibrate(model, train, valid, output, device):
    _, trained = evaluate(model, train, device)
    coef = fit_value(trained["features"], train)
    scores = output["features"] @ coef
    sweep = [(m, selection(valid, scores, m)) for m in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 1e6)]
    margin, _ = max(sweep, key=lambda pair: (pair[1]["points_delta"], -pair[1]["switches"], -pair[0]))
    return coef, margin, sweep


def check_split(state, keys):
    if (set(state["train"]) | set(state["validation"])) & keys:
        raise ValueError("test maps overlap fitting or selection maps")


def confirm(path, folder, encoder, model, device, dest):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["encoder"] != arena.digest(CHECKPOINT):
        raise ValueError("action encoder changed")
    if state["collection"] != collection(folder)[0]:
        raise ValueError("goal collection changed")
    test, seeds = load(folder, "test", encoder)
    check_split(state, seeds)
    model.load_state_dict(state["weights"])
    metrics, y = evaluate(model, test, device)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=4135087)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--lr", type=float, default=0.002)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=int, metavar="MAPS")
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--test", type=Path)
    parser.add_argument("--symmetry", action="store_true")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if args.collect is not None:
        return collect(args.data, args.collect, args.seed)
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
    source, _ = collection(args.data)
    train, training_seeds = load(args.data, "train", encoder, args.limit)
    valid, validation_seeds = load(args.data, "val", encoder, args.limit)
    if training_seeds & validation_seeds:
        raise ValueError("map overlap")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["collection"] != source:
            raise ValueError("goal collection changed")
        if state["encoder"] != arena.digest(CHECKPOINT):
            raise ValueError("action encoder changed")
        if set(state["train"]) & validation_seeds or set(state["validation"]) & training_seeds:
            raise ValueError("checkpoint training and validation overlap")
        training_seeds.update(state["train"])
        validation_seeds.update(state["validation"])
        model.load_state_dict(state["weights"])
    record = dict(
        train=sorted(training_seeds),
        validation=sorted(validation_seeds),
        encoder=arena.digest(CHECKPOINT),
        collection=source,
    )
    print("copy", layout(valid, valid["base"]), flush=True)
    print("route", layout(valid, valid["prior"]), flush=True)
    state = fit(model, train, valid, device, args.output, args.epochs, args.lr, record, args.symmetry)
    model.load_state_dict(state["weights"])
    metrics, output = evaluate(model, valid, device)
    coef, margin, sweep = calibrate(model, train, valid, output, device)
    metrics.update(compare(valid, output, coef, margin), sweep=sweep)
    torch.save(dict(state, coef=coef, margin=margin), args.output / "selector.pt")
    print("selected", state["epoch"], metrics, flush=True)
    save_json(args.output / "validation.json", metrics)
    save_scores(args.output / "validation.pt", output, valid, coef, margin)


if __name__ == "__main__":
    main()
