#!/usr/bin/env python3
"""Offline value lab (EXP_VALUE_001).

Trains and grades value heads on the Greedy-vs-Greedy corpus written by the
`value_corpus` binary, with no MCTS and no pod in the loop:

    ./target/release/value_corpus --games 24000 --seed 1000000 --out-dir value_runs/train
    ./target/release/value_corpus --games 6000 --seed 9000000 --sample-rate 0.5 --out-dir value_runs/test
    python value_lab.py info  --data value_runs/test
    python value_lab.py train --train value_runs/train --test value_runs/test --out value_runs/j2 --opp score
    python value_lab.py eval  --train value_runs/train --test value_runs/test --checkpoint value_runs/j2.safetensors

A judge is graded on one question: at the start of a turn, does its sign name
the side that goes on to win? The reference is the score-leader rule, and the
registered population is games that ended by elimination (see EXP_VALUE_001 in
hypothesis_driven_improvements.md).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

SPATIAL_CHANNELS = 142
MAP_SIZE = 11
SPATIAL_LEN = SPATIAL_CHANNELS * MAP_SIZE * MAP_SIZE
PLAYER_DIM = 16
KIND_TURN_START = 0
KIND_MID_TURN = 1
# Turn window of the registered primary metric.
PRIMARY_TURNS = tuple(range(6, 26))
# Which opponent scalars each --opp mode appends to the 16 player scalars.
OPP_MODES = {"none": (), "score": ("score",), "all": ("score", "cities", "units", "spt", "techs")}
# Keys the bilinear policy head adds; a checkpoint without them takes Rust's legacy policy path.
EBM_KEYS = (
    "p_src_proj.weight", "p_src_proj.bias", "p_tgt_proj.weight", "p_tgt_proj.bias",
    "p_macro_proj.weight", "p_macro_proj.bias", "p_opt_emb",
)
VALUE_KEYS = ("v_spatial_conv.", "v_fc1.", "v_fc2.", "v_win.")
# Columns this file reads by name; `value_corpus.rs` owns the layout and
# tests/test_value_lab.py checks the two against each other.
_STATS = ("score", "units", "cities", "spt", "techs", "stars")
REQUIRED_COLUMNS = {
    "meta": ("turn", "kind") + tuple(f"{side}_{s}" for s in _STATS for side in ("my", "opp")),
    "result": ("elim", "decisive", "my_final_score", "opp_final_score",
               "my_capital_lost_turn", "opp_capital_lost_turn"),
    "opp": OPP_MODES["all"],
}


class Corpus:
    """One or more shards, concatenated. Spatial features stay sparse (CSR)."""

    def __init__(self, arrays, columns):
        self.sp_ptr = arrays["sp_ptr"]
        self.sp_idx = arrays["sp_idx"]
        self.sp_val = arrays["sp_val"]
        self.player = arrays["player"]
        self.opp = arrays["opp"]
        self.meta = arrays["meta"]
        self.result = arrays["result"]
        self.seed = arrays["seed"]
        self.columns = columns

    def __len__(self):
        return int(self.seed.shape[0])

    def m(self, name):
        return self.meta[:, self.columns["meta"].index(name)]

    def r(self, name):
        return self.result[:, self.columns["result"].index(name)]

    def o(self, name):
        return self.opp[:, self.columns["opp"].index(name)]

    def subset(self, rows):
        """Row subset as a new Corpus (re-packs the sparse arrays)."""
        rows = np.asarray(rows, dtype=np.int64)
        starts, ends = self.sp_ptr[rows], self.sp_ptr[rows + 1]
        offs = _ranges(starts, ends)
        ptr = np.zeros(len(rows) + 1, dtype=np.int64)
        np.cumsum(ends - starts, out=ptr[1:])
        return Corpus(
            {
                "sp_ptr": ptr, "sp_idx": self.sp_idx[offs], "sp_val": self.sp_val[offs],
                "player": self.player[rows], "opp": self.opp[rows], "meta": self.meta[rows],
                "result": self.result[rows], "seed": self.seed[rows],
            },
            self.columns,
        )


def _ranges(starts, ends):
    """Concatenation of arange(s, e) for every (s, e), without a Python loop."""
    lens = ends - starts
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    base = starts - (np.cumsum(lens) - lens)
    return np.repeat(base, lens) + np.arange(total, dtype=np.int64)


def load_corpus(path, max_games=None):
    """Load every `value_*.safetensors` shard under `path`.

    `max_games` keeps the samples of the first N game seeds only (the data-volume arm).
    """
    from safetensors import safe_open
    from safetensors.numpy import load_file

    files = sorted(glob.glob(os.path.join(path, "value_*.safetensors")))
    if not files:
        raise SystemExit(f"no value_*.safetensors shards under {path!r}")
    parts, columns, offset = [], None, 0
    for f in files:
        with safe_open(f, "np") as handle:
            md = json.loads((handle.metadata() or {}).get("value_corpus", "{}"))
        if md.get("schema") != "value_corpus/1":
            raise SystemExit(f"{f}: unknown schema {md.get('schema')!r}")
        if int(md["spatial_len"]) != SPATIAL_LEN:
            raise SystemExit(f"{f}: spatial_len {md['spatial_len']} != {SPATIAL_LEN} (feature layout changed)")
        cols = {k: list(md[f"{k}_columns"]) for k in ("meta", "result", "opp")}
        for group, names in REQUIRED_COLUMNS.items():
            absent = [n for n in names if n not in cols[group]]
            if absent:
                raise SystemExit(f"{f}: {group} columns {absent} are missing (written by an older value_corpus?)")
        if columns is None:
            columns = cols
        elif cols != columns:
            raise SystemExit(f"{f}: column layout differs from {files[0]}")
        a = load_file(f)
        a["sp_ptr"] = a["sp_ptr"].astype(np.int64)
        parts.append((a, offset))
        offset += int(a["sp_ptr"][-1])
    arrays = {
        k: np.concatenate([a[k] for a, _ in parts])
        for k in ("sp_idx", "sp_val", "player", "opp", "meta", "result", "seed")
    }
    arrays["sp_ptr"] = np.concatenate(
        [np.zeros(1, dtype=np.int64)] + [a["sp_ptr"][1:] + off for a, off in parts]
    )
    corpus = Corpus(arrays, columns)
    if max_games is not None:
        keep = np.sort(np.unique(corpus.seed))[:max_games]
        corpus = corpus.subset(np.nonzero(np.isin(corpus.seed, keep))[0])
    return corpus


def labels(corpus, kind):
    """Value target per sample, from the mover's point of view.

    elim:    +1 eliminated the opponent (took every city), -1 was eliminated, 0 neither.
    capital: `elim`, and where nobody was eliminated, +1 if only the opponent's
             starting capital fell (or fell first), -1 for the mirror, 0 otherwise.
    code:    self_play.rs `outcome_for` without shaping or mirror blend:
             +-1 on elimination, clamp(3 * (my - opp) / (my + opp)) at the cap.
    win:     the arena's adjudication: elimination, else the higher final score.
    """
    elim = corpus.r("elim").astype(np.float32)
    if kind == "elim":
        return elim
    decisive = corpus.r("decisive") != 0
    if kind == "capital":
        mine = corpus.r("my_capital_lost_turn")
        theirs = corpus.r("opp_capital_lost_turn")
        # A capital that never fell (-1) outlasts one that did; two that fell compare by turn.
        never = np.iinfo(np.int32).max
        first = np.sign(np.where(mine < 0, never, mine).astype(np.int64) - np.where(theirs < 0, never, theirs))
        return np.where(decisive, elim, first).astype(np.float32)
    my = corpus.r("my_final_score").astype(np.float32)
    opp = corpus.r("opp_final_score").astype(np.float32)
    if kind == "code":
        total = my + opp
        margin = np.where(total > 0, np.clip(3.0 * (my - opp) / np.maximum(total, 1.0), -1.0, 1.0), 0.0)
        return np.where(decisive, elim, margin).astype(np.float32)
    if kind == "win":
        return np.where(decisive, elim, np.sign(my - opp)).astype(np.float32)
    raise ValueError(f"unknown label {kind!r}")


def player_inputs(corpus, opp_mode):
    """The 16 own-side scalars, plus the opponent scalars `opp_mode` allows."""
    extra = [corpus.o(name)[:, None] for name in OPP_MODES[opp_mode]]
    return np.concatenate([corpus.player] + extra, axis=1).astype(np.float32)


def dense_batch(corpus, rows):
    """[B, 142, 11, 11] float32 tensor for `rows`, rebuilt from the sparse arrays."""
    import torch

    rows = np.asarray(rows, dtype=np.int64)
    starts, ends = corpus.sp_ptr[rows], corpus.sp_ptr[rows + 1]
    offs = _ranges(starts, ends)
    row_of = np.repeat(np.arange(len(rows), dtype=np.int64), ends - starts)
    x = torch.zeros(len(rows), SPATIAL_LEN)
    x[torch.from_numpy(row_of), torch.from_numpy(corpus.sp_idx[offs].astype(np.int64))] = torch.from_numpy(
        corpus.sp_val[offs]
    )
    return x.view(len(rows), SPATIAL_CHANNELS, MAP_SIZE, MAP_SIZE)


# ----------------------------------------------------------------------------
# Network: train.py's PolyZeroNet, value path only.
# ----------------------------------------------------------------------------

def trunk_forward(model, spatial, player):
    """train.py `PolyZeroNet.forward` up to the attended trunk."""
    b = spatial.size(0)
    x = model.relu(model.gn1(model.conv1(spatial)))
    for block in model.res_blocks:
        x = block(x)
    spatial_tokens = x.flatten(2).transpose(1, 2)
    tokens = player.unsqueeze(-1) * model.player_feature_embeddings.unsqueeze(0)
    tokens = tokens + model.player_pos_embeddings.unsqueeze(0)
    tokens = model.player_relu(model.player_fc(tokens))
    attended = model.cross_attention(spatial_tokens, tokens)
    return attended.transpose(1, 2).view(b, model.filters, model.map_height, model.map_width)


def value_head(model, x):
    """train.py's dual-path value head; `test_value_lab` pins it to the original."""
    import torch

    feat = torch.cat([model.v_spatial_conv(x).flatten(1), x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
    return model.v_win(model.relu(model.v_fc2(model.relu(model.v_fc1(feat)))))


def build_model(opp_mode, init=None):
    """PolyZeroNet with 16 + k player scalars, optionally loaded from `init`."""
    import train
    from safetensors.torch import load_file

    dim = PLAYER_DIM + len(OPP_MODES[opp_mode])
    model = train.PolyZeroNet(SPATIAL_CHANNELS, dim, MAP_SIZE, MAP_SIZE)
    init_keys = None
    if init:
        ckpt = {k: v.float() for k, v in load_file(init).items()}
        init_keys = set(ckpt)
        ckpt, migrations = train._migrate_checkpoint(ckpt, model, dim)
        for line in migrations:
            print(f"  init migration: {line}")
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        hard = [k for k in missing if not k.startswith("v_ownership.")]
        if hard or unexpected:
            raise SystemExit(f"{init}: state_dict mismatch: missing={hard} unexpected={list(unexpected)}")
    return model.to(train.DEVICE), init_keys


def predict(model, corpus, opp_mode, batch_size=1024):
    """Raw `v_win` for every sample of `corpus`."""
    import torch
    import train

    players = player_inputs(corpus, opp_mode)
    out = np.zeros(len(corpus), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(corpus), batch_size):
            rows = np.arange(i, min(i + batch_size, len(corpus)))
            x = dense_batch(corpus, rows).to(train.DEVICE)
            p = torch.from_numpy(players[rows]).to(train.DEVICE)
            out[rows] = value_head(model, trunk_forward(model, x, p)).squeeze(1).float().cpu().numpy()
    return out


# ----------------------------------------------------------------------------
# Grading
# ----------------------------------------------------------------------------

def truth_and_mask(corpus, population):
    """(winner sign per sample, rows that count) for a grading population.

    elim:    games that ended by elimination (the registered population).
    capital: those, plus games where a starting capital fell without an elimination.
    all:     every game, by the arena's adjudication; exact score ties are dropped.
    """
    if population == "elim":
        return corpus.r("elim").astype(np.float32), corpus.r("decisive") != 0
    if population == "capital":
        truth = labels(corpus, "capital")
        return truth, truth != 0
    if population == "all":
        truth = labels(corpus, "win")
        return truth, truth != 0
    raise ValueError(f"unknown population {population!r}")


def credit(scores, truth):
    """1 where the judge's sign names the winner, 0.5 where it abstains (exact 0)."""
    s = np.sign(scores)
    return np.where(s == 0, 0.5, (s == np.sign(truth)).astype(np.float32)).astype(np.float32)


def grade(corpus, judges, population="elim", kind=KIND_TURN_START, turns=PRIMARY_TURNS,
          reference="B0 score", compare=(), n_boot=1000, seed=0):
    """Per-turn and turn-averaged accuracy of every judge on the same positions.

    Intervals come from resampling GAMES, since positions of one game are not
    independent. `compare` lists extra (a, b) judge pairs to difference, beyond
    every judge against `reference`. Returns a JSON-ready dict.
    """
    truth, counted = truth_and_mask(corpus, population)
    rows = np.nonzero(counted & (corpus.m("kind") == kind) & np.isin(corpus.m("turn"), turns))[0]
    turn = corpus.m("turn")[rows]
    games, game_of = np.unique(corpus.seed[rows], return_inverse=True)
    t_of = np.searchsorted(np.asarray(turns), turn)
    G, T = len(games), len(turns)

    counts = np.zeros((G, T))
    np.add.at(counts, (game_of, t_of), 1.0)
    sums = {}
    for name, scores in judges.items():
        s = np.zeros((G, T))
        np.add.at(s, (game_of, t_of), credit(scores[rows], truth[rows]))
        sums[name] = s

    def macro(s, c):
        used = c > 0
        return float((s[used] / c[used]).mean()) if used.any() else float("nan")

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, max(G, 1), size=(n_boot, max(G, 1))) if G else np.zeros((0, 0), dtype=np.int64)
    boot = {name: np.zeros(len(draws)) for name in judges}
    for b, d in enumerate(draws):
        c = counts[d].sum(0)
        for name in judges:
            boot[name][b] = macro(sums[name][d].sum(0), c)

    def interval(x):
        x = x[~np.isnan(x)]
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2

    total = counts.sum(0)
    report = {
        "population": population, "kind": int(kind), "turns": [int(t) for t in turns],
        "games": int(G), "positions": int(len(rows)), "n_by_turn": [int(n) for n in total],
        "reference": reference, "judges": {},
    }
    for name in judges:
        s = sums[name].sum(0)
        entry = {
            "accuracy": macro(s, total),
            "ci95": interval(boot[name]),
            "by_turn": [float(a / n) if n else None for a, n in zip(s, total)],
        }
        if reference in judges and name != reference:
            entry["vs_reference"] = entry["accuracy"] - macro(sums[reference].sum(0), total)
            entry["vs_reference_ci95"] = interval(boot[name] - boot[reference])
        report["judges"][name] = entry
    report["pairs"] = {}
    for a, b in compare:
        if a in judges and b in judges:
            report["pairs"][f"{a} - {b}"] = {
                "difference": macro(sums[a].sum(0), total) - macro(sums[b].sum(0), total),
                "ci95": interval(boot[a] - boot[b]),
            }
    return report


def _logistic(x_train, y_train, x_test, iters=400, lr=0.3, l2=1.0):
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-9
    a, b = (x_train - mu) / sd, (x_test - mu) / sd
    w, bias = np.zeros(a.shape[1]), 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(a @ w + bias)))
        w -= lr * (a.T @ (p - y_train) / len(y_train) + l2 * w / len(y_train))
        bias -= lr * float((p - y_train).mean())
    return b @ w + bias


def baseline_judges(test, train=None, population="elim"):
    """Rule judges on `test`; the per-turn logistic ones are fitted on `train`.

    B0 is legal information. B0u and B5 read the opponent's hidden numbers and
    are upper references only. B1 sees what today's 16 player scalars carry.
    """
    def own(c):
        return np.stack([c.m(f"my_{s}") for s in _STATS], axis=1).astype(np.float64)

    def both(c):
        return np.stack([c.m(f"my_{s}") - c.m(f"opp_{s}") for s in _STATS], axis=1).astype(np.float64)

    judges = {
        "B0 score": (test.m("my_score") - test.m("opp_score")).astype(np.float32),
        "B0u units": (test.m("my_units") - test.m("opp_units")).astype(np.float32),
    }
    if train is None:
        return judges
    truth, counted = truth_and_mask(train, population)
    own_train, own_test, both_train, both_test = own(train), own(test), both(train), both(test)
    b1 = np.zeros(len(test), dtype=np.float32)
    b5 = np.zeros(len(test), dtype=np.float32)
    for t in np.unique(test.m("turn")):
        tr = np.nonzero(counted & (train.m("turn") == t))[0]
        te = np.nonzero(test.m("turn") == t)[0]
        if len(tr) < 50 or len(np.unique(truth[tr])) < 2:
            continue
        y = (truth[tr] > 0).astype(np.float64)
        b1[te] = _logistic(own_train[tr], y, own_test[te])
        b5[te] = _logistic(both_train[tr], y, both_test[te])
    judges["B1 own-side logistic"] = b1
    judges["B5 both-sides logistic"] = b5
    return judges


def r_squared(pred, target):
    var = float(target.var())
    return float(1.0 - ((pred - target) ** 2).mean() / var) if var > 1e-8 else float("nan")


def print_report(report):
    names = list(report["judges"])
    pop = {"elim": "elimination-decided games", "capital": "games decided by elimination or a fallen capital",
           "all": "all games, arena adjudication"}[report["population"]]
    kind = "turn start" if report["kind"] == KIND_TURN_START else "mid-turn"
    print(f"\n{pop}, {kind}: {report['games']} games, {report['positions']} positions")
    width = max(12, max(len(n) for n in names) + 1)
    print("turn      n  " + "".join(f"{n:>{width}}" for n in names))
    for i, t in enumerate(report["turns"]):
        cells = "".join(
            f"{'-':>{width}}" if report["judges"][n]["by_turn"][i] is None
            else f"{100 * report['judges'][n]['by_turn'][i]:>{width - 1}.1f}%"
            for n in names
        )
        print(f"{t:4d} {report['n_by_turn'][i]:6d}  {cells}")
    print("turn-averaged accuracy, with 95% intervals resampled by game:")
    for n in names:
        e = report["judges"][n]
        line = f"  {n:<{width}} {100 * e['accuracy']:5.1f}%  [{100 * e['ci95'][0]:.1f}, {100 * e['ci95'][1]:.1f}]"
        if "vs_reference" in e:
            lo, hi = e["vs_reference_ci95"]
            line += f"   vs {report['reference']}: {100 * e['vs_reference']:+.1f} pts  [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        print(line)
    for pair, e in report.get("pairs", {}).items():
        print(f"  {pair}: {100 * e['difference']:+.1f} pts  [{100 * e['ci95'][0]:+.1f}, {100 * e['ci95'][1]:+.1f}]")


def load_test_corpus(path):
    """A held-out corpus cut to the graded turn window (the rest is never scored)."""
    corpus = load_corpus(path)
    return corpus.subset(np.nonzero(np.isin(corpus.m("turn"), PRIMARY_TURNS))[0])


def full_evaluation(test, judges, extra=None, compare=()):
    """The registered primary table plus three secondary ones."""
    out = {
        "primary": grade(test, judges, "elim", KIND_TURN_START, compare=compare),
        "mid_turn": grade(test, judges, "elim", KIND_MID_TURN, compare=compare),
        "capital": grade(test, judges, "capital", KIND_TURN_START, compare=compare),
        "all_games": grade(test, judges, "all", KIND_TURN_START, compare=compare),
    }
    out.update(extra or {})
    for key in ("primary", "mid_turn", "capital", "all_games"):
        print_report(out[key])
    return out


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------

def cmd_info(args):
    c = load_corpus(args.data)
    games = np.unique(c.seed)
    first = np.unique(c.seed, return_index=True)[1]
    decisive = c.r("decisive")[first] != 0
    print(f"{args.data}: {len(c)} samples from {len(games)} games "
          f"({len(c) / max(len(games), 1):.1f} per game), "
          f"{100 * decisive.mean():.1f}% of games ended by elimination, "
          f"{c.sp_ptr[-1] / max(len(c), 1):.0f} non-zero features per sample")
    print(f"kinds: {int((c.m('kind') == KIND_TURN_START).sum())} turn-start, "
          f"{int((c.m('kind') == KIND_MID_TURN).sum())} mid-turn")
    report = full_evaluation(c, baseline_judges(c))
    if args.json:
        _write_json(args.json, report)


def _split_train_val(corpus, val_every=20):
    """Hold every `val_every`-th game seed out of fitting, for model selection."""
    is_val = (corpus.seed % val_every) == 0
    return np.nonzero(~is_val)[0], np.nonzero(is_val)[0]


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print(f"wrote {path}")


def cmd_train(args):
    import torch
    import train
    from safetensors.torch import save_file

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.freeze_trunk and args.opp != "none":
        raise SystemExit("--freeze-trunk cannot take extra player scalars: their embeddings live in the trunk")
    if args.freeze_trunk and not args.init:
        raise SystemExit("--freeze-trunk needs --init (a frozen random trunk teaches nothing)")
    d4 = args.d4 if args.d4 is not None else not args.freeze_trunk

    corpus = load_corpus(args.train, args.max_train_games)
    fit_rows, val_rows = _split_train_val(corpus)
    target = labels(corpus, args.label)
    players = player_inputs(corpus, args.opp)
    print(f"train: {len(fit_rows)} samples to fit, {len(val_rows)} for model selection, "
          f"{len(np.unique(corpus.seed))} games; label={args.label} opp={args.opp} "
          f"freeze_trunk={args.freeze_trunk} d4={d4} device={train.DEVICE}")

    model, init_keys = build_model(args.opp, args.init)
    if args.freeze_trunk:
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith(VALUE_KEYS))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr)
    steps_per_epoch = max(1, len(fit_rows) // args.batch)
    total_steps = steps_per_epoch * args.epochs
    val = corpus.subset(val_rows) if len(val_rows) else None
    val_target = target[val_rows]

    history, best, step, started = [], None, 0, time.time()
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(fit_rows)
        running, seen = 0.0, 0
        for i in range(steps_per_epoch):
            rows = np.sort(order[i * args.batch:(i + 1) * args.batch])
            x = dense_batch(corpus, rows).to(train.DEVICE)
            if d4:
                x = train.apply_d4(x, int(rng.integers(0, 4)), bool(rng.integers(0, 2)))
            p = torch.from_numpy(players[rows]).to(train.DEVICE)
            y = torch.from_numpy(target[rows]).to(train.DEVICE).unsqueeze(1)
            for group in optimizer.param_groups:
                group["lr"] = train.cosine_lr(args.lr, step, total_steps, eta_min=args.lr * 0.05)
            if args.freeze_trunk:
                with torch.no_grad():
                    trunk = trunk_forward(model, x, p)
            else:
                trunk = trunk_forward(model, x, p)
            loss = torch.nn.functional.mse_loss(value_head(model, trunk), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            running += loss.item() * len(rows)
            seen += len(rows)
            if (i + 1) % max(1, steps_per_epoch // 5) == 0:
                rate = (epoch * steps_per_epoch + i + 1) * args.batch / (time.time() - started)
                print(f"  epoch {epoch + 1}/{args.epochs} batch {i + 1}/{steps_per_epoch} "
                      f"loss {running / seen:.4f}  {rate:.0f} positions/s", flush=True)
        entry = {"epoch": epoch + 1, "train_mse": running / max(seen, 1)}
        if val is not None:
            pred = predict(model, val, args.opp)
            entry["val_mse"] = float(((pred - val_target) ** 2).mean())
            entry["val_r2"] = r_squared(pred, val_target)
            judges = {"B0 score": (val.m("my_score") - val.m("opp_score")).astype(np.float32), "judge": pred}
            entry["val_accuracy"] = grade(val, judges, n_boot=0)["judges"]["judge"]["accuracy"]
        history.append(entry)
        print(f"epoch {epoch + 1}: " + "  ".join(f"{k} {v:.4f}" for k, v in entry.items() if k != "epoch"), flush=True)
        score = entry.get("val_mse", entry["train_mse"])
        if best is None or score < best[0]:
            best = (score, epoch + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[2])
    state = dict(best[2])
    if init_keys is not None and not any(k in init_keys for k in EBM_KEYS):
        # Keep Rust on the init checkpoint's legacy policy path (network.rs falls
        # back when these are absent); the lab never trained them.
        for k in EBM_KEYS:
            state.pop(k, None)
    config = {
        "label": args.label, "opp": args.opp, "freeze_trunk": bool(args.freeze_trunk), "d4": bool(d4),
        "init": args.init, "epochs": args.epochs, "best_epoch": best[1], "batch": args.batch, "lr": args.lr,
        "seed": args.seed, "train_dir": args.train, "max_train_games": args.max_train_games,
        "train_games": int(len(np.unique(corpus.seed))), "fit_samples": int(len(fit_rows)),
        "seconds": time.time() - started,
    }
    ckpt_path = args.out + ".safetensors"
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    save_file(state, ckpt_path, metadata={"value_lab": json.dumps(config)})
    print(f"wrote {ckpt_path} (best epoch {best[1]})")

    report = {"config": config, "history": history}
    if args.test:
        test = load_test_corpus(args.test)
        pred = predict(model, test, args.opp)
        judges = baseline_judges(test, corpus)
        judges["judge"] = pred
        test_target = labels(test, args.label)
        extra = {"test_r2": r_squared(pred, test_target), "test_mse": float(((pred - test_target) ** 2).mean())}
        print(f"\ntest R^2 against the {args.label} label, turns {PRIMARY_TURNS[0]}-{PRIMARY_TURNS[-1]}: {extra['test_r2']:.4f}")
        report["evaluation"] = full_evaluation(test, judges, extra)
    _write_json(args.out + ".json", report)


def cmd_eval(args):
    from safetensors import safe_open

    test = load_test_corpus(args.test)
    train_corpus = load_corpus(args.train) if args.train else None
    judges = baseline_judges(test, train_corpus)
    compare = []
    for spec in args.compare or []:
        a, sep, b = spec.partition(":")
        if not sep:
            raise SystemExit(f"--compare takes A:B, got {spec!r}")
        compare.append((a, b))
    extra = {"checkpoints": {}}
    for path in args.checkpoint or []:
        with safe_open(path, "pt") as handle:
            md = handle.metadata() or {}
        config = json.loads(md.get("value_lab", "{}"))
        opp_mode = args.opp or config.get("opp", "none")
        model, _ = build_model(opp_mode, path)
        name = os.path.splitext(os.path.basename(path))[0]
        pred = predict(model, test, opp_mode)
        judges[name] = pred
        label = config.get("label", "code")
        extra["checkpoints"][name] = {
            "path": path, "opp": opp_mode, "label": label,
            "test_r2": r_squared(pred, labels(test, label)),
        }
        print(f"{name}: opp={opp_mode}, R^2 against the {label} label {extra['checkpoints'][name]['test_r2']:.4f}")
    unknown = sorted({n for pair in compare for n in pair} - set(judges))
    if unknown:
        raise SystemExit(f"--compare names {unknown} are not among the judges {sorted(judges)}")
    report = full_evaluation(test, judges, extra, compare)
    if args.json:
        _write_json(args.json, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="summarise a corpus and grade the rule judges on it")
    info.add_argument("--data", required=True)
    info.add_argument("--json")
    info.set_defaults(func=cmd_info)

    tr = sub.add_parser("train", help="train a value head on a corpus")
    tr.add_argument("--train", required=True, help="training corpus directory")
    tr.add_argument("--test", help="held-out corpus directory (disjoint seeds), graded after training")
    tr.add_argument("--out", required=True, help="output prefix: writes <out>.safetensors and <out>.json")
    tr.add_argument("--label", choices=("elim", "capital", "code", "win"), default="elim")
    tr.add_argument("--opp", choices=tuple(OPP_MODES), default="none",
                    help="opponent scalars appended to the player vector")
    tr.add_argument("--init", help="checkpoint to start from (default: fresh weights)")
    tr.add_argument("--freeze-trunk", action="store_true", help="train the value layers only")
    tr.add_argument("--d4", action=argparse.BooleanOptionalAction, default=None,
                    help="D4 augmentation (default: on unless the trunk is frozen)")
    tr.add_argument("--epochs", type=int, default=6)
    tr.add_argument("--batch", type=int, default=256)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--max-train-games", type=int)
    tr.add_argument("--threads", type=int, default=0)
    tr.add_argument("--seed", type=int, default=0)
    tr.set_defaults(func=cmd_train)

    ev = sub.add_parser("eval", help="grade rule judges and checkpoints on a held-out corpus")
    ev.add_argument("--test", required=True)
    ev.add_argument("--train", help="corpus the logistic baselines are fitted on")
    ev.add_argument("--checkpoint", action="append", help="repeatable; lab or production checkpoints")
    ev.add_argument("--opp", choices=tuple(OPP_MODES), help="override the mode recorded in the checkpoint")
    ev.add_argument("--compare", action="append", metavar="A:B",
                    help="repeatable; also report judge A minus judge B (checkpoint judges are named by file stem)")
    ev.add_argument("--json")
    ev.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
