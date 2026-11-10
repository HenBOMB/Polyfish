#!/usr/bin/env python3
"""Tests for value_lab.py (EXP_VALUE_001).

The lab's failure modes are silent ones: a label with the wrong sign, a
held-out game leaking into the fit, a sparse row landing on the wrong tile, or
a value path that has drifted from train.py's all produce a plausible table.

Needs numpy and safetensors; the network cases also need torch. Each group is
skipped where its dependency is absent, as test_train.py does.

    python3 -m unittest discover -s tests -p 'test_*.py'
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import numpy as np
    from safetensors.numpy import save_file as np_save_file

    import value_lab as lab

    HAVE_NUMPY = True
except ImportError:  # pragma: no cover - exercised only on a bare runner
    HAVE_NUMPY = False

try:
    import torch

    import train

    HAVE_TORCH = HAVE_NUMPY
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

RUST_SOURCE = os.path.join(ROOT, "src", "ai", "value_corpus.rs")


def rust_columns(name):
    """The string list of a `pub const NAME: [&str; N] = [...]` in value_corpus.rs."""
    with open(RUST_SOURCE, encoding="utf-8") as f:
        src = f.read()
    body = re.search(rf"pub const {name}: \[&str; \d+\] = \[(.*?)\];", src, re.S).group(1)
    return re.findall(r'"([a-z_]+)"', body)


def write_shard(directory, rows, name="value_1_1.safetensors", spatial_len=None):
    """Write a shard from dict rows: seed, turn, kind, my_/opp_ stats, result fields."""
    meta_cols, result_cols, opp_cols = (rust_columns(c) for c in ("META_COLUMNS", "RESULT_COLUMNS", "OPP_COLUMNS"))
    n = len(rows)
    rng = np.random.default_rng(len(rows))
    ptr, idx, val = [0], [], []
    for _ in rows:
        cols = np.sort(rng.choice(lab.SPATIAL_LEN, size=5, replace=False))
        idx.extend(cols.tolist())
        val.extend(rng.uniform(0.1, 1.0, size=5).tolist())
        ptr.append(len(idx))
    meta = np.zeros((n, len(meta_cols)), dtype=np.int32)
    result = np.zeros((n, len(result_cols)), dtype=np.int32)
    for i, row in enumerate(rows):
        for k, v in row.items():
            if k in meta_cols:
                meta[i, meta_cols.index(k)] = v
            elif k in result_cols:
                result[i, result_cols.index(k)] = v
    arrays = {
        "sp_ptr": np.asarray(ptr, dtype=np.int64),
        "sp_idx": np.asarray(idx, dtype=np.uint16),
        "sp_val": np.asarray(val, dtype=np.float32),
        "player": rng.uniform(0, 1, size=(n, lab.PLAYER_DIM)).astype(np.float32),
        "opp": rng.uniform(0, 1, size=(n, len(opp_cols))).astype(np.float32),
        "meta": meta,
        "result": result,
        "seed": np.asarray([row["seed"] for row in rows], dtype=np.int64),
    }
    header = {
        "schema": "value_corpus/1",
        "spatial_len": spatial_len or lab.SPATIAL_LEN,
        "meta_columns": meta_cols,
        "result_columns": result_cols,
        "opp_columns": opp_cols,
    }
    np_save_file(arrays, os.path.join(directory, name), metadata={"value_corpus": json.dumps(header)})
    return arrays


def position(seed, turn, lead, won, decisive=1, kind=0, final=(1000, 900), capitals=(-1, -1)):
    """One turn-start sample: `lead` is my score minus the opponent's;
    `capitals` is the turn (my, the opponent's) starting capital fell, -1 = never."""
    return {
        "seed": seed, "turn": turn, "kind": kind, "my_score": 500 + lead, "opp_score": 500,
        "elim": won if decisive else 0, "decisive": decisive,
        "my_final_score": final[0], "opp_final_score": final[1],
        "my_capital_lost_turn": capitals[0], "opp_capital_lost_turn": capitals[1],
    }


@unittest.skipUnless(HAVE_NUMPY, "value_lab.py requires numpy and safetensors")
class ColumnContractTest(unittest.TestCase):
    """value_corpus.rs owns the column layout; the lab reads it by name."""

    def test_every_column_the_lab_reads_is_written(self):
        written = {"meta": rust_columns("META_COLUMNS"), "result": rust_columns("RESULT_COLUMNS"),
                   "opp": rust_columns("OPP_COLUMNS")}
        for group, names in lab.REQUIRED_COLUMNS.items():
            for name in names:
                self.assertIn(name, written[group], f"{group} column {name!r}")

    def test_spatial_layout_matches_train_py(self):
        self.assertEqual(lab.SPATIAL_LEN, lab.SPATIAL_CHANNELS * lab.MAP_SIZE * lab.MAP_SIZE)
        with open(os.path.join(ROOT, "train.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(int(re.search(r"SPATIAL_CHANNELS = (\d+)", src).group(1)), lab.SPATIAL_CHANNELS)
        self.assertEqual(int(re.search(r"PLAYER_STATE_DIM = (\d+)", src).group(1)), lab.PLAYER_DIM)


@unittest.skipUnless(HAVE_NUMPY, "value_lab.py requires numpy and safetensors")
class CorpusTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_shards_concatenate_with_shifted_offsets(self):
        a = write_shard(self.tmp.name, [position(1, 6, 10, 1), position(1, 7, 10, 1)], "value_1_1.safetensors")
        b = write_shard(self.tmp.name, [position(2, 6, -5, -1)] * 3, "value_2_1.safetensors")
        c = lab.load_corpus(self.tmp.name)
        self.assertEqual(len(c), 5)
        self.assertEqual(c.sp_ptr.tolist(), a["sp_ptr"].tolist() + (b["sp_ptr"][1:] + a["sp_ptr"][-1]).tolist())
        self.assertEqual(c.sp_idx.tolist(), a["sp_idx"].tolist() + b["sp_idx"].tolist())

    def test_subset_keeps_each_rows_own_features(self):
        a = write_shard(self.tmp.name, [position(s, 6, 1, 1) for s in range(6)])
        c = lab.load_corpus(self.tmp.name)
        sub = c.subset([4, 1])
        for new, old in enumerate([4, 1]):
            want = a["sp_idx"][a["sp_ptr"][old]:a["sp_ptr"][old + 1]].tolist()
            got = sub.sp_idx[sub.sp_ptr[new]:sub.sp_ptr[new + 1]].tolist()
            self.assertEqual(got, want)
        self.assertEqual(sub.seed.tolist(), [4, 1])

    def test_max_games_keeps_whole_games(self):
        write_shard(self.tmp.name, [position(s, t, 1, 1) for s in (30, 10, 20) for t in (6, 7)])
        c = lab.load_corpus(self.tmp.name, max_games=2)
        self.assertEqual(sorted(set(c.seed.tolist())), [10, 20])
        self.assertEqual(len(c), 4)

    def test_a_shard_from_another_feature_layout_is_refused(self):
        write_shard(self.tmp.name, [position(1, 6, 1, 1)], spatial_len=lab.SPATIAL_LEN - 121)
        with self.assertRaises(SystemExit):
            lab.load_corpus(self.tmp.name)

    def test_validation_split_never_shares_a_game_with_the_fit(self):
        write_shard(self.tmp.name, [position(s, t, 1, 1) for s in range(100) for t in (6, 7, 8)])
        c = lab.load_corpus(self.tmp.name)
        fit, val = lab._split_train_val(c)
        self.assertEqual(set(c.seed[fit]) & set(c.seed[val]), set())
        self.assertEqual(len(fit) + len(val), len(c))
        self.assertGreater(len(val), 0)


@unittest.skipUnless(HAVE_NUMPY, "value_lab.py requires numpy and safetensors")
class LabelTest(unittest.TestCase):
    """`code` must stay self_play.rs's `outcome_for`; `elim` is Hen's win."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        write_shard(self.tmp.name, [
            position(1, 6, 0, 1, decisive=1, final=(100, 5000)),    # won by elimination while behind on score
            position(1, 6, 0, -1, decisive=1, final=(5000, 100)),   # eliminated while ahead on score
            position(2, 6, 0, 0, decisive=0, final=(1100, 900)),    # cap, +10% margin
            position(2, 6, 0, 0, decisive=0, final=(900, 1100)),
            position(3, 6, 0, 0, decisive=0, final=(3000, 1000)),   # cap, margin clamps
            position(4, 6, 0, 0, decisive=0, final=(700, 700)),     # cap, exact tie
        ])
        self.c = lab.load_corpus(self.tmp.name)

    def test_elim_ignores_score(self):
        self.assertEqual(lab.labels(self.c, "elim").tolist(), [1, -1, 0, 0, 0, 0])

    def test_code_matches_outcome_for(self):
        got = lab.labels(self.c, "code")
        want = [1.0, -1.0, 3 * 200 / 2000, -3 * 200 / 2000, 1.0, 0.0]
        for g, w in zip(got.tolist(), want):
            self.assertAlmostEqual(g, w, places=6)

    def test_win_is_the_arena_adjudication(self):
        self.assertEqual(lab.labels(self.c, "win").tolist(), [1, -1, 1, -1, 1, 0])

    def test_labels_are_antisymmetric_between_the_two_seats(self):
        for kind in ("elim", "capital", "code", "win"):
            y = lab.labels(self.c, kind)
            self.assertAlmostEqual(float(y[0] + y[1]), 0.0, places=6)
            self.assertAlmostEqual(float(y[2] + y[3]), 0.0, places=6)

    def test_capital_label_adds_fallen_capitals_to_eliminations(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        write_shard(tmp.name, [
            position(1, 6, 0, 0, decisive=0, capitals=(-1, 20)),    # took their capital, no elimination
            position(1, 6, 0, 0, decisive=0, capitals=(20, -1)),    # the same game from the other seat
            position(2, 6, 0, 0, decisive=0, capitals=(30, 12)),    # both fell, theirs first
            position(3, 6, 0, 0, decisive=0, capitals=(9, 9)),      # both fell on the same turn
            position(4, 6, 0, 0, decisive=0),                       # neither fell
            position(5, 6, 0, 1, decisive=1, capitals=(8, 25)),     # lost the capital first, still eliminated them
        ])
        c = lab.load_corpus(tmp.name)
        self.assertEqual(lab.labels(c, "capital").tolist(), [1, -1, 1, 0, 0, 1])
        self.assertEqual(lab.labels(c, "elim").tolist(), [0, 0, 0, 0, 0, 1])
        score = np.ones(len(c), dtype=np.float32)
        self.assertEqual(lab.grade(c, {"B0 score": score}, "capital", n_boot=0)["positions"], 4)
        self.assertEqual(lab.grade(c, {"B0 score": score}, "elim", n_boot=0)["positions"], 1)


@unittest.skipUnless(HAVE_NUMPY, "value_lab.py requires numpy and safetensors")
class GradeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def corpus(self, rows):
        write_shard(self.tmp.name, rows)
        return lab.load_corpus(self.tmp.name)

    def test_sign_agreement_and_abstention(self):
        c = self.corpus([position(s, 6, 10, 1) for s in range(4)])
        truth = np.ones(4, dtype=np.float32)
        judges = {"B0 score": truth.copy(), "wrong": -truth, "silent": np.zeros(4, dtype=np.float32)}
        report = lab.grade(c, judges, n_boot=50)
        self.assertEqual(report["judges"]["B0 score"]["accuracy"], 1.0)
        self.assertEqual(report["judges"]["wrong"]["accuracy"], 0.0)
        self.assertEqual(report["judges"]["silent"]["accuracy"], 0.5)
        self.assertEqual(report["judges"]["wrong"]["vs_reference"], -1.0)

    def test_pairwise_differences(self):
        c = self.corpus([position(s, 6, 10, 1) for s in range(4)])
        truth = np.ones(4, dtype=np.float32)
        judges = {"B0 score": truth.copy(), "wrong": -truth, "silent": np.zeros(4, dtype=np.float32)}
        report = lab.grade(c, judges, compare=[("silent", "wrong"), ("wrong", "nobody")], n_boot=50)
        self.assertEqual(list(report["pairs"]), ["silent - wrong"])
        self.assertEqual(report["pairs"]["silent - wrong"]["difference"], 0.5)
        self.assertEqual(report["pairs"]["silent - wrong"]["ci95"], [0.5, 0.5])

    def test_the_test_corpus_is_cut_to_the_graded_window(self):
        self.corpus([position(1, t, 10, 1) for t in (2, 6, 25, 26, 40)])
        self.assertEqual(sorted(lab.load_test_corpus(self.tmp.name).m("turn").tolist()), [6, 25])

    def test_turns_are_weighted_equally_not_positions(self):
        # Turn 6: 9 positions, all right. Turn 7: 1 position, wrong.
        rows = [position(s, 6, 10, 1) for s in range(9)] + [position(9, 7, 10, -1)]
        c = self.corpus(rows)
        score = (c.m("my_score") - c.m("opp_score")).astype(np.float32)
        report = lab.grade(c, {"B0 score": score}, n_boot=0)
        self.assertEqual(report["judges"]["B0 score"]["accuracy"], 0.5)
        self.assertEqual(report["judges"]["B0 score"]["by_turn"][:2], [1.0, 0.0])

    def test_population_window_and_kind_filters(self):
        rows = [
            position(1, 6, 10, 1),
            position(2, 6, 10, 0, decisive=0),                 # undecided game: not in `elim`
            position(3, 40, 10, 1),                            # outside the turn window
            position(4, 6, 10, 1, kind=lab.KIND_MID_TURN),     # other kind
        ]
        c = self.corpus(rows)
        score = (c.m("my_score") - c.m("opp_score")).astype(np.float32)
        self.assertEqual(lab.grade(c, {"B0 score": score}, n_boot=0)["positions"], 1)
        self.assertEqual(lab.grade(c, {"B0 score": score}, "all", n_boot=0)["positions"], 2)
        self.assertEqual(lab.grade(c, {"B0 score": score}, kind=lab.KIND_MID_TURN, n_boot=0)["positions"], 1)

    def test_score_leader_baseline_reads_both_scores(self):
        c = self.corpus([position(1, 6, 25, 1), position(2, 6, -25, 1)])
        judges = lab.baseline_judges(c)
        self.assertEqual(np.sign(judges["B0 score"]).tolist(), [1.0, -1.0])
        self.assertEqual(lab.grade(c, judges, n_boot=0)["judges"]["B0 score"]["accuracy"], 0.5)


@unittest.skipUnless(HAVE_TORCH, "the network cases require torch")
class NetworkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        torch.manual_seed(0)

    def test_dense_batch_puts_each_value_on_its_own_cell(self):
        a = write_shard(self.tmp.name, [position(s, 6, 1, 1) for s in range(3)])
        c = lab.load_corpus(self.tmp.name)
        x = lab.dense_batch(c, [2, 0]).reshape(2, -1)
        for new, old in enumerate([2, 0]):
            lo, hi = a["sp_ptr"][old], a["sp_ptr"][old + 1]
            want = torch.zeros(lab.SPATIAL_LEN)
            want[torch.from_numpy(a["sp_idx"][lo:hi].astype(np.int64))] = torch.from_numpy(a["sp_val"][lo:hi])
            self.assertTrue(torch.equal(x[new], want))
        self.assertEqual(lab.dense_batch(c, [1]).shape, (1, lab.SPATIAL_CHANNELS, lab.MAP_SIZE, lab.MAP_SIZE))

    def test_value_path_is_train_pys(self):
        # The lab re-implements the trunk and value head to skip the policy
        # heads; this is what stops that copy drifting from train.py.
        for extra in (0, 1):
            dim = lab.PLAYER_DIM + extra
            model = train.PolyZeroNet(lab.SPATIAL_CHANNELS, dim, lab.MAP_SIZE, lab.MAP_SIZE).to("cpu")
            x = torch.randn(3, lab.SPATIAL_CHANNELS, lab.MAP_SIZE, lab.MAP_SIZE)
            p = torch.rand(3, dim)
            with torch.no_grad():
                _, values = model(x, p)
                mine = lab.value_head(model, lab.trunk_forward(model, x, p))
            self.assertTrue(torch.allclose(mine, values["win"], atol=1e-6))

    def test_opponent_score_is_the_seventeenth_input(self):
        write_shard(self.tmp.name, [position(1, 6, 1, 1), position(2, 6, 1, 1)])
        c = lab.load_corpus(self.tmp.name)
        self.assertEqual(lab.player_inputs(c, "none").shape, (2, 16))
        with_score = lab.player_inputs(c, "score")
        self.assertEqual(with_score.shape, (2, 17))
        self.assertEqual(with_score[:, 16].tolist(), c.o("score").tolist())
        self.assertEqual(lab.player_inputs(c, "all").shape, (2, 21))

    def _train(self, *extra):
        rows = [position(s, t, 10 if s % 2 else -10, 1 if s % 2 else -1) for s in range(40) for t in (6, 7)]
        data = os.path.join(self.tmp.name, "data")
        os.makedirs(data, exist_ok=True)
        write_shard(data, rows)
        out = os.path.join(self.tmp.name, "judge")
        argv = ["train", "--train", data, "--test", data, "--out", out, "--epochs", "1", "--batch", "16", *extra]
        with contextlib.redirect_stdout(io.StringIO()):
            lab.main(argv)
        from safetensors.torch import load_file

        with open(out + ".json", encoding="utf-8") as f:
            return load_file(out + ".safetensors"), json.load(f)

    def test_training_from_scratch_writes_a_full_checkpoint_and_report(self):
        state, report = self._train()
        self.assertEqual(tuple(state["player_feature_embeddings"].shape), (16, 64))
        self.assertIn("p_src_proj.weight", state)
        self.assertEqual(report["config"]["label"], "elim")
        self.assertIn("judge", report["evaluation"]["primary"]["judges"])

    def test_frozen_trunk_changes_only_the_value_layers_and_keeps_the_legacy_policy(self):
        from safetensors.torch import save_file

        model = train.PolyZeroNet(lab.SPATIAL_CHANNELS, lab.PLAYER_DIM, lab.MAP_SIZE, lab.MAP_SIZE)
        init = {k: v.clone() for k, v in model.state_dict().items() if k not in lab.EBM_KEYS}
        init_path = os.path.join(self.tmp.name, "init.safetensors")
        save_file(init, init_path)

        state, _ = self._train("--init", init_path, "--freeze-trunk", "--label", "code")
        for key in lab.EBM_KEYS:
            self.assertNotIn(key, state, "a drop-in checkpoint must keep Rust on the legacy policy path")
        changed = sorted(k for k in init if not torch.equal(init[k], state[k]))
        self.assertTrue(changed, "nothing trained")
        for key in changed:
            self.assertTrue(key.startswith(lab.VALUE_KEYS), f"{key} moved under --freeze-trunk")

    def test_frozen_trunk_refuses_extra_player_scalars(self):
        with self.assertRaises(SystemExit):
            self._train("--init", "x.safetensors", "--freeze-trunk", "--opp", "score")


if __name__ == "__main__":
    unittest.main()
