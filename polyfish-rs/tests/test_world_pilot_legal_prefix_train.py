import base64
import gzip
import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import numpy as np

    from world_pilot_graph import BOARD, OBS
    from world_pilot_legal_prefix_train import CODES, END, PAD, SCHEMA, Prefixes, errors, proposal_labels, rollout


@unittest.skipIf(torch is None, "requires PyTorch")
class LegalPrefixTrainerTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        base = Path(scratch.name)
        self.base = base
        directory = base / "train"
        directory.mkdir()
        (directory / "metadata.json").write_text(json.dumps({
            "schema": SCHEMA, "part": "train", "backbone_sha256": "backbone", "seeds": [47],
        }))
        codes = np.full((3, 5, 4), [12, 121, 121, 192], dtype=np.int16)
        codes[:, 0] = [CODES[27], CODES[END], CODES[28]]
        codes[[0, 2], 1] = [CODES[40], CODES[41]]
        codes[2, 2] = CODES[END]
        h = np.zeros((6, 32, 11, 11), dtype=np.float16)
        h[1, :, 3, 4] = 100
        visible = np.ones((6, 11, 11), dtype=np.bool_)
        visible[0, 3, 4] = False
        np.savez(directory / "data.npz", h=h, z=np.zeros((6, 256), dtype=np.float16), visible=visible,
                 legal=np.array([[27, END], [42, END], [END, PAD], [28, END], [41, END], [END, PAD]],
                                dtype=np.int16),
                 states=np.array([[0, 1, -1, -1, -1, -1], [2, -1, -1, -1, -1, -1],
                                  [3, 4, 5, -1, -1, -1]], dtype=np.int32),
                 moves=codes, length=np.array([1, 0, 2], dtype=np.uint8),
                 goal=np.tile([0, 21, 0], (3, 1)).astype(np.int16),
                 progress=np.zeros(6, dtype=np.int16), seed=np.full(3, 47, dtype=np.int64),
                 group=np.zeros(3, dtype=np.int32))
        self.data = Prefixes(base, "train", "backbone")

    def test_rollout_never_advances_a_failed_or_boundary_action(self):
        moves = []

        class Predictor:
            def fast_state(self, h, z, action):
                moves.extend(map(tuple, action.tolist()))
                return h + 1, z + 1

        predictions = list(rollout(Predictor(), self.data, np.arange(3), "cpu"))
        self.assertEqual(moves, [CODES[27], CODES[28], CODES[41]])
        self.assertEqual([(depth, rows.tolist()) for depth, rows, _, _ in predictions],
                         [(0, [0, 1, 2]), (1, [0, 2]), (2, [2])])
        self.assertEqual(float(predictions[-1][-1].mean()), 2)

    def test_endpoint_legality_has_no_failed_or_end_turn_teacher(self):
        _, legal, labels = proposal_labels(self.data, np.array([0, 2]), 1, "cpu")
        self.assertEqual(labels.tolist(), [PAD, 41])
        self.assertEqual(legal[0].nonzero().flatten().tolist(), [42, END])
        _, legal, labels = proposal_labels(self.data, np.array([2]), 2, "cpu")
        self.assertEqual(labels.tolist(), [PAD])
        self.assertEqual(legal[0].nonzero().flatten().tolist(), [END])

    def test_newly_visible_target_does_not_train_spatial_dynamics(self):
        h, z = self.data.latent([0], "cpu")
        self.assertEqual(errors(self.data, np.array([0]), 1, h, z, h, z, "cpu").tolist(), [0.] * 5)

    def test_exact_root_is_encoded_by_the_rollout_model_with_gradients(self):
        frame = base64.b64encode(np.ones(OBS + BOARD, dtype="<f4").tobytes()).decode()
        with gzip.open(self.base / "train/observations.jsonl.gz", "wt") as stream:
            for index in range(len(self.data.h)):
                stream.write(json.dumps({"state": index, "packed": frame, "progress": 0}) + "\n")
        data = Prefixes(self.base, "train", "backbone", encode_roots=True)

        class Predictor:
            def __init__(self, value):
                self.weight = torch.tensor(value, requires_grad=True)

            def encode_packed(self, board):
                value = self.weight * board[:, 0]
                return value[:, None, None, None].expand(-1, 32, 11, 11), value[:, None].expand(-1, 256)

        first, second = Predictor(1.), Predictor(2.)
        h = next(rollout(first, data, np.arange(3), "cpu"))[2]
        self.assertEqual(float(h.detach().mean()), 1.)
        h.mean().backward()
        self.assertAlmostEqual(float(first.weight.grad), 1., places=3)
        self.assertEqual(float(next(rollout(second, data, np.arange(3), "cpu"))[2].detach().mean()), 2.)
        self.assertEqual(float(data.latent([0], "cpu")[0].mean()), 0.)


if __name__ == "__main__":
    unittest.main()
