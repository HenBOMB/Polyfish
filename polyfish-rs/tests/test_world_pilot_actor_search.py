import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from world_pilot_actor_search import END_TURN, UNIT_OWNER, require_device, search, transitions


@unittest.skipIf(torch is None, "requires PyTorch")
class ActorSearchTest(unittest.TestCase):
    def test_mps_access_failure_requires_explicit_cpu(self):
        with (patch("torch.backends.mps.is_built", return_value=True),
              patch("torch.backends.mps.is_available", return_value=False)):
            with self.assertRaisesRegex(RuntimeError, "cannot access a Metal device"):
                require_device("mps")
            require_device("cpu")

    def test_depth_five_ranks_predicted_goal_progress_before_value(self):
        class Model:
            def fast_state(self, h, z, moves):
                delta = torch.stack(((moves[:, 2] == 3).long(), torch.ones_like(moves[:, 2])), 1)
                return h, z + delta

            def score_actors(self, h, z, goals, targets, moves, owners):
                return torch.zeros(len(moves))

            def decode(self, h, z):
                raw = torch.zeros(len(z), 70, 11, 11)
                hit = (z[:, 0] == 1) & (z[:, 1] == 5)
                raw[hit, UNIT_OWNER, 6, 7] = 1
                raw[hit, 64, 6, 7] = 1
                return raw, torch.zeros(len(z), 4), None

            def value(self, z):
                return -z[:, :1]

        calls = []

        def engine(op, *, first, steps):
            self.assertEqual(op, "imagine")
            self.assertEqual(first, not calls)
            self.assertEqual([step["parent"] for step in steps], [7, 7] if first else [0, 1])
            calls.append(steps)
            return [{"moves": [[2, 4, 5, 192]], "valid": True, "progress": progress}
                    for progress in (0, -1)]

        state = torch.zeros(1, 2)
        choices, diagnostics = search(
            engine, Model(), state, state, torch.tensor([[0, 73, 0]]), state,
            [7], [[[2, 1, 2, 192], [2, 1, 3, 192]]], [[0, 1]], 5,
        )
        self.assertEqual(len(calls), 5)
        self.assertEqual(choices, [1])
        self.assertEqual(diagnostics[0]["path_depth"], 5)
        self.assertTrue(diagnostics[0]["predicted_completion"])
        self.assertFalse(diagnostics[0]["picked_completion"])

    def test_end_turn_and_finished_paths_leave_the_latent_unchanged(self):
        state = torch.zeros(2, 2)
        h, z = transitions(None, state, state, [[[END_TURN, 121, 121, 192]], []], [0, None])
        self.assertIs(h, state)
        self.assertIs(z, state)
