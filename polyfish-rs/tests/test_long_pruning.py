import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_executor import pruning_config
from long_pruning import compare_coverage


class PruningTests(unittest.TestCase):
    def config(self, **changes):
        settings = {
            "prune_beam": None,
            "prune_after_goals": False,
            "prune_children": None,
            "prune_prior": None,
            "prune_through": None,
            "prune_reorder": None,
            "prune_margin": None,
            "generator": Mock(),
            "reach": False,
            "transitions": True,
            "refresh": 0,
            "diverse": 0,
            "open_margin": False,
            "combat_vacancies": False,
        }
        settings["generator"].read_bytes.return_value = b""
        return SimpleNamespace(**(settings | changes))

    def test_frozen_generator_and_default_search(self):
        self.assertIsNone(pruning_config(self.config(generator=None)))
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            pruning_config(self.config(prune_beam=16))
        with self.assertRaisesRegex(ValueError, "expanded"):
            pruning_config(self.config(prune_prior=0.1, reach=True))
        with self.assertRaisesRegex(ValueError, "overrides"):
            pruning_config(self.config(prune_margin=0.9, refresh=2))
        with patch(
            "long_executor.FROZEN_GENERATOR", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        ):
            self.assertTrue(pruning_config(self.config(prune_after_goals=True))["after_goals"])
            self.assertEqual(
                pruning_config(self.config(prune_reorder=1)),
                {"beam": 12, "children": 4, "through": 9, "prior": 0.0, "reorder": 1, "margin": 0.75},
            )

    def test_paired_coverage_requires_same_maps_and_search_counts(self):
        before = {
            "searches": 4,
            "by_map": {"12": {"missing_code": 1}, "15": {"matches_or_beats": 1, "absent_after_search": 2}},
        }
        after = {
            "searches": 4,
            "by_map": {
                "15": {"available_in_tie": 1, "absent_after_search": 2},
                "12": {"different_goal_rank": 1},
            },
        }
        self.assertEqual(compare_coverage(before, after)["delta"], [0.25])
        after["by_map"]["13"] = after["by_map"].pop("12")
        with self.assertRaisesRegex(ValueError, "unmatched"):
            compare_coverage(before, after)
