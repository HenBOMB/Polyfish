import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("numpy") is None or find_spec("torch") is None:
    raise unittest.SkipTest("requires NumPy and PyTorch")

from long_dual_lock import check_head, distillation, maps


class SelectionTests(unittest.TestCase):
    def test_reserved_samples_rejected(self):
        for split in ("train19", "train20", "valid", "test"):
            with self.subTest(split=split):
                state = {
                    "fit_maps": list(maps(split)),
                    "valid_maps": list(maps("valid")),
                }
                with (
                    patch("long_dual_lock.torch.load", return_value=state),
                    self.assertRaisesRegex(ValueError, "fit split"),
                ):
                    check_head(None)

    def test_policy_parent_loop_rejected(self):
        with self.assertRaisesRegex(ValueError, "circular"):
            distillation("first", ("first", "second"))

    def test_invalid_validation_rejected(self):
        state = {"fit_maps": list(maps("train01")), "valid_maps": list(maps("train19"))}
        with (
            patch("long_dual_lock.torch.load", return_value=state),
            self.assertRaisesRegex(ValueError, "validation split"),
        ):
            check_head(None)
