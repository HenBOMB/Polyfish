"""Load and step the self-contained recursive action predictor on CPU."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from . import DIAGNOSTICS
from .graph import make_model
from .observations import ARM, Readout, SpatialRoutes, StarReadout, prepare
from .transitions import Balances, Feedback, GlobalCorrection, Local, advance_all, view

CHECKPOINT = DIAGNOSTICS / "hour/release/predictor.pt"

VERSION = "polyfish-visible-transition-1"


@dataclass(frozen=True)
class Forecast:
    h: torch.Tensor
    z: torch.Tensor
    memory: torch.Tensor
    root: object
    raw: object
    board: object


def export(s, name, file):
    torch.save(
        dict(
            schema=VERSION,
            source=name,
            arm=ARM,
            balances=s.params,
            model=s.model.state_dict(),
            read=s.read.state_dict(),
            routes=s.routes.state_dict(),
            stars=s.stars.state_dict(),
            local=s.local.state_dict(),
            feedback=s.feedback.state_dict(),
            finance=s.finance.state_dict(),
        ),
        file,
    )


class Predictor:
    def __init__(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["schema"] != VERSION or data["arm"] != ARM:
            raise ValueError("Incompatible checkpoint")
        self.name = data["source"]
        s = self.s = SimpleNamespace(
            model=make_model(ARM, "own"),
            read=Readout(),
            routes=SpatialRoutes(),
            local=Local(data["local"]["table"]),
            feedback=Feedback(),
            finance=GlobalCorrection(),
            balances=Balances(data["balances"]),
        )
        s.stars = StarReadout(s.model.economy_decoder, 256, "discrete")
        s.params = data["balances"]
        for key in ("model", "read", "routes", "stars", "local", "feedback", "finance"):
            module = getattr(s, key)
            module.load_state_dict(data[key])
            module.eval().requires_grad_(False)

    @torch.no_grad()
    def start(self, frames):
        """One packed observation per branch, in corpus.compact format."""
        root, (h, z) = prepare(self.s.model, frames, "cpu")
        return Forecast(h, z, view(frames), root, root, root)

    @torch.no_grad()
    def step(self, parent, actions):
        """Each row is a known legal (type, source, destination, option) in the same visibility segment."""
        code = torch.as_tensor(actions, dtype=torch.long, device="cpu")
        if code.shape != (len(parent.h), 4):
            raise ValueError("Expected one four-field action per branch")
        low, high = torch.tensor([1, 0, 0, 0]), torch.tensor([8, 121, 121, 192])
        if ((code < low) | (code > high)).any():
            raise ValueError("Outside supported action codes")
        amounts = (parent.board.economy, parent.board.tech)
        h, z, mem, _, raw, board = advance_all(
            self.s, parent.h, parent.z, code, parent.memory, parent.root, amounts
        )
        return Forecast(h, z, mem, parent.root, raw, board)


def check(directory):
    predictor = Predictor(directory / "predictor.pt")
    with np.load(directory / "example.npz") as sample:
        frames = list(zip(sample["packed"], sample["economy"], np.zeros((len(sample["packed"]), 121), bool)))
        root = state = predictor.start(frames)
        for t, codes in enumerate(sample["actions"]):
            state = predictor.step(state, codes)
            np.testing.assert_array_equal(state.board.categories[2], sample["kind"][t])
            np.testing.assert_array_equal(state.board.categories[3], sample["owner"][t])
        np.testing.assert_allclose(state.h, sample["h"], rtol=0.0001, atol=0.0001)
        np.testing.assert_allclose(state.z, sample["z"], rtol=0.0001, atol=0.0001)
        np.testing.assert_array_equal(root.board.categories[2], root.root.categories[2])
        print(predictor.name, len(frames), "branches matching at all", t + 1, "actions")


if __name__ == "__main__":
    torch.set_num_threads(4)
    check(CHECKPOINT.parent)
