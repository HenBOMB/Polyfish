"""Export one complete checkpoint and a replay-free CPU prediction example."""

import argparse
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import torch

from recursive_data import ROOT, load
from recursive_feedback import advance_all, construct
from recursive_hour_data import RUN
from recursive_local import view
from recursive_predictor import Predictor, export
from world_pilot_fast_experiment import prepare

PREFIX = "polyfish-recursive"


@torch.no_grad()
def release(name, folder):
    s = construct("cpu", name, "battle1")
    folder.mkdir(exist_ok=True)
    file = folder / "predictor.pt"
    export(s, name, file)
    test = Predictor(file)
    paths = [p for p in load("validation") if len(p[5]) >= 10][:32]
    frames = [p[4][0] for p in paths]
    root, (h, z) = prepare(s.model, frames, "cpu")
    current = start = test.start(frames)
    mem = view(frames)
    amounts = root.economy, root.tech
    actions = torch.tensor([p[5][:10] for p in paths]).transpose(0, 1)
    results = []
    for codes in actions:
        h, z, mem, amounts, raw, board = advance_all(s, h, z, codes, mem, root, amounts)
        current = test.step(current, codes)
        for expected, actual in zip([h,z,mem,board.hp,board.tech,board.economy,*board.categories,*raw.categories],
                                    [current.h,current.z,current.memory,current.board.hp,current.board.tech,
                                     current.board.economy,*current.board.categories,*current.raw.categories], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        results.append((board.categories[2], board.categories[3]))
    torch.testing.assert_close(start.memory, view(frames))
    kinds, owners = (torch.stack(items).numpy() for items in zip(*results))
    np.savez_compressed(folder / "example.npz", actions=actions.numpy(), packed=np.stack([f[0] for f in frames]),
                        economy=np.stack([f[1] for f in frames]), kind=kinds, owner=owners, h=h.numpy(), z=z.numpy())
    print("export round-trip", name, len(frames), len(results), "actions matched exactly", flush=True)


def package(name, folder):
    text = f"""# Polyfish recursive action predictor

Selected research checkpoint `{name}`. CPU inference uses Python with NumPy and PyTorch. The reference environment is Python 3.13 and PyTorch 2.12.1. Run `python recursive_predictor.py` from the extracted directory for the standalone check. The example contains packed starting inputs, supplied moves and expected model outputs for 32 validation sequences. Ground-truth future frames are absent.

```python
from recursive_predictor import Predictor
model = Predictor("predictor.pt")
root = model.start(frames)
branch = model.step(root, actions)
next_branch = model.step(branch, next_actions)
```

Use a list of world pilot compact frames. Each input is a triple of the packed observation, four observed economic values and an unused enemy label mask. Each action row contains type, source, destination and option in DecomposedMapper order. The model accepts batched supplied legal actions on the same turn without a new reveal or reward. Reset on a new observation, a ruin outcome or a turn handoff. The simulator does not validate game legality or pick its own moves.

Use `branch.board` for the structured forecast. Its categories are terrain, structure, unit type, unit owner, city owner and resource. Its economy fields are stars divided by 30, income divided by 20, city count divided by 10 and unit count divided by 20. HP is a fraction of maximum. The compact latent tensors `branch.h` and `branch.z` receive recurrent predictions from structured memory. `branch.raw` is the direct neural readout of those tensors. Keep the whole branch state for subsequent actions.

The pilot covers 11×11 Drylands maps with Strategist mirror self-play and fog of war. The metrics measure fidelity under supplied legal moves. No win-rate or live-search claim is implied. The checkpoint is separate from the production policy/value model.
"""
    (folder / "README.md").write_text(text)
    scripts = [*ROOT.glob("world_pilot_*.py"), *ROOT.glob("recursive_*.py")]
    extras = [RUN / "progress.json", RUN / "training.csv", RUN / "blind/evaluation.json",
              ROOT.parent / "docs/experiments/recursive_hour.md", RUN / "fidelity.png"]
    archive = folder / f"{PREFIX}.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for path in [folder/"README.md", folder/"predictor.pt", folder/"example.npz", *scripts, *extras]:
            if path.exists():
                out.write(path, path.name)
    print("saved", archive, archive.stat().st_size)
    import tempfile
    with tempfile.TemporaryDirectory() as work:
        with zipfile.ZipFile(archive) as source:
            source.extractall(work)
        subprocess.run([sys.executable, "-E", str(Path(work)/"recursive_predictor.py")], cwd=work, check=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--folder", default="release")
    args = parser.parse_args()
    directory = RUN / args.folder
    release(args.name, directory)
    package(args.name, directory)
