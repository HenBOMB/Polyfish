"""Resume the original executor with fresh teacher self-play and a separate validation block."""

import json

import torch

from goal_executor import OUT, SPLITS, collect
from goal_executor_train import Actor, epoch, export, load

RUN = OUT / "long"
SPLITS.update(continuation=(98301000, 288), check=(98302000, 48))


def main():
    torch.manual_seed(98431)
    torch.set_num_threads(5)
    RUN.mkdir(exist_ok=True)
    for split in ("continuation", "check"):
        collect(split)
    fresh, valid = load("continuation"), load("check")
    actor = Actor()
    base = torch.load(OUT / "actor.pt", map_location="cpu", weights_only=True)
    assert base["metrics"]["epoch"] == 28
    actor.load_state_dict(base["model"])
    opt = torch.optim.AdamW(actor.parameters(), lr=0.002)
    best = float("inf")
    with (RUN / "continuation.jsonl").open("x") as log:
        for i in range(17):
            if i == 9:
                opt.param_groups[0]["lr"] = 0.0007
            train = epoch(actor, fresh, opt) if i else None
            with torch.no_grad():
                check = epoch(actor, valid)
            row = {"epoch": i, "train": train, "valid": check}
            print(json.dumps(row), file=log, flush=True)
            print(i, "loss", check["loss"], "match", check["match"], "outcome", check["outcome"], flush=True)
            if check["loss"] < best - 1.0e-4:
                saved = i
                best = check["loss"]
                folder = RUN / f"epoch{i}"
                folder.mkdir(exist_ok=False)
                torch.save(
                    {
                        "model": actor.state_dict(),
                        "metrics": row,
                        "optimizer": opt.state_dict(),
                        "parent": "actor.pt:28",
                    },
                    folder / "actor.pt",
                )
                export(actor, folder)
            elif i - saved >= 4:
                break
    (RUN / "selection.json").write_text(json.dumps({"epoch": saved, "loss": best}) + "\n")


if __name__ == "__main__":
    main()
