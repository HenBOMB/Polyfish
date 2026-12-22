"""Calibrate the trained scorer with repetition and position features on training maps."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from world_pilot_sequence_data import Sequences, sha256
from world_pilot_staged_sequence import (END, CalibratedScorer, calibration_features, canonical, evaluate_scorer,
                                         load_staged, model_input)


@torch.no_grad()
def inputs(scorer, data):
    eligible = (data.data["invalid"] > 0) & (data.data["invalid"] <= 4)
    eligible &= (data.data["draft"] < END).all(1) & (data.data["target"] < END).all(1)
    features, labels, differences = [], [], []
    for row_ids in torch.where(eligible)[0].split(128):
        batch = data.batch(row_ids, "cpu")
        draft = canonical(batch.draft)
        repaired = canonical(batch.target)
        x, bad = calibration_features(*scorer(*model_input(batch), draft), draft, batch.root, scorer.codes)
        y, good = calibration_features(*scorer(*model_input(batch), repaired), repaired, batch.root, scorer.codes)
        slot = torch.arange(4)[None]
        observed = slot < batch.invalid[:, None]
        features.extend((x[observed], y.flatten(0, 1)))
        labels.extend(((slot == batch.invalid[:, None] - 1)[observed].float(), torch.zeros(len(row_ids) * 4)))
        differences.append(bad - good)
    return torch.cat(features), torch.cat(labels), torch.cat(differences)


def fit(features, labels=None):
    linear = nn.Linear(features.shape[1], 1, bias=labels is not None)
    linear.weight.data.zero_()
    if linear.bias is not None:
        linear.bias.data.zero_()
    opt = torch.optim.LBFGS(linear.parameters(), max_iter=80, line_search_fn="strong_wolfe")
    positive = None if labels is None else (1 - labels.mean()) / labels.mean()

    def closure():
        opt.zero_grad()
        scores = linear(features).squeeze(1)
        loss = (F.softplus(-scores).mean() if labels is None
                else F.binary_cross_entropy_with_logits(scores, labels, pos_weight=positive))
        loss = loss + 0.001 * linear.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return linear.weight.detach().flatten().tolist(), 0. if linear.bias is None else linear.bias.detach().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scorer", "backbone", "split", "natural", "validation", "fresh-validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    split = json.loads(args.split.read_text())
    digest = sha256(args.backbone)
    scorer = load_staged(args.scorer, backbone_digest=digest)
    features, labels, differences = inputs(scorer, Sequences(args.natural / "train", digest, split["train"]))
    local, bias = fit(features, labels)
    energy, _ = fit(differences)
    weights = {"local": local, "bias": bias, "energy": energy}
    result = {"weights": weights, "training_pairs": len(differences), "training_local_labels": len(labels),
              "scorer_sha256": sha256(args.scorer), "validation": {}}
    model = CalibratedScorer(scorer, weights).eval()
    for name, path in (("original_generator", args.validation), ("masked_generator", args.fresh_validation)):
        dataset = Sequences(path / "validation", digest, split["validation"])
        result["validation"][name] = {"raw": evaluate_scorer(scorer, dataset, "cpu", 128),
                                     "calibrated": evaluate_scorer(model, dataset, "cpu", 128)}
    result["gate"] = all(value["calibrated"]["gate"] for value in result["validation"].values())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
