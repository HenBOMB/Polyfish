"""Export CPU reference tensors for native action sequence parity checks."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from sequence_reference import (
    AR_PAD,
    STOP,
    CalibratedScorer,
    SequenceGenerator,
    SequenceRefiner,
    canonicalize,
    decode_staged,
    load_autoregressive,
    load_sequence_checkpoint,
    load_staged,
    save_sequence_checkpoint,
)


@torch.no_grad()
def export_fixture(
    output,
    backbone_digest,
    generator_path=None,
    refiner_path=None,
    features=None,
    autoregressive_path=None,
    masked_path=None,
    scorer_path=None,
    passes=0,
    calibration_path=None,
):
    """Use a synthetic pair of heads attached to the chosen frozen pilot."""
    torch.set_num_threads(2)
    torch.manual_seed(77485)
    if generator_path is None:
        generator = SequenceGenerator().eval()
        refiner = SequenceRefiner().eval()
        save_sequence_checkpoint(generator, output, backbone_digest)
        parent = hashlib.sha256((output / "generator.safetensors").read_bytes()).hexdigest()
        save_sequence_checkpoint(refiner, output, backbone_digest, parent)
    else:
        parent = hashlib.sha256(generator_path.read_bytes()).hexdigest()
        generator = load_sequence_checkpoint(
            generator_path.with_suffix(".pt"), backbone_digest=backbone_digest
        )
        refiner = load_sequence_checkpoint(
            refiner_path.with_suffix(".pt"), backbone_digest=backbone_digest, generator_digest=parent
        )
    if features is None:
        h = torch.randn(5, 32, 11, 11)
        z = torch.randn(5, 256).tanh()
        goal = torch.tensor(
            [[0, 2, 0], [1, 119, 0], [2, 121, 12], [0, 112, 0], [1, 70, 0]], dtype=torch.int32
        )
        root = torch.tensor(
            [[2, 0, 1, 192], [1, 110, 111, 192], [5, 80, 121, 12], [3, 12, 121, 192], [10, 121, 121, 192]],
            dtype=torch.int32,
        )
    else:
        saved = load_file(features)
        rows = torch.linspace(0, len(saved["root"]) - 1, steps=5).long()
        boards = saved["decision"][rows].long()
        h, z, goal, root = (
            saved["h"][boards].float(),
            saved["z"][boards].float(),
            saved["goal"][boards].int(),
            saved["root"][rows].int(),
        )
    logits = generator(h, z, goal, root)
    draft = canonicalize(logits.argmax(-1), root).int()
    repair, energy = refiner(h, z, goal, root, draft)
    repaired = canonicalize(repair.argmax(-1), root).int()
    fixture = {
        "h": h,
        "z": z,
        "goal": goal,
        "root": root,
        "generator_logits": logits,
        "draft": draft,
        "refiner_logits": repair,
        "energy": energy,
        "repaired": repaired,
    }
    if autoregressive_path is not None:
        model = load_autoregressive(autoregressive_path.with_suffix(".pt"), backbone_digest=backbone_digest)
        tokens, scores = model.decode(h, z, goal, root)
        fixture.update(
            autoregressive_logits=scores,
            autoregressive_tokens=tokens.int(),
            autoregressive_draft=tokens.masked_fill(tokens == AR_PAD, STOP).int(),
        )
    if masked_path is not None:
        mask_model = load_staged(masked_path.with_suffix(".pt"), backbone_digest=backbone_digest)
        scorer = (
            None
            if scorer_path is None
            else load_staged(scorer_path.with_suffix(".pt"), backbone_digest=backbone_digest)
        )
        if calibration_path is not None:
            scorer = CalibratedScorer(scorer, json.loads(calibration_path.read_text())["weights"]).eval()
        draft, value = decode_staged(mask_model, h, z, goal, root, passes=passes, scorer=scorer)
        fixture["staged_draft"] = draft.int()
        if value is not None:
            fixture["staged_energy"] = value
    save_file(fixture, output / "fixture.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone-sha256", required=True)
    parser.add_argument("--generator", type=Path, help="selected generator SafeTensors")
    parser.add_argument("--refiner", type=Path, help="selected refiner SafeTensors")
    parser.add_argument("--features", type=Path, help="verified board feature shard")
    parser.add_argument("--autoregressive", type=Path, help="selected autoregressive SafeTensors")
    parser.add_argument("--masked", type=Path)
    parser.add_argument("--scorer", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--passes", type=int, default=0)
    args = parser.parse_args()
    if (args.generator is None) != (args.refiner is None):
        parser.error("provide both trained heads or neither")
    args.output.mkdir(parents=True, exist_ok=False)
    export_fixture(
        args.output,
        args.backbone_sha256,
        args.generator,
        args.refiner,
        args.features,
        args.autoregressive,
        args.masked,
        args.scorer,
        args.passes,
        args.calibration,
    )
