"""An explicit destination-head temperature experiment; no training or code changes."""
import argparse
import json
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from run import digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("source",type=Path)
p.add_argument("output",type=Path)
p.add_argument("--target-scale",type=float,required=True)
args=p.parse_args()
if args.source.resolve()==args.output.resolve() or args.output.exists():
    raise ValueError("Write a new candidate checkpoint, never replace an existing one")
if not 0 < args.target_scale <= 1:
    raise ValueError("This experiment only softens the target head")
weights=load_file(str(args.source))
original={k:v.clone() for k,v in weights.items()}
assert weights["pi_target.weight"].shape==(1,64,1,1)
weights["pi_target.weight"]*=args.target_scale
with safe_open(str(args.source),framework="pt") as f:
    metadata=f.metadata()
save_file(weights,str(args.output),metadata=metadata)
loaded=load_file(str(args.output))
assert set(original)==set(loaded)
changed=[k for k in original if not torch.equal(original[k],loaded[k])]
assert changed==["pi_target.weight"],changed
assert all(torch.isfinite(v).all() for v in loaded.values())
report={"source":str(args.source.resolve()),"source_sha256":digest(args.source),
    "output":str(args.output.resolve()),"output_sha256":digest(args.output),"target_scale":args.target_scale,
    "changed_tensors":changed,"changed_parameters":int((original["pi_target.weight"]!=loaded["pi_target.weight"]).sum()),
    "total_parameters":sum(v.numel() for v in loaded.values()),
    "hypothesis":"Soften excessive destination preference; test tactical candidate admission and whole-turn outcomes.",
    "limitations":"Positive scaling preserves learned destination order; changes strength relative to heuristic and actions without a target. Cannot restore removed EndTurn."}
args.output.with_suffix(".edit.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
