"""Fit one verified destination preference with a closed-form, retention-weighted head edit."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file,save_file
from run import ROOT,digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("root",type=Path)
p.add_argument("--margin",type=float,default=3.0)
args=p.parse_args()
torch.set_num_threads(1)
spec=importlib.util.spec_from_file_location("polyfish_train",ROOT/"train.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
root=args.root.resolve()
weights=load_file(str(root/"baseline.safetensors"))
model=module.PolyZeroNet(169,10,11,11)
model.load_state_dict(weights,strict=True);model.eval()
latents=[]; parity=[]
for case in ("g24_343","g22_157"):
    probe=json.loads((root/"target025_probes"/f"{case}_baseline.json").read_text())
    features=probe["features"]
    captured=[]
    hook=model.pi_target.register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0].detach()))
    with torch.no_grad():
        policy,_,_=model(torch.tensor(features["spatial"]).reshape(1,169,11,11),torch.tensor(features["player"]).reshape(1,10))
    hook.remove()
    error=(policy["target_spatial"].flatten()-torch.tensor(probe["raw_target_logits"])).abs().max().item()
    assert error<0.002,(case,"Python/Rust target parity",error)
    parity.append({"case":case,"max_abs_error":error})
    latents.append(captured[0].reshape(64,121).T.double())
direction=latents[0][79]-latents[0][81]
old=weights["pi_target.weight"].flatten().double()
old_margin=float(direction@old)
rehearsal=torch.cat([x-x.mean(0) for x in latents])
metric=rehearsal.T@rehearsal/len(rehearsal)+torch.eye(64,dtype=torch.float64)*0.1
step=torch.linalg.solve(metric,direction)
delta=step*((args.margin-old_margin)/(direction@step))
updated={k:v.clone() for k,v in weights.items()}
updated["pi_target.weight"]=(old+delta).float().reshape(1,64,1,1)
out=root/"contrast.safetensors"
if out.exists():raise ValueError("Candidate already exists")
save_file(updated,str(out))
actual=load_file(str(out))
assert [k for k in weights if not torch.equal(weights[k],actual[k])]==["pi_target.weight"]
report={"source_sha256":digest(root/"baseline.safetensors"),"candidate_sha256":digest(out),
    "method":"Closed-form supervised linear-head correction, NOT a gradient-free reasoning-only WSP claim.",
    "teaching_case":"g24 turn16 ply343: target79 preferred to81; matched fresh-agent continuation flips loss25 towin26",
    "old_target_logit_margin":old_margin,"new_target_logit_margin":float(direction@actual["pi_target.weight"].flatten().double()),
    "changed_parameters":64,"delta_l2":float(delta.norm()),"original_weight_l2":float(old.norm()),
    "retention":"Quadratic penalty on centered destination logits in the two diagnostic states only; not broad rehearsal.",
    "backend_parity":parity,"risk":"Single-case fit may regress other positions; keep isolated until full-game evaluation."}
out.with_suffix(".edit.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
