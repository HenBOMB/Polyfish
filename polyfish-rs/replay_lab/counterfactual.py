"""Matched fresh-agent continuations of a reviewed decision's two legal actions."""
import argparse
import json
import os
from pathlib import Path
import subprocess

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("root",type=Path)
p.add_argument("--case",default="g24:343")
p.add_argument("--alternative",default='{"moveType":2,"src":69,"target":79}')
args=p.parse_args()
game_id,ply=args.case.split(":");ply=int(ply)
root=args.root.resolve()
base=json.loads((root/"target025_probes"/f"{game_id}_{ply}_baseline_config.json").read_text())
event=next(json.loads(x) for x in (root/"baseline"/game_id/"events.jsonl").read_text().splitlines() if json.loads(x)["ply"]==ply)
out=root/"counterfactuals";out.mkdir(exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.startswith("POLYFISH_")}
env.update(POLYFISH_NET_ROOT_SOURCE="main_net",POLYFISH_MICRO_MCTS_K="4",POLYFISH_MICRO_MCTS_SIMS="8")
for name,first in [("original",event["command"]),("alternative",json.loads(args.alternative))]:
    dest=out/f"{game_id}_{ply}_{name}.json"
    config={**base,"forced_first":first,"rounds":30,"output":str(dest)}
    cfg=out/f"{game_id}_{ply}_{name}_config.json";cfg.write_text(json.dumps(config))
    subprocess.run([str(root/"replay_lab_probe"),str(cfg)],env=env,check=True)
    result=json.loads(dest.read_text())
    print(json.dumps({"branch":name,"terminal":result["terminal"],"survivors":result["survivors"],"final":result["final"]}))
