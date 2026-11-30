"""Compare a checkpoint edit on identical saved observations and candidate sets."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from compact import read_lines,key


def softmax(xs):
    m=max(xs); ex=[math.exp(x-m) for x in xs]; total=sum(ex)
    return [x/total for x in ex]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--cases",default="g22:157,g24:343")
    args=p.parse_args()
    root=args.root.resolve(); candidate=args.candidate.resolve()
    out=root/(candidate.stem+"_probes");out.mkdir(exist_ok=True)
    summary=[]
    for case in args.cases.split(","):
        game_id,ply=case.split(":");ply=int(ply)
        folder=root/"baseline"/game_id
        events=read_lines(folder/"events.jsonl")
        event=next(e for e in events if e["ply"]==ply)
        own=[e for e in events if e["player"]==event["player"]]
        traces=read_lines(folder/"search.jsonl")
        assert len(own)==len(traces),"Automatic moves require explicit trace alignment"
        trace=traces[own.index(event)]
        assert key(trace["chosen"]["move"])==key(event["command"])
        state=max((s for s in read_lines(folder/"turn_states.jsonl") if s["ply"]<=ply),key=lambda s:s["ply"])
        config={"state":state["state"],"prefix":[e["command"] for e in events if state["ply"]<=e["ply"]<ply],
                "goal":trace["goal"],"candidates":[c["move"] for c in trace["candidates"]]}
        predictions=[]
        for name,model in [("baseline",root/"baseline.safetensors"),("candidate",candidate)]:
            result_path=out/f"{game_id}_{ply}_{name}.json"
            config.update(checkpoint=str(model),output=str(result_path))
            config_path=out/f"{game_id}_{ply}_{name}_config.json"
            config_path.write_text(json.dumps(config))
            env={k:v for k,v in os.environ.items() if not k.startswith("POLYFISH_")}
            subprocess.run([str(root/"replay_lab_probe"),str(config_path)],env=env,check=True)
            predictions.append(json.loads(result_path.read_text()))
        before,after=[softmax([c["logit"] for c in r["candidates"]]) for r in predictions]
        original=[math.exp(c["score"])-1e-9 for c in trace["candidates"]]
        heuristic=[2*b-n for b,n in zip(original,before)]
        if min(heuristic)<-1e-5 or abs(sum(heuristic)-1)>1e-4:
            raise ValueError("Baseline inference does not reproduce recorded mixture; probe invalid")
        modified=[0.5*(h+n) for h,n in zip(heuristic,after)]
        order=sorted(range(len(modified)),key=lambda i:-modified[i])
        rows=[]
        for i,c in enumerate(predictions[0]["candidates"]):
            rows.append({**c,"old_rank":i+1,"new_rank":order.index(i)+1,"old_net_p":before[i],
                         "new_net_p":after[i],"heuristic_p":heuristic[i],"old_blend_p":original[i],"new_blend_p":modified[i],
                         "old_admitted":i<4,"new_admitted":order.index(i)<4})
        result={"game_id":game_id,"ply":ply,"turn":event["turn"],"recorded_choice":event["move"],
                "value_unchanged_abs_error":abs(predictions[0]["raw_value"]-predictions[1]["raw_value"]),
                "method":"Same saved observation and recorded gated candidates. Original heuristic distribution recovered from recorded 50/50 mixture; no search rerun or agent-memory reconstruction.",
                "candidates":rows}
        (out/f"{game_id}_{ply}_comparison.json").write_text(json.dumps(result,indent=2)+"\n")
        summary.append(result)
        print(json.dumps({"game_id":game_id,"ply":ply,"top5":[(rows[i]["description"],rows[i]["old_rank"],rows[i]["new_rank"]) for i in order[:5]]}))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":main()
