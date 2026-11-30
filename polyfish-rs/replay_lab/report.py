"""Validate review coverage, aggregate findings, and compare paired replay runs."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import statistics


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+"\n")


def selection(arm):
    manifest=json.loads((arm.parent/"manifest.json").read_text())
    selected={g["game_id"]:g for g in manifest["selected"]}
    assert selected and len(selected)==len(manifest["selected"]),"Empty or duplicate selection"
    return selected


def reviews(arm):
    packets={p.stem:json.loads(p.read_text()) for p in (arm/"packets").glob("g*.json")}
    assert set(packets)==set(selection(arm)),"Incomplete review packets"
    grouped=defaultdict(list)
    all_reviews=[]
    for game_id,packet in sorted(packets.items()):
        review=json.loads((arm/"reviews"/f"{game_id}.json").read_text())
        assert review["game_id"]==game_id
        assert sorted(review["whole_turns_reviewed"])==sorted(t["turn"] for t in packet["turns"]),(game_id,"turn coverage")
        turns={t["turn"] for t in packet["turns"]}
        plies={a[0] for t in packet["turns"] for a in t["actions"]}
        for finding in review["findings"]:
            assert set(finding["turns"]) <= turns,(game_id,"unknown turn")
            assert set(finding["plies"]) <= plies,(game_id,"unknown own ply")
            assert finding["confidence"] in ("high","medium","low")
            assert finding["status"] in ("observed_pattern","counterfactual_hypothesis")
            grouped[finding["mechanism"]].append({"game_id":game_id,**finding})
        all_reviews.append(review)
    report={"reviewed_games":len(all_reviews),"reviewers":dict(Counter(r["reviewer"] for r in all_reviews)),
        "mechanisms":[{"mechanism":k,"distinct_games":len(set(x["game_id"] for x in v)),"findings":v}
                      for k,v in sorted(grouped.items(),key=lambda kv:-len(set(x["game_id"] for x in kv[1])))],
        "note":"Mechanism names are reviewer labels; semantic merging is a separate evidence-linked synthesis."}
    write(arm/"review_index.json",report)
    print(json.dumps({"reviewed_games":len(all_reviews),"mechanisms":len(grouped)}))


def compare(baseline,candidate):
    expected=selection(baseline)
    assert expected==selection(candidate),"Different matchup manifests"
    baseline_rows={g:json.loads((baseline/g/"result.json").read_text()) for g in expected if (baseline/g/"result.json").exists()}
    candidate_rows={g:json.loads((candidate/g/"result.json").read_text()) for g in expected if (candidate/g/"result.json").exists()}
    assert set(baseline_rows)==set(candidate_rows)==set(expected),"Incomplete paired runs"
    rows=[]
    for game_id,b in sorted(baseline_rows.items()):
        c=candidate_rows[game_id]
        for result in (b,c):
            assert all(result[k]==expected[game_id][k] for k in ("game_id","seed","model_player","tribe1","tribe2")),"Result does not match manifest"
        initial=[json.loads((arm/game_id/"initial_state.json").read_text()) for arm in (baseline,candidate)]
        assert initial[0]==initial[1],f"Different initial boards: {game_id}"
        original=json.loads((baseline/game_id/"commands.json").read_text())
        changed=json.loads((candidate/game_id/"commands.json").read_text())
        first=next((i for i,(x,y) in enumerate(zip(original,changed)) if x!=y),None)
        if first is None and len(original)!=len(changed):
            first=min(len(original),len(changed))
        rows.append({"game_id":game_id,"score_result":[b["score_result"],c["score_result"]],
            "rules_result":[b["rules_result"],c["rules_result"]],"end_reason":[b["end_reason"],c["end_reason"]],
            "final_score_margin":[b["final_scores"][0]-b["final_scores"][1],c["final_scores"][0]-c["final_scores"][1]],
            "turn":[b["turn"],c["turn"]],"first_changed_ply":first})
    settings=[json.loads((arm/"settings.json").read_text()) for arm in (baseline,candidate)]
    keys=set(settings[0])|set(settings[1])
    differences={k:[s.get(k) for s in settings] for k in sorted(keys) if settings[0].get(k)!=settings[1].get(k)}
    result={"baseline":str(baseline),"candidate":str(candidate),"games":len(rows),"settings_differences":differences,
        "score_wins":[sum(r["score_result"][i]=="win" for r in rows) for i in (0,1)],
        "terminal_wins":[sum(r["rules_result"][i]=="win" for r in rows) for i in (0,1)],
        "mean_score_margin":[statistics.mean(r["final_score_margin"][i] for r in rows) for i in (0,1)],
        "identical_trajectories":sum(r["first_changed_ply"] is None for r in rows),
        "score_flips":dict(Counter("->".join(r["score_result"]) for r in rows)),"per_game":rows}
    write(candidate/"comparison.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="per_game"},indent=2))


def verify(root):
    manifest=json.loads((root/"manifest.json").read_text())
    assert len({(g["seed"],g["model_player"]) for g in manifest["selected"]})==len(manifest["selected"])
    checked=0
    for g in manifest["selected"]:
        folder=root/"baseline"/g["game_id"]
        packet=json.loads((root/"baseline/packets"/f'{g["game_id"]}.json').read_text())
        events=[json.loads(x) for x in (folder/"events.jsonl").read_text().splitlines()]
        own=[e for e in events if e["player"]==g["model_player"]]
        actions=[a for t in packet["turns"] for a in t["actions"]]
        assert [(e["ply"],e["move"]) for e in own]==[(a[0],a[1]) for a in actions]
        assert all(t["complete"] for t in packet["turns"][:-1]),"Missing turn ending"
        assert "truth_before" not in json.dumps(packet) and "truth_after" not in json.dumps(packet)
        for e in own:
            obs=e["observation"]
            visible={t[0] for t in obs["tiles"]}
            assert all(u[1] in visible for u in obs["visible_enemy_units"])
            assert all(c[0] in visible for c in obs["visible_enemy_cities"])
        checked+=len(own)
    value={"games":len(manifest["selected"]),"own_actions_preserved":checked,"observations_checked":checked,
           "checks":["unique seed-seat sample","complete own-turn action preservation","no raw truth in decision packet",
                     "visible enemies restricted to explored tiles","all non-final turns complete"]}
    write(root/"verification.json",value)
    print(json.dumps(value))


def results(root):
    manifest=json.loads((root/"manifest.json").read_text())
    arms=[]
    total_plies=0
    for settings_path in sorted(root.glob("*/settings.json")):
        arm=settings_path.parent
        rows=[json.loads((arm/g["game_id"]/"result.json").read_text()) for g in manifest["selected"]
              if (arm/g["game_id"]/"result.json").exists()]
        total_plies+=sum(r["plies"] for r in rows)
        if not rows:
            continue
        terminal_turns=[r["turn"] for r in rows if r["rules_result"]=="win"]
        arms.append({"arm":arm.name,"games":len(rows),"complete":len(rows)==len(manifest["selected"]),
            "score":dict(Counter(r["score_result"] for r in rows)),
            "rules":dict(Counter(r["rules_result"] or "unresolved" for r in rows)),
            "mean_score_margin":statistics.mean(r["final_scores"][0]-r["final_scores"][1] for r in rows),
            "median_terminal_win_turn":statistics.median(terminal_turns) if terminal_turns else None,
            "settings":json.loads(settings_path.read_text())})
    with Path(manifest["checkpoint_source"]).open("rb") as f:
        production_hash=hashlib.file_digest(f,"sha256").hexdigest()
    summary={"sampled_matchups":len(manifest["selected"]),"distinct_map_seeds":len({g["seed"] for g in manifest["selected"]}),
        "arms":arms,"full_game_runs_including_repeats":sum(a["games"] for a in arms),"full_game_plies":total_plies,
        "production_checkpoint_unchanged":production_hash==manifest["checkpoint_sha256"],
        "production_checkpoint_sha256":production_hash,
        "scope":"Adaptive development batch versus Greedy. No held-out transfer or sample-efficiency result. Branch continuations and inference probes are additional work, excluded from full-game counts."}
    write(root/"results.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="arms"}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="command",required=True)
    a=s.add_parser("reviews");a.add_argument("arm",type=Path)
    a=s.add_parser("compare");a.add_argument("baseline",type=Path);a.add_argument("candidate",type=Path)
    a=s.add_parser("verify");a.add_argument("root",type=Path)
    a=s.add_parser("results");a.add_argument("root",type=Path)
    args=p.parse_args()
    if args.command=="reviews": reviews(args.arm)
    elif args.command=="compare": compare(args.baseline,args.candidate)
    elif args.command=="verify": verify(args.root)
    else: results(args.root)


if __name__=="__main__": main()
