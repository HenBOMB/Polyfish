"""Compact passive traces into complete-turn, observation-safe review packets."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(command):
    if isinstance(command,str):
        command=json.loads(command)
    return json.dumps(command,sort_keys=True,separators=(",",":"))


def short(command):
    if isinstance(command,str):
        command=json.loads(command)
    return "/".join(f"{k}={v}" for k,v in command.items())


def own_summary(own):
    return {k:own[k] for k in ("stars","spt","score","cities","units","techs")}


def metrics(events,result):
    pid=result["model_player"]
    starts=[]
    seen=set()
    for e in events:
        if e["player"]==pid and e["turn"] not in seen:
            starts.append(e)
            seen.add(e["turn"])
    leads={}
    for metric in ("score","spt","army_cost"):
        differences=[e["truth_before"][0][metric]-e["truth_before"][1][metric] for e in starts]
        leads[metric+"_mean_turn_lead"]=round(statistics.mean(differences),3) if differences else None
    leads["cities_mean_turn_lead"]=round(statistics.mean(
        len(e["truth_before"][0]["cities"])-len(e["truth_before"][1]["cities"]) for e in starts),3) if starts else None
    leads["cities_lost"]=sum(len({c[0] for c in e["truth_before"][0]["cities"]}-
                                  {c[0] for c in e["truth_after"][0]["cities"]}) for e in events)
    leads["cities_gained"]=sum(len({c[0] for c in e["truth_after"][0]["cities"]}-
                                    {c[0] for c in e["truth_before"][0]["cities"]}) for e in events)
    leads["final_score_margin"]=result["final_scores"][0]-result["final_scores"][1]
    leads["turn10"]=next(({k:e["truth_before"][0][k] if k!="cities" else len(e["truth_before"][0][k])
                         for k in ("score","spt","army_cost","cities")} for e in starts if e["turn"]==10),None)
    return leads


def compact_game(folder):
    result=json.loads((folder/"result.json").read_text())
    events=read_lines(folder/"events.jsonl")
    traces=read_lines(folder/"search.jsonl")
    own_events=[e for e in events if e["player"]==result["model_player"]]
    # Traces can omit automatic selections; match monotonically by turn and command.
    trace_by_ply={}
    trace_index=0
    for e in own_events:
        if trace_index < len(traces):
            t=traces[trace_index]
            if (t["turn"],t["player"],key(t["chosen"]["move"]))==(e["turn"],e["player"],key(e["command"])):
                trace_by_ply[e["ply"]]=t
                trace_index+=1
    if trace_index!=len(traces):
        raise ValueError(f"{folder}: {len(traces)-trace_index} unmatched search rows")
    turns=[]
    known_tiles={}
    for e in own_events:
        obs=e["observation"]
        if not turns or turns[-1]["turn"]!=e["turn"]:
            turns.append({"turn":e["turn"],"start":own_summary(obs["own"]),
                          "enemy_seen":{"units":obs["visible_enemy_units"],"cities":obs["visible_enemy_cities"],
                                        "public_score":obs["public_enemy_score"],"memory":obs["enemy_memory"]},
                          "actions":[],"map_updates":[],"search_counts":{"decisions":0,"single_visited":0,"overrides":0},"probes":[]})
        turn=turns[-1]
        for observation in (obs,e["after_observation"]):
            changes=[tile for tile in observation["tiles"] if known_tiles.get(tile[0])!=tile]
            if changes:
                turn["map_updates"].append([e["ply"],"before" if observation is obs else "after",changes])
                known_tiles.update({tile[0]:tile for tile in changes})
        action=[e["ply"],e["move"]]
        t=trace_by_ply.get(e["ply"])
        if t:
            visited={key(c["move"]):c for c in t["micro"]}
            candidates=t["candidates"]
            chosen_rank=next((i+1 for i,c in enumerate(candidates) if key(c["move"])==key(e["command"])),None)
            visits_count=sum(c["visits"]>0 for c in t["micro"])
            turn["search_counts"]["decisions"]+=1
            turn["search_counts"]["single_visited"]+=int(visits_count==1)
            turn["search_counts"]["overrides"]+=int(chosen_rank is not None and chosen_rank>1)
            alternatives=[]
            for c in candidates:
                if key(c["move"])==key(e["command"]):
                    continue
                m=visited.get(key(c["move"]),{})
                alternatives.append([c["move_type"],short(c["move"]),round(c["score"],3),m.get("visits"),
                                     round(m["q"],3) if m.get("q") is not None else None])
                if len(alternatives)==2:
                    break
            if alternatives and chosen_rank is not None and chosen_rank>1 and len(turn["probes"])<2:
                turn["probes"].append({"ply":e["ply"],"chosen_rank":chosen_rank,"alternatives":alternatives})
        goal=e.get("macro",{}).get("goal")
        if turn.get("goal")!=goal:
            if "goal" not in turn:
                turn["goal"]=goal
                ballot=e.get("macro",{}).get("ballot") or []
                turn["ballot_visits"]=[b["visits"] for b in ballot]
            else:
                turn.setdefault("goal_changes",[]).append([e["ply"],goal])
        before=obs["own"]
        after=e["after_observation"]["own"]
        action.append([before["stars"],after["stars"]])
        prior_enemy=obs["visible_enemy_units"]
        next_enemy=e["after_observation"]["visible_enemy_units"]
        if prior_enemy!=next_enemy:
            turn.setdefault("enemy_changes",[]).append([e["ply"],next_enemy])
        turn["actions"].append(action)
        turn["end"]={k:after[k] for k in ("stars","spt","score","cities","techs")}
        starting_units={u[0]:u for u in turn["start"]["units"]}
        final_units={u[0]:u for u in after["units"]}
        turn["end"]["changed_units"]=[u for uid,u in final_units.items() if starting_units.get(uid)!=u]
        turn["end"]["lost_unit_ids"]=sorted(set(starting_units)-set(final_units))
        turn["enemy_seen_end"]={"units":e["after_observation"]["visible_enemy_units"],
                                "cities":e["after_observation"]["visible_enemy_cities"]}
        turn["complete"]=e["command"].get("moveType")==10
    if turns and not turns[-1]["complete"]:
        turns[-1]["partial_reason"]=result["end_reason"]
    packet={"game_id":result["game_id"],"seed":result["seed"],"model_player":result["model_player"],
        "tribes":[result["tribe1"],result["tribe2"]],
        "legend":{"map":"11x11, row-major tile i: x=i%11,y=i//11; only explored tiles included",
            "tile":["index","terrain","owner","road","structure:level","resource"],
            "unit":["id","tile","type","HP","moved","attacked"],"enemy_unit":["id","tile","type","HP"],
            "city":["tile","level","population","progress"],
            "alternatives":["type","serialized command","ranking score","visits (null=not admitted)","Q (null=unevaluated)"],
            "search":"rank among gated candidates; these are NOT all engine-legal moves; Q may inherit tree visits",
            "memory":["tile","last-seen type","last-seen turn"],
            "action":["global ply","action description","stars before/after"],
            "evidence":"raw_dir/events.jsonl uses global ply IDs; search.jsonl has complete candidates. Turn states retain engine truth separately. Top alternatives are omitted except at at most two search overrides/turn; absence is not evidence of no alternative."},
        "turns":turns,
        "outcome_hindsight_only":{k:result[k] for k in ("score_result","rules_result","end_reason","turn","plies","final_scores")},
        "dominance_hindsight_only":metrics(events,result),
        "coverage":{"own_plies":len(own_events),"traced_plies":len(traces),"turns":len(turns)},
        "raw_dir":str(folder)}
    return packet


def summarize(arm,packets):
    results=[json.loads((arm/p["game_id"]/"result.json").read_text()) for p in packets]
    return {"games":len(results),"score_results":dict(Counter(r["score_result"] for r in results)),
        "rules_results":dict(Counter(r["rules_result"] or "unresolved" for r in results)),
        "end_reasons":dict(Counter(r["end_reason"] for r in results)),
        "median_terminal_win_turn":statistics.median([r["turn"] for r in results if r["rules_result"]=="win"]) if any(r["rules_result"]=="win" for r in results) else None,
        "mean_score_margin":statistics.mean(p["dominance_hindsight_only"]["final_score_margin"] for p in packets) if packets else None,
        "per_game":[{"game_id":p["game_id"],**p["outcome_hindsight_only"],**p["dominance_hindsight_only"]} for p in packets]}


def render(packet):
    lines=[f'Game {packet["game_id"]} | seed {packet["seed"]} | model seat {packet["model_player"]} | tribes {packet["tribes"]}',
        'Board: 11x11 row-major, x=tile%11,y=tile//11. Only own observation below. Units=id@tile:type/HP; cities=tile:level/population/progress.',
        'Read each complete turn before judging an action. Map/terrain updates, exact commands and alternatives remain in the companion JSON/raw files.',
        'A current turn goal may include a predicted fog target, not a confirmed village. No unseen enemy economy/units are included.',
        f'Raw evidence directory: {packet["raw_dir"]}']
    def units(rows):
        return ' '.join(f'{u[0]}@{u[1]}:{u[2]}/{u[3]:g}' for u in rows)
    for t in packet["turns"]:
        a,b=t["start"],t["end"]
        lines += [f'\nTURN {t["turn"]} | complete={t["complete"]} | goal={json.dumps(t["goal"],separators=(",",":"))}',
            f'Start: stars={a["stars"]} spt={a["spt"]} score={a["score"]}; cities={a["cities"]}; tech={a["techs"]}',
            'Own: '+units(a["units"]),
            f'Visible enemy: {units(t["enemy_seen"]["units"])}; cities={t["enemy_seen"]["cities"]}; public score={t["enemy_seen"]["public_score"]}']
        for ply,desc,stars in t["actions"]:
            lines.append(f'  p{ply}: {desc} | stars {stars[0]}->{stars[1]}')
        lines += [f'End: stars={b["stars"]} spt={b["spt"]} score={b["score"]}; cities={b["cities"]}; tech={b["techs"]}',
                  'Changed own units: '+units(b["changed_units"])+f'; lost IDs={b["lost_unit_ids"]}',
                  'Visible enemy at end: '+units(t["enemy_seen_end"]["units"]),
                  f'Search: {t["search_counts"]}; macro ballot visits={t["ballot_visits"]}']
    lines += ['\nOUTCOME — hindsight only, not evidence that a specific action was available or wrong:',
              json.dumps(packet["outcome_hindsight_only"]),json.dumps(packet["dominance_hindsight_only"])]
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",type=Path)
    args=parser.parse_args()
    packets=[]
    destination=args.arm/"packets"
    destination.mkdir(exist_ok=True)
    manifest=json.loads((args.arm.parent/"manifest.json").read_text())
    for entry in manifest["selected"]:
        folder=args.arm/entry["game_id"]
        packet=compact_game(folder)
        content=json.dumps(packet,separators=(",",":"))
        (destination/f'{packet["game_id"]}.json').write_text(content+"\n")
        (destination/f'{packet["game_id"]}.txt').write_text(render(packet))
        packets.append(packet)
        print(f'{packet["game_id"]}: {len(content):,} characters, {packet["coverage"]}')
    (args.arm/"summary.json").write_text(json.dumps(summarize(args.arm,packets),indent=2)+"\n")


if __name__=="__main__":
    main()
