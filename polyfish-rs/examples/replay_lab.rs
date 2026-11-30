use polyfish::ai::eval_backend::{self, PlayerBackend};
use polyfish::ai::eval_server::EvalServerConfig;
use polyfish::ai::heuristic_mcts::GreedyHeuristicAgent;
use polyfish::ai::macro_agent::{MacroLeaf, MacroParams};
use polyfish::ai::macro_mcts::MacroMctsAgent;
use polyfish::ai::network::PolyZeroNet;
use polyfish::game::Game;
use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::types::{MapSize, MapType, ModeType};
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

fn stats(g: &Game, pid: i32) -> Value {
    let t = &g.state.tribes[&pid];
    json!({"score":t.score,"stars":t.stars,"spt":polyfish::functions::get_tribe_spt(&g.state,t),
        "cities":t.cities.iter().map(|c|json!([c.idx,c.level,c.population,c.progress])).collect::<Vec<_>>(),
        "units":t.units.iter().map(|u|json!([u.id,u.coords.idx,format!("{:?}",u.unit_type),u.health,u.moved,u.attacked])).collect::<Vec<_>>(),
        "army_cost":t.units.iter().map(polyfish::rules::combat::unit_worth).sum::<i32>(),
        "kills":t.kills,"casualties":t.casualties,
        "techs":t.tech_vanilla.iter().filter(|x|x.discovered).map(|x|format!("{:?}",x.tech_type)).collect::<Vec<_>>(),
        "killed_turn":t.killed_turn,"resigned_turn":t.resigned_turn})
}

fn observation(g: &Game, pid: i32) -> Value {
    let view = g.clone_for_mcts(pid);
    let enemy = &view.state.tribes[&(3-pid)];
    let mut tiles: Vec<_> = view.state.tiles.iter().filter(|(_,t)|t.explorers.contains(&pid)).map(|(idx,t)| {
        json!([idx,format!("{:?}",t.terrain_type),t.owner,t.has_road,
            view.state.structures.get(idx).and_then(|x|x.as_ref()).map(|s|format!("{:?}:{}",s.structure_type,s.level)),
            view.state.resources.get(idx).and_then(|x|x.as_ref()).map(|r|format!("{:?}",r.resource_type))])
    }).collect();
    tiles.sort_by_key(|t|t[0].as_i64());
    json!({"own":stats(&view,pid),"public_enemy_score":enemy.score,"tiles":tiles,
        "visible_enemy_units":enemy.units.iter().map(|u|json!([u.id,u.coords.idx,format!("{:?}",u.unit_type),u.health])).collect::<Vec<_>>(),
        "visible_enemy_cities":enemy.cities.iter().map(|c|json!([c.idx,c.level])).collect::<Vec<_>>(),
        "enemy_memory":view.state.tribes[&pid].enemy_ghosts.iter().map(|(idx,x)|json!([idx,format!("{:?}",x.unit_type),x.turn])).collect::<Vec<_>>()})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let config: Value = serde_json::from_str(&std::fs::read_to_string(&args[1])?)?;
    let out = Path::new(config["output"].as_str().unwrap());
    std::fs::create_dir_all(out)?;
    let checkpoint = config["checkpoint"].as_str().unwrap();
    let device = eval_backend::select_device()?;
    let vs = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[checkpoint], candle_core::DType::F32, &device)? };
    let net = Arc::new(PolyZeroNet::new(vs)?);
    let (_servers, _other, eval, _) = eval_backend::build_two_player_evaluators(
        eval_backend::resolve_eval_backend_kind("metal")?, 1,
        EvalServerConfig {max_batch:64,coalesce_timeout:std::time::Duration::from_micros(100),cache_capacity:Some(65536),pipeline_workers:1},
        PlayerBackend {model_path:checkpoint,candle_net:&net},None);
    let params = MacroParams {k:6,sims:64,leaf:MacroLeaf::NetAsym,lambda:1.0,rollout_lambda:1.0,
        root_prior_w:0.05,rollout_nn_w:1.0,rollout_nn_min_depth:1,leaf_batch:1,..Default::default()};
    let mut agent = MacroMctsAgent::new(&eval,params);
    let greedy = GreedyHeuristicAgent::new();
    let pid = config["model_player"].as_i64().unwrap() as i32;
    let seed = config["seed"].as_i64().unwrap();
    let mut game = Game::new();
    game.state = generate(MapGenSettings {size:MapSize::Tiny,map_type:MapType::Drylands,
        tribes:vec![polyfish::eval_seeds::parse_core_tribe(config["tribe1"].as_str().unwrap(),polyfish::TribeType::Imperius),
            polyfish::eval_seeds::parse_core_tribe(config["tribe2"].as_str().unwrap(),polyfish::TribeType::Imperius)],seed,..Default::default()});
    game.state.initial_seed = seed;
    game.state.settings.mode = ModeType::from_repr(2).unwrap();
    game.state.settings.max_turns = 30;
    game.post_load();
    std::fs::write(out.join("initial_state.json"),serde_json::to_vec(&game.state)?)?;
    let mut events = std::io::BufWriter::new(std::fs::File::create(out.join("events.jsonl"))?);
    let mut states = std::io::BufWriter::new(std::fs::File::create(out.join("turn_states.jsonl"))?);
    let mut moves = Vec::new();
    let mut last_key = None;
    let mut own_ns = 0u128;
    let start = std::time::Instant::now();
    let capture = config["capture"].as_bool().unwrap_or(true);
    while !polyfish::functions::is_game_over(&game.state) && moves.len() < 500 {
        let actor = game.state.settings.current_player_turn_id;
        let turn = game.state.settings.turn;
        let key = (turn,actor);
        if last_key != Some(key) && capture {
            writeln!(states,"{}",json!({"ply":moves.len(),"turn":turn,"player":actor,"state":game.state}))?;
            last_key = Some(key);
        }
        let obs = if capture && actor == pid {observation(&game,pid)} else {Value::Null};
        let clock = std::time::Instant::now();
        let selected = if actor == pid {agent.select_move(&mut game.clone())} else {greedy.select_move(&mut game.clone())};
        if actor == pid {own_ns += clock.elapsed().as_nanos();}
        let mv = selected.expect("agent returned no legal move");
        let command = mv.serialize();
        assert!(game.legal_moves().iter().any(|m|m.serialize()==command),"illegal chosen move");
        let mut row = json!({"ply":moves.len(),"turn":turn,"player":actor,"move":mv.describe(&game.state),"command":command});
        if capture {
            row["observation"] = obs;
            row["truth_before"] = json!([stats(&game,pid),stats(&game,3-pid)]);
            if actor == pid {
                let (goals,visits) = agent.last_root_ballot();
                row["macro"] = json!({"goal":agent.committed_goal().map(|g|json!({"stance":format!("{:?}",g.stance),
                    "orders":g.orders.iter().map(|(k,t)|json!([format!("{k:?}"),t])).collect::<Vec<_>>()})),
                    "q":agent.last_root_q_raw(),"micro_q":agent.micro_root_q(),
                    "ballot":goals.iter().zip(visits).map(|(g,n)|json!({"goal":format!("{g:?}"),"visits":n})).collect::<Vec<_>>()});
            }
        }
        game.play_move(mv.as_ref());
        if capture {
            row["truth_after"] = json!([stats(&game,pid),stats(&game,3-pid)]);
            if actor==pid {row["after_observation"] = observation(&game,pid);}
            writeln!(events,"{row}")?;
        }
        moves.push(json!({"turn":turn,"player":actor,"command":command}));
    }
    events.flush()?;
    states.flush()?;
    let terminal = polyfish::functions::is_game_over(&game.state);
    let survivors:Vec<_> = game.state.tribes.iter().filter(|(_,t)|t.killed_turn<=0 && t.resigned_turn<=0).map(|(p,_)|*p).collect();
    let scores = [game.state.tribes[&pid].score,game.state.tribes[&(3-pid)].score];
    let score_result = if scores[0]>scores[1] {"win"} else if scores[0]<scores[1] {"loss"} else {"draw"};
    let rules_result = if terminal && survivors.len()==1 {Some(if survivors[0]==pid {"win"} else {"loss"})} else {None};
    let reason = if rules_result.is_some() {"elimination"} else if terminal {"engine_terminal"} else {"action_cap"};
    let result = json!({"game_id":config["game_id"],"seed":seed,"model_player":pid,"tribe1":config["tribe1"],"tribe2":config["tribe2"],
        "terminal":terminal,"end_reason":reason,"rules_result":rules_result,"score_result":score_result,
        "final_scores":scores,"turn":game.state.settings.turn,"plies":moves.len(),"wall_seconds":start.elapsed().as_secs_f64(),
        "model_seconds":own_ns as f64/1e9,"final_truth":[stats(&game,pid),stats(&game,3-pid)],
        "macro_params":format!("{params:?}"),"micro_params":format!("{:?}",polyfish::ai::search::micro_mcts::micro_mcts_params())});
    std::fs::write(out.join("commands.json"),serde_json::to_vec(&moves)?)?;
    std::fs::write(out.join("final_state.json"),serde_json::to_vec(&game.state)?)?;
    std::fs::write(out.join("result.json"),serde_json::to_vec_pretty(&result)?)?;
    println!("{result}");
    Ok(())
}
