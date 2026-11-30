use polyfish::ai::eval_backend::{self, PlayerBackend};
use polyfish::ai::eval_server::EvalServerConfig;
use polyfish::ai::network::PolyZeroNet;
use polyfish::ai::oracle_macro::{MacroGoal,OrderKind,Stance};
use polyfish::game::Game;
use serde_json::{Value,json};
use std::sync::Arc;

fn snapshot(g:&Game,p:i32)->Value {
    json!({"turn":g.state.settings.turn,"players":([p,3-p].iter().map(|pid|{
        let t=&g.state.tribes[pid];json!({"player":pid,"stars":t.stars,"score":t.score,
            "spt":polyfish::functions::get_tribe_spt(&g.state,t),
            "cities":t.cities.iter().map(|c|c.idx).collect::<Vec<_>>(),
            "units":t.units.iter().map(|u|json!([u.id,u.coords.idx,format!("{:?}",u.unit_type),u.health])).collect::<Vec<_>>()})}).collect::<Vec<_>>())})
}

fn main() -> Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=std::env::args().collect();
    let c:Value=serde_json::from_str(&std::fs::read_to_string(&args[1])?)?;
    let checkpoint=c["checkpoint"].as_str().unwrap();
    let device=eval_backend::select_device()?;
    let vs=unsafe{candle_nn::VarBuilder::from_mmaped_safetensors(&[checkpoint],candle_core::DType::F32,&device)?};
    let net=Arc::new(PolyZeroNet::new(vs)?);
    let (_servers,_other,eval,_)=eval_backend::build_two_player_evaluators(
        eval_backend::resolve_eval_backend_kind("metal")?,1,
        EvalServerConfig{max_batch:64,coalesce_timeout:std::time::Duration::from_micros(100),cache_capacity:Some(1024),pipeline_workers:1},
        PlayerBackend{model_path:checkpoint,candle_net:&net},None);
    let mut game=Game{state:serde_json::from_value(c["state"].clone())?};
    for command in c["prefix"].as_array().unwrap() {
        let mv=game.legal_moves().into_iter().find(|m|m.serialize()==*command).expect("illegal replay prefix");
        game.play_move(mv.as_ref());
    }
    let pid=game.state.settings.current_player_turn_id;
    if let Some(first)=c.get("forced_first") {
        let initial=snapshot(&game,pid);
        let forced=game.clone_for_mcts(pid).legal_moves().into_iter().find(|m|m.serialize()==*first).expect("forced move not observer legal");
        let first_row=json!({"turn":game.state.settings.turn,"player":pid,"move":forced.describe(&game.state),"command":first});
        let mv=game.legal_moves().into_iter().find(|m|m.serialize()==*first).expect("forced move not legal");
        game.play_move(mv.as_ref());
        let params=polyfish::ai::macro_agent::MacroParams{k:6,sims:64,leaf:polyfish::ai::macro_agent::MacroLeaf::NetAsym,
            root_prior_w:0.05,rollout_nn_w:1.0,rollout_nn_min_depth:1,leaf_batch:1,..Default::default()};
        let mut own=polyfish::ai::macro_mcts::MacroMctsAgent::new(&eval,params);
        let greedy=polyfish::ai::heuristic_mcts::GreedyHeuristicAgent::new();
        let stop=game.state.settings.turn+c["rounds"].as_i64().unwrap_or(30) as i32;
        let mut moves=vec![first_row];
        let mut boundaries=Vec::new();
        while !polyfish::functions::is_game_over(&game.state) && game.state.settings.turn<stop && moves.len()<1000 {
            let actor=game.state.settings.current_player_turn_id;
            let mv=if actor==pid{own.select_move(&mut game.clone())}else{greedy.select_move(&mut game.clone())}.unwrap();
            moves.push(json!({"turn":game.state.settings.turn,"player":actor,"move":mv.describe(&game.state),"command":mv.serialize()}));
            game.play_move(mv.as_ref());
            if game.state.settings.current_player_turn_id!=actor {boundaries.push(snapshot(&game,pid));}
        }
        let alive:Vec<_>=game.state.tribes.iter().filter(|(_,t)|t.killed_turn<=0 && t.resigned_turn<=0).map(|(p,_)|*p).collect();
        let output=json!({"initial":initial,"final":snapshot(&game,pid),"moves":moves,"boundaries":boundaries,"survivors":alive,
            "terminal":polyfish::functions::is_game_over(&game.state),
            "limitation":"Symmetric fresh agent memory after forced first action; not historical agent continuation."});
        std::fs::write(c["output"].as_str().unwrap(),serde_json::to_vec_pretty(&output)?)?;
        return Ok(());
    }
    let view=game.clone_for_mcts(pid);
    let goal=MacroGoal {stance:match c["goal"]["stance"].as_str().unwrap(){"Grow"=>Stance::Grow,"Arm"=>Stance::Arm,"Unlock"=>Stance::Unlock,"Save"=>Stance::Save,_=>panic!("stance")},
        orders:c["goal"]["orders"].as_array().unwrap().iter().map(|a|(
            match a[0].as_str().unwrap(){"Expand"=>OrderKind::Expand,"Attack"=>OrderKind::Attack,"Defend"=>OrderKind::Defend,_=>panic!("order")},
            a[1].as_i64().unwrap() as i32)).collect(),..Default::default()};
    let features=polyfish::ai::features::state_to_cpu_features_goal(&view.state,pid,None,Some(&goal)).unwrap();
    let feature_dump=json!({"spatial":features.spatial,"player":features.player});
    let result=eval.evaluate(vec![features]);
    let moves:Vec<_>=c["candidates"].as_array().unwrap().iter().map(|cmd|
        view.legal_moves().into_iter().find(|m|m.serialize()==*cmd).expect("candidate not observer legal")).collect();
    let logits=polyfish::ai::search::policy_composer::compute_move_log_probs_raw(&result[0].2,&moves,view.state.settings.size as usize);
    let output=json!({"raw_value":result[0].0,"features":feature_dump,"raw_target_logits":result[0].2.target_spatial,
        "candidates":moves.iter().zip(logits).map(|(m,l)|json!({"command":m.serialize(),"description":m.describe(&view.state),"logit":l})).collect::<Vec<_>>()});
    std::fs::write(c["output"].as_str().unwrap(),serde_json::to_vec_pretty(&output)?)?;
    Ok(())
}
