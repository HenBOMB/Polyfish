use polyfish::ai::eval_backend::{self, PlayerBackend};
use polyfish::ai::eval_server::EvalServerConfig;
use polyfish::ai::heuristic_mcts::GreedyHeuristicAgent;
use polyfish::ai::macro_agent::{MacroLeaf, MacroParams};
use polyfish::ai::macro_mcts::MacroMctsAgent;
use polyfish::ai::network::PolyZeroNet;
use polyfish::game::Game;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;

fn snapshot(g: &Game) -> Value {
    json!({"turn":g.state.settings.turn,"acting":g.state.settings.current_player_turn_id,
        "game_over":polyfish::functions::is_game_over(&g.state),
        "players":(1..=2).map(|p| {
            let t=&g.state.tribes[&p];
            json!({"player":p,"score":t.score,"stars":t.stars,
                "spt":polyfish::functions::get_tribe_spt(&g.state,t),
                "cities":t.cities.iter().map(|c|json!({"tile":c.idx,"level":c.level,"population":c.population})).collect::<Vec<_>>(),
                "units":t.units.iter().map(|u|json!({"id":u.id,"tile":u.coords.idx,"hp":u.health,"kind":format!("{:?}",u.unit_type)})).collect::<Vec<_>>()})
        }).collect::<Vec<_>>()})
}

fn apply_named(g: &mut Game, name: &str) -> Value {
    let pov = g.state.settings.current_player_turn_id;
    let view = g.clone_for_mcts(pov);
    let visible = view.legal_moves();
    let candidate = visible
        .iter()
        .find(|m| m.describe(&view.state) == name)
        .unwrap_or_else(|| {
            panic!(
                "not observer-legal: {name}; options {:?}",
                visible
                    .iter()
                    .map(|m| m.describe(&view.state))
                    .collect::<Vec<_>>()
            )
        });
    let legal = g.legal_moves();
    let mv = legal
        .iter()
        .find(|m| m.serialize() == candidate.serialize())
        .expect("not true legal");
    let row =
        json!({"turn":g.state.settings.turn,"player":pov,"move":name,"command":mv.serialize()});
    g.play_move(mv.as_ref());
    row
}

fn params() -> MacroParams {
    MacroParams {
        k: 6,
        sims: 64,
        leaf: MacroLeaf::NetAsym,
        lambda: 1.0,
        rollout_lambda: 1.0,
        root_prior_w: 0.05,
        rollout_nn_w: 1.0,
        rollout_nn_min_depth: 1,
        leaf_batch: 1,
        ..Default::default()
    }
}

fn run_turn(g: &mut Game, agent: &mut MacroMctsAgent, use_greedy: bool, log: &mut Vec<Value>) {
    let pov = g.state.settings.current_player_turn_id;
    let turn = g.state.settings.turn;
    for _ in 0..160 {
        if polyfish::functions::is_game_over(&g.state)
            || g.state.settings.current_player_turn_id != pov
        {
            return;
        }
        let candidate = if use_greedy {
            GreedyHeuristicAgent::new().select_move(&mut g.clone())
        } else {
            agent.select_move(&mut g.clone())
        }
        .expect("no selected move");
        let legal = g.legal_moves();
        let mv = legal
            .iter()
            .find(|m| m.serialize() == candidate.serialize())
            .expect("selected move illegal");
        let (goals, visits) = agent.last_root_ballot();
        log.push(json!({"turn":turn,"player":pov,"move":mv.describe(&g.state),"command":mv.serialize(),
            "macro_goal":format!("{:?}",agent.committed_goal()),"macro_q":agent.last_root_q_raw(),
            "macro_ballot":goals.iter().zip(visits).map(|(g,n)|json!({"goal":format!("{g:?}"),"visits":n})).collect::<Vec<_>>(),
            "micro_q":agent.micro_root_q()}));
        g.play_move(mv.as_ref());
    }
    panic!("turn ply cap");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let config: Value = serde_json::from_str(&std::fs::read_to_string(&args[1])?)?;
    let original = Game {
        state: serde_json::from_str(&std::fs::read_to_string(config["state"].as_str().unwrap())?)?,
    };
    let out = Path::new(config["output"].as_str().unwrap());
    std::fs::create_dir_all(out)?;
    if config["mode"] == "legal" {
        let mut g = original;
        let mut log = Vec::new();
        for name in config["plan"].as_array().unwrap() {
            log.push(apply_named(&mut g, name.as_str().unwrap()));
        }
        let view = g.clone_for_mcts(g.state.settings.current_player_turn_id);
        let rows: Vec<_> = view
            .legal_moves()
            .iter()
            .map(|m| json!({"move":m.describe(&view.state),"command":m.serialize()}))
            .collect();
        std::fs::write(
            out.join("legal.json"),
            serde_json::to_vec_pretty(&json!({"position":snapshot(&g),"legal":rows,"played":log}))?,
        )?;
        std::fs::write(out.join("state.json"), serde_json::to_vec(&g.state)?)?;
        println!("{} legal actions; {:?}", rows.len(), snapshot(&g));
        return Ok(());
    }
    let checkpoint = config["checkpoint"].as_str().unwrap();
    let device = eval_backend::select_device()?;
    let kind = eval_backend::resolve_eval_backend_kind("metal")?;
    let vs = unsafe {
        candle_nn::VarBuilder::from_mmaped_safetensors(
            &[checkpoint],
            candle_core::DType::F32,
            &device,
        )?
    };
    let net = Arc::new(PolyZeroNet::new(vs)?);
    let (_servers, _other, eval, _) = eval_backend::build_two_player_evaluators(
        kind,
        1,
        EvalServerConfig {
            max_batch: 64,
            coalesce_timeout: std::time::Duration::from_micros(100),
            cache_capacity: Some(65536),
            pipeline_workers: 1,
        },
        PlayerBackend {
            model_path: checkpoint,
            candle_net: &net,
        },
        None,
    );
    let pov = original.state.settings.current_player_turn_id;
    let rounds = config["rounds"].as_i64().unwrap_or(3) as i32;
    println!(
        "macro={:?} micro={:?}",
        params(),
        polyfish::ai::search::micro_mcts::micro_mcts_params()
    );
    let trace_bytes = || {
        std::env::var("POLYFISH_PLY_TRACE")
            .ok()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0)
    };
    let mut results = Vec::new();
    for branch in config["branches"].as_array().unwrap() {
        let name = branch["name"].as_str().unwrap();
        let trace_start = trace_bytes();
        let mut game = original.clone();
        let mut own = MacroMctsAgent::new(&eval, params());
        let mut enemy = MacroMctsAgent::new(&eval, params());
        let mut moves = Vec::new();
        if let Some(plan) = branch["plan"].as_array() {
            for m in plan {
                moves.push(apply_named(&mut game, m.as_str().unwrap()));
            }
            assert_ne!(
                game.state.settings.current_player_turn_id, pov,
                "plan must include EndTurn"
            );
        } else {
            run_turn(&mut game, &mut own, false, &mut moves);
        }
        std::fs::write(
            out.join(format!("{name}_after_turn.json")),
            serde_json::to_vec(&game.state)?,
        )?;
        let after_plan = snapshot(&game);
        let mut boundaries = Vec::new();
        while !polyfish::functions::is_game_over(&game.state)
            && game.state.settings.turn < original.state.settings.turn + rounds
        {
            let pid = game.state.settings.current_player_turn_id;
            if pid == pov {
                run_turn(&mut game, &mut own, false, &mut moves);
            } else {
                run_turn(
                    &mut game,
                    &mut enemy,
                    config["opponent"] != "macro",
                    &mut moves,
                );
            }
            boundaries.push(snapshot(&game));
        }
        let record = json!({"name":name,"trace_start":trace_start,"trace_end":trace_bytes(),"after_plan":after_plan,"boundaries":boundaries,"moves":moves,"final":snapshot(&game)});
        std::fs::write(
            out.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&record)?,
        )?;
        std::fs::write(
            out.join(format!("{name}_final_state.json")),
            serde_json::to_vec(&game.state)?,
        )?;
        println!("{name}: {}", snapshot(&game));
        results.push(record);
    }
    std::fs::write(
        out.join("results.json"),
        serde_json::to_vec_pretty(&results)?,
    )?;
    Ok(())
}
