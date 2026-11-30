use polyfish::ai::eco_plan_commit::EcoPlanCommit;
use polyfish::ai::eval_backend::{self, PlayerBackend};
use polyfish::ai::eval_server::{EvalServerConfig, Evaluator};
use polyfish::ai::macro_agent::{MacroLeaf, MacroParams};
use polyfish::ai::macro_exec::TurnCounters;
use polyfish::ai::macro_mcts::MacroMctsAgent;
use polyfish::ai::network::PolyZeroNet;
use polyfish::ai::oracle_macro::{
    LaneState, MacroGoal, OrderKind, Stance, compute_goal_aux, compute_macro_goal,
    expand_target_valid, tech_discipline_active,
};
use polyfish::ai::search::micro_mcts::{
    micro_mcts_params, micro_search_pick, turn_conditional_c_puct,
};
use polyfish::ai::search::net_root::{execute_turn_net_greedy, rank_view_net_or_cpu};
use polyfish::ai::search::unit_goals::{UnitGoalStore, reconcile_unit_goals};
use polyfish::game::Game;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;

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

fn board(g: &Game) -> Value {
    json!({"turn":g.state.settings.turn,"acting":g.state.settings.current_player_turn_id,
        "players":(1..=2).map(|p|{let t=&g.state.tribes[&p];json!({"player":p,"stars":t.stars,"score":t.score,
            "cities":t.cities.iter().map(|c|c.idx).collect::<Vec<_>>(),
            "units":t.units.iter().map(|u|json!({"id":u.id,"tile":u.coords.idx,"hp":u.health})).collect::<Vec<_>>()})}).collect::<Vec<_>>()})
}

fn value(eval: &Evaluator, g: &Game, pov: i32) -> Value {
    let mut raw = Vec::new();
    let mut blank = Vec::new();
    for p in [pov, 3 - pov] {
        let goal = compute_macro_goal(&g.state, p, 0);
        let f = polyfish::ai::features::state_to_cpu_features_goal(&g.state, p, None, Some(&goal))
            .unwrap();
        raw.push(eval.evaluate(vec![f])[0].0);
        let f =
            polyfish::ai::features::state_to_cpu_features_goal(&g.state, p, None, None).unwrap();
        blank.push(eval.evaluate(vec![f])[0].0);
    }
    json!({"scripted_values":raw,"scripted_asym":(raw[0]-raw[1])/2.0,"blank_values":blank,"blank_asym":(blank[0]-blank[1])/2.0})
}

fn micro_turn(
    original: &Game,
    goal: &MacroGoal,
    lane: &LaneState,
    eval: &Evaluator,
    force: bool,
) -> (Game, Vec<Value>) {
    let mut game = original.clone();
    let pov = game.state.settings.current_player_turn_id;
    let mut goal = goal.clone();
    let mut lane = lane.clone();
    let mut counters = TurnCounters::default();
    let mut units = UnitGoalStore::default();
    let mut eco = EcoPlanCommit::default();
    eco.update(&game.clone_for_mcts(pov).state, pov);
    let mut carry = None;
    let mut log = Vec::new();
    for ply in 0..160 {
        if game.state.settings.current_player_turn_id != pov
            || polyfish::functions::is_game_over(&game.state)
        {
            return (game, log);
        }
        let mut view = game.clone_for_mcts(pov);
        goal.orders.retain(|(kind, t)| {
            if *kind != OrderKind::Expand {
                return true;
            }
            let Some(tile) = view.state.tiles.get(t) else {
                return false;
            };
            !tile.explorers.contains(&pov)
                || (tile.owner == pov
                    && polyfish::functions::get_city_at(&view.state, *t).is_some())
                || expand_target_valid(&view.state, *t, pov)
        });
        reconcile_unit_goals(&view.state, pov, &goal, &mut units);
        let (ranked, net) = rank_view_net_or_cpu(
            &mut view,
            pov,
            &goal,
            &mut lane,
            &mut counters,
            1.0,
            Some(&units),
            Some(&eco),
            eval,
        );
        let aux = compute_goal_aux(
            &view.state,
            pov,
            &goal,
            counters.techs_bought,
            counters.tier3_bought,
            Some(&lane),
        );
        let gate = tech_discipline_active(&view.state, pov, &goal);
        let mut params = micro_mcts_params().unwrap();
        params.c_puct = turn_conditional_c_puct(game.state.settings.turn, params.c_puct);
        let (pick, next, q, trace, _) = micro_search_pick(
            &view,
            pov,
            &goal,
            &ranked,
            &aux,
            gate,
            eval,
            &params,
            carry.take(),
            net,
        );
        let idx = pick.unwrap_or(0);
        let predicted = ranked[idx].1.serialize();
        let forced = force && ply == 1;
        let command = if forced {
            json!({"moveType":1,"src":83,"target":73})
        } else {
            predicted.clone()
        };
        let legal = game.legal_moves();
        let mv = legal
            .iter()
            .find(|m| m.serialize() == command)
            .expect("not true legal");
        assert!(view.legal_moves().iter().any(|m| m.serialize() == command));
        let ranking_components = if ply == 1 {
            let candidates: Vec<_> = view
                .legal_moves()
                .into_iter()
                .filter(|m| ranked.iter().any(|(_, r)| r.serialize() == m.serialize()))
                .collect();
            let features = polyfish::ai::features::state_to_cpu_features_goal(
                &view.state,
                pov,
                None,
                Some(&goal),
            )
            .unwrap();
            let result = eval.evaluate(vec![features]);
            let logits = polyfish::ai::search::policy_composer::compute_move_log_probs_raw(
                &result[0].2,
                &candidates,
                view.state.settings.size as usize,
            );
            candidates
                .iter()
                .zip(logits)
                .map(|(m, l)| {
                    json!({
                        "command":m.serialize(), "net_logit":l,
                        "heuristic_score":polyfish::ai::scoring::score_move_with_unit_goals(
                            &view, m.as_ref(), Some(&units), Some(&eco)),
                    })
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        log.push(json!({"ply":ply,"move":mv.describe(&game.state),"command":command,"forced":forced,
            "predicted_command":predicted,"predicted_q":q,
            "ranking_components":ranking_components,
            "ranked":ranked.iter().map(|(s,m)|json!({"move":m.describe(&view.state),"command":m.serialize(),"score":s})).collect::<Vec<_>>(),
            "micro":trace.iter().map(|t|json!({"command":t.mv,"prior":t.prior,"visits":t.visits,"q":t.q})).collect::<Vec<_>>()}));
        carry = if command == predicted { next } else { None };
        counters.count(mv.as_ref());
        game.play_move(mv.as_ref());
    }
    panic!("micro turn did not finish")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let config: Value = serde_json::from_str(&std::fs::read_to_string(&args[1])?)?;
    let original = Game {
        state: serde_json::from_str(&std::fs::read_to_string(config["state"].as_str().unwrap())?)?,
    };
    let out = Path::new(config["output"].as_str().unwrap());
    std::fs::create_dir_all(out)?;
    let checkpoint = config["checkpoint"].as_str().unwrap();
    let device = eval_backend::select_device()?;
    let vs = unsafe {
        candle_nn::VarBuilder::from_mmaped_safetensors(
            &[checkpoint],
            candle_core::DType::F32,
            &device,
        )?
    };
    let net = Arc::new(PolyZeroNet::new(vs)?);
    let (_servers, _other, eval, _) = eval_backend::build_two_player_evaluators(
        eval_backend::resolve_eval_backend_kind("metal")?,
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
    let mut agent = MacroMctsAgent::new(&eval, params());
    let first = agent.select_move(&mut original.clone()).unwrap();
    let selected = agent.committed_goal().unwrap().clone();
    let lane = agent.committed_playstyle().clone();
    let (candidates, visits) = agent.last_root_ballot();
    let mut goals: Vec<_> = candidates
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, g)| (format!("root_{i}"), g))
        .collect();
    let ballot: Vec<_> = candidates
        .iter()
        .zip(visits)
        .map(|(g, n)| json!({"goal":format!("{g:?}"),"visits":n}))
        .collect();
    let root = json!({"chosen":first.describe(&original.state),"selected_goal":format!("{selected:?}"),"lane":format!("{lane:?}"),"ballot":ballot,"selected_q":agent.last_root_q_raw(),
        "macro_params":format!("{:?}",params()),"micro_params":format!("{:?}",micro_mcts_params())});
    std::fs::write(out.join("root.json"), serde_json::to_vec_pretty(&root)?)?;
    let mut actual = original.clone();
    let mut actual_log = Vec::new();
    actual_log.push(json!({"move":first.describe(&actual.state),"command":first.serialize()}));
    actual.play_move(first.as_ref());
    while actual.state.settings.current_player_turn_id == pov {
        let m = agent.select_move(&mut actual.clone()).unwrap();
        actual_log.push(json!({"move":m.describe(&actual.state),"command":m.serialize()}));
        actual.play_move(m.as_ref());
    }
    std::fs::write(
        out.join("actual_turn.json"),
        serde_json::to_vec_pretty(&json!({"moves":actual_log,"after":board(&actual)}))?,
    )?;
    let mut defense = selected.clone();
    defense.orders.push((OrderKind::Defend, 61));
    defense.orders.sort();
    goals.push(("add_defend61".into(), defense));
    goals.push((
        "defend61_only".into(),
        MacroGoal {
            orders: vec![(OrderKind::Defend, 61)],
            ..Default::default()
        },
    ));
    goals.push((
        "arm_defend61".into(),
        MacroGoal {
            orders: vec![(OrderKind::Defend, 61)],
            stance: Stance::Arm,
            ..Default::default()
        },
    ));
    let mut rollouts = Vec::new();
    for (name, goal) in &goals {
        let mut view = original.clone_for_mcts(pov);
        let mut ls = lane.clone();
        let mut counters = TurnCounters::default();
        let ok = execute_turn_net_greedy(&mut view, pov, goal, &mut ls, &mut counters, &eval);
        rollouts.push(json!({"name":name,"goal":format!("{goal:?}"),"complete":ok,"after":board(&view),"value":value(&eval,&view,pov)}));
    }
    std::fs::write(
        out.join("macro_rollouts.json"),
        serde_json::to_vec_pretty(&rollouts)?,
    )?;
    for (name, goal, force) in [
        ("selected_micro", selected.clone(), false),
        ("forced_step_micro", selected.clone(), true),
        ("defend61_micro", goals[goals.len() - 2].1.clone(), false),
        (
            "add_defend61_micro",
            goals[goals.len() - 3].1.clone(),
            false,
        ),
    ] {
        let (g, log) = micro_turn(&original, &goal, &lane, &eval, force);
        std::fs::write(
            out.join(format!("{name}.json")),
            serde_json::to_vec_pretty(
                &json!({"goal":format!("{goal:?}"),"moves":log,"after":board(&g),"value":value(&eval,&g,pov)}),
            )?,
        )?;
        std::fs::write(
            out.join(format!("{name}_state.json")),
            serde_json::to_vec(&g.state)?,
        )?;
    }
    let mut endpoints = Vec::new();
    for path in config["endpoints"].as_array().unwrap() {
        let p = path.as_str().unwrap();
        let g = Game {
            state: serde_json::from_str(&std::fs::read_to_string(p)?)?,
        };
        endpoints.push(json!({"path":p,"after":board(&g),"value":value(&eval,&g,pov)}));
    }
    std::fs::write(
        out.join("endpoint_values.json"),
        serde_json::to_vec_pretty(&endpoints)?,
    )?;
    println!("wrote {}", out.display());
    Ok(())
}
