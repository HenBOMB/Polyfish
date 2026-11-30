use polyfish::ai::eval_backend::{self, PlayerBackend};
use polyfish::ai::eval_server::{EvalServerConfig, Evaluator};
use polyfish::ai::heuristic_mcts::GreedyHeuristicAgent;
use polyfish::ai::macro_exec::TurnCounters;
use polyfish::ai::network::PolyZeroNet;
use polyfish::ai::oracle_macro::{
    LaneState, MacroGoal, OrderKind, compute_goal_aux, observe_lane_state, tech_discipline_active,
};
use polyfish::ai::search::lane::Lane;
use polyfish::ai::search::net_root::{RootRankerSource, net_rank_root_candidates};
use polyfish::game::Game;
use serde_json::{Value, json};
use std::sync::Arc;

fn snapshot(g: &Game) -> Value {
    json!({"turn": g.state.settings.turn,
        "players": (1..=2).map(|p| {
            let t = &g.state.tribes[&p];
            json!({"player": p, "stars": t.stars, "score": t.score,
                "cities": t.cities.iter().map(|c| c.idx).collect::<Vec<_>>(),
                "units": t.units.iter().map(|u| json!({"id": u.id,
                    "tile": u.coords.idx, "hp": u.health,
                    "kind": format!("{:?}", u.unit_type)})).collect::<Vec<_>>()})
        }).collect::<Vec<_>>()})
}

fn own_turn(g: &mut Game, goal: &MacroGoal, eval: &Evaluator) -> Vec<Value> {
    let pov = g.state.settings.current_player_turn_id;
    let mut lane = LaneState::default();
    lane.lane = Some(Lane::SpamGiants);
    let mut counters: TurnCounters = polyfish::ai::macro_mcts::derive_counters(&g.state, pov);
    let mut moves = Vec::new();
    for _ in 0..160 {
        if g.state.settings.current_player_turn_id != pov || g.state.settings._game_over {
            return moves;
        }
        let view = g.clone_for_mcts(pov);
        observe_lane_state(&view.state, pov, &mut lane);
        let aux = compute_goal_aux(
            &view.state,
            pov,
            goal,
            counters.techs_bought,
            counters.tier3_bought,
            Some(&lane),
        );
        let gate = tech_discipline_active(&view.state, pov, goal);
        let ranked = net_rank_root_candidates(
            &view,
            pov,
            goal,
            &aux,
            gate,
            RootRankerSource::MainNet(eval),
            None,
            None,
        )
        .expect("ranker failed");
        let legal = g.legal_moves();
        let choice = ranked
            .iter()
            .find_map(|(_, candidate)| {
                legal
                    .iter()
                    .find(|m| m.serialize() == candidate.serialize())
            })
            .expect("no true legal candidate");
        moves.push(json!({"command": choice.serialize(), "move": choice.describe(&g.state)}));
        counters.count(choice.as_ref());
        g.play_move(choice.as_ref());
    }
    panic!("own turn exceeded ply cap");
}

fn enemy_turn(g: &mut Game) -> Vec<Value> {
    let pov = g.state.settings.current_player_turn_id;
    let mut moves = Vec::new();
    for _ in 0..160 {
        if g.state.settings.current_player_turn_id != pov || g.state.settings._game_over {
            return moves;
        }
        let mut view = g.clone_for_mcts(pov);
        let candidate = GreedyHeuristicAgent::new()
            .select_move(&mut view)
            .expect("no greedy move");
        let legal = g.legal_moves();
        let m = legal
            .iter()
            .find(|m| m.serialize() == candidate.serialize())
            .expect("greedy move illegal");
        moves.push(json!({"command": m.serialize(), "move": m.describe(&g.state)}));
        g.play_move(m.as_ref());
    }
    panic!("enemy turn exceeded ply cap");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let original = Game {
        state: serde_json::from_str(&std::fs::read_to_string(&args[1])?)?,
    };
    let checkpoint = &args[2];
    let out = &args[3];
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
    let (_servers, _other, eval, _eval2) = eval_backend::build_two_player_evaluators(
        kind,
        1,
        EvalServerConfig {
            max_batch: 64,
            coalesce_timeout: std::time::Duration::from_micros(100),
            cache_capacity: Some(4096),
            pipeline_workers: 1,
        },
        PlayerBackend {
            model_path: checkpoint,
            candle_net: &net,
        },
        None,
    );
    let mut results = Vec::new();
    for repeat in 0..2 {
        for defend in [false, true] {
            let mut goal = MacroGoal::default();
            if defend {
                goal.orders.push((OrderKind::Defend, 61));
            }
            let mut game = original.clone();
            let mut rounds = Vec::new();
            for _ in 0..2 {
                let before = snapshot(&game);
                let own = own_turn(&mut game, &goal, &eval);
                let after_own = snapshot(&game);
                let enemy = enemy_turn(&mut game);
                rounds.push(json!({"before": before, "own_moves": own,
                    "after_own": after_own, "enemy_moves": enemy, "after_enemy": snapshot(&game)}));
            }
            results.push(json!({"defend_61": defend, "repeat": repeat, "rounds": rounds}));
        }
    }
    let output = json!({"state": args[1], "checkpoint": checkpoint,
        "scope": "Surrogate executor: net-greedy with fresh common lane state and derived counters; two full rounds, fresh Greedy replies. Not historical micro-MCTS or a win-rate test.",
        "branches": results});
    std::fs::write(out, serde_json::to_vec_pretty(&output)?)?;
    println!("wrote {out}");
    Ok(())
}
