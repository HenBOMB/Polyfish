use polyfish::ai::combat::{city_risks, defend_plan_open_framing};
use polyfish::ai::oracle_macro::{MacroGoal, OrderKind, compute_goal_aux};
use polyfish::ai::reward::goal_potential_breakdown;
use polyfish::ai::search::unit_goals::{UnitGoalStore, reconcile_unit_goals};
use polyfish::game::Game;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn load(path: &str) -> Game {
    Game {
        state: serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap(),
    }
}

fn score(game: &Game, goal: &MacroGoal) -> Value {
    let view = game.clone_for_mcts(1);
    let mut store = UnitGoalStore::default();
    reconcile_unit_goals(&view.state, 1, goal, &mut store);
    let aux = compute_goal_aux(&view.state, 1, goal, 0, 0, None);
    let (total, parts) = goal_potential_breakdown(
        &view.state,
        1,
        goal,
        Some(&aux),
        None,
        Some(&store),
        None,
        None,
    );
    let mut terms = BTreeMap::new();
    for (name, value) in parts {
        *terms.entry(name).or_insert(0.0f32) += value;
    }
    let (unassigned_total, unassigned_parts) =
        goal_potential_breakdown(&view.state, 1, goal, Some(&aux), None, None, None, None);
    let mut unassigned_terms = BTreeMap::new();
    for (name, value) in unassigned_parts {
        *unassigned_terms.entry(name).or_insert(0.0f32) += value;
    }
    let attacks: Vec<_> = goal
        .orders
        .iter()
        .filter(|(k, _)| *k == OrderKind::Attack)
        .map(|(_, t)| *t)
        .collect();
    let risks: Vec<_> = city_risks(&view.state, 1).iter().map(|r| {
        let plan = defend_plan_open_framing(&view.state, 1, r, &attacks, None);
        json!({"city":r.city,"risk":r.risk,"open":r.open,"sieged":r.sieged,
            "arrives_next_turn":r.arrives_next_turn,"breakable":r.breakable,
            "attackers":r.attackers.iter().map(|(u,w)|json!({"id":u.id,"tile":u.coords.idx,"weight":w})).collect::<Vec<_>>(),
            "assigned":plan.assigned,"shortfall":plan.shortfall,"hold_margin":plan.hold_margin})
    }).collect();
    json!({"goal":format!("{goal:?}"),"total":total,"terms":terms,"city_risks":risks,
        "without_unit_assignments":{"total":unassigned_total,"terms":unassigned_terms},
        "unit_assignments":view.state.tribes[&1].units.iter().map(|u|json!({"id":u.id,"tile":u.coords.idx,"goal":format!("{:?}",store.active(u.id))})).collect::<Vec<_>>()})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = std::env::args().nth(1).expect("config path");
    let config: Value = serde_json::from_str(&std::fs::read_to_string(arg)?)?;
    let original = load(config["state"].as_str().unwrap());
    let mut captured = original.clone();
    let capture = captured
        .legal_moves()
        .into_iter()
        .find(|m| m.serialize() == json!({"moveType":8,"src":61}))
        .unwrap();
    captured.play_move(capture.as_ref());
    let goals: Vec<_> = [
        ("none", vec![]),
        ("expand95", vec![(OrderKind::Expand, 95)]),
        ("defend61", vec![(OrderKind::Defend, 61)]),
        ("defend79", vec![(OrderKind::Defend, 79)]),
        (
            "expand95_defend61",
            vec![(OrderKind::Expand, 95), (OrderKind::Defend, 61)],
        ),
    ]
    .into_iter()
    .map(|(n, orders)| {
        (
            n,
            MacroGoal {
                orders,
                ..Default::default()
            },
        )
    })
    .collect();
    let mut states = vec![
        ("turn_start".to_string(), original),
        ("after_capture61".to_string(), captured.clone()),
    ];
    for target in [73, 95] {
        let mut g = captured.clone();
        let mv = g
            .legal_moves()
            .into_iter()
            .find(|m| m.serialize() == json!({"moveType":1,"src":83,"target":target}))
            .unwrap();
        g.play_move(mv.as_ref());
        states.push((format!("after_step83_{target}"), g));
    }
    for case in config["endpoints"].as_array().unwrap() {
        states.push((
            case["name"].as_str().unwrap().to_string(),
            load(case["path"].as_str().unwrap()),
        ));
    }
    let rows: Vec<_> = states.iter().map(|(name,g)|json!({"state":name,
        "turn":g.state.settings.turn,"acting":g.state.settings.current_player_turn_id,
        "scores":goals.iter().map(|(n,goal)|json!({"name":n,"score":score(g,goal)})).collect::<Vec<_>>()})).collect();
    std::fs::write(
        config["output"].as_str().unwrap(),
        serde_json::to_vec_pretty(&rows)?,
    )?;
    println!(
        "scored {} states under {} directives",
        states.len(),
        goals.len()
    );
    Ok(())
}
