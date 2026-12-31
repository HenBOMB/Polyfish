use super::*;
use catalog::Input;

pub(super) fn inspect(
    b: &Board,
    view: &Game,
    input: &Input,
    w: &[f32],
    cfg: &Config,
    layers: &[u32],
) -> Result<Value, String> {
    let mut search = cfg.clone();
    search.simulations = cfg.probe_simulations;
    let (path, mut info) = mcts::inspect(b, view.clone(), w, &search)?;
    let slots = cfg.pruning.map_or(12, |p| p.beam);
    let stride = input.rows.len() + 11;
    let layer_size = stride * slots;
    if layers.len() != cfg.depth * layer_size || path.is_empty() || path.len() > cfg.depth {
        return Err("invalid branch probe dimensions".into());
    }
    // A visited prefix can end before the beam stops expanding.
    info["loss"] = panel::first_loss(input, &path, &layers[..layer_size * path.len()], slots)?;
    let support: Vec<_> = layers
        .chunks_exact(layer_size)
        .map(|layer| {
            layer
                .chunks_exact(stride)
                .filter(|s| s[0] > 0 && input.code(s[1] as usize) == path[0])
                .count()
        })
        .collect();
    info["support"] = json!(support);
    info["path"] = json!(path);
    info["unfinished"] = json!(input.unfinished);
    if b.ply == 0 {
        info["before"] = json!(b.events.outcome(&b.game, false));
        info["mcts"] = fork(b, w, &search, true)?;
        info["beam"] = fork(b, w, &search, false)?;
        if info["mcts"]["moves"][0] != info["path"][0] {
            return Err("MCTS fork disagrees with observation".into());
        }
    }
    Ok(info)
}

fn fork(b: &Board, w: &[f32], cfg: &Config, tree: bool) -> Result<Value, String> {
    let mut branch = Board::from_game(
        b.game.clone(),
        b.seed,
        b.seat,
        b.opponent,
        false,
        b.goal_bound_opponent,
    );
    branch.bots = b.bots.each_ref().map(Strategist::fork);
    branch.actors = b
        .actors
        .each_ref()
        .map(|bot| bot.as_ref().map(Strategist::fork));
    branch.events = b.events.clone();
    branch.funding_intent = b.funding_intent;
    branch.play_metrics = true;
    branch.turn_details = Some(vec![]);
    let portfolio = b.portfolio.as_ref().unwrap();
    branch.plan(
        b.decision.as_ref().unwrap(),
        portfolio.trace.selected.clone(),
    )?;
    if branch.portfolio.as_ref().unwrap().orders != portfolio.orders {
        return Err("branch changed turn orders".into());
    }
    let mut metrics = mcts::Metrics::default();
    let mut moves = Vec::new();
    // Finishing the turn also executes the cloned opponent's full reply.
    while branch.portfolio.is_some() {
        branch.prepare(false)?;
        let view = observation(&branch.game, branch.game.current_player_id());
        let (index, plan) = if tree {
            mcts::search(&branch, view, w, cfg, &mut metrics)?
        } else {
            exact::search(&branch, view, w, cfg)?
        };
        moves.push(plan[0]);
        commit(&mut branch, index)?;
    }
    let terminal = is_game_over(&branch.game.state);
    let (result, _, elimination) = result_of(&branch.game, b.seat.unwrap());
    Ok(
        json!({"moves":moves, "after":branch.events.outcome(&branch.game,elimination),
        "details":branch.turn_details, "terminal":terminal, "result":terminal.then_some(result)}),
    )
}
