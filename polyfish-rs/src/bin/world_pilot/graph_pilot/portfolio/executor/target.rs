use super::*;
use catalog::Code;

#[derive(Deserialize)]
struct Trace {
    turn: usize,
    used: usize,
    plan: Vec<Code>,
    #[serde(default)]
    targets: Vec<(usize, Vec<Code>)>,
}

#[derive(Deserialize)]
struct Script {
    seed: i64,
    seat: i32,
    traces: Vec<Trace>,
}

fn run_game(mut b: Board, script: &Script, w: &[f32]) -> Result<Value, String> {
    if b.seed != script.seed || b.seat != Some(script.seat) {
        return Err("target game mismatch".into());
    }
    let mut labels = Vec::new();
    let mut previous = None;
    let mut ply = 0;
    for trace in &script.traces {
        if is_game_over(&b.game.state)
            || trace.used != 1
            || trace.plan.is_empty()
            || b.game.turn() as usize != trace.turn
        {
            return Err("incorrect turn in single-action trace".into());
        }
        if previous != Some(trace.turn) {
            previous = Some(trace.turn);
            ply = 0;
        }
        prepare(&mut b)?;
        let seat = b.game.current_player_id();
        if !trace.targets.is_empty() {
            let view = observation(&b.game, seat);
            let root = Context::new(&view, b.portfolio.as_ref().unwrap(), false);
            let mut branches = Vec::new();
            for (line, path) in &trace.targets {
                if path.is_empty() || path.len() > 10 {
                    return Err("invalid targeted path length".into());
                }
                branches.push(downstream::play(&b, *line, path, &root.raw, root.held, w)?);
            }
            labels.push(json!({
                "id":[b.seed,seat,b.game.turn(),ply],
                "before":root.raw,
                "orders":b.portfolio.as_ref().unwrap().orders,
                "branches":branches,
            }));
        }
        let mut matched = b
            .decision
            .as_ref()
            .unwrap()
            .legal
            .iter()
            .enumerate()
            .filter(|(_, a)| move_code(a.as_ref(), 11) == trace.plan[0]);
        let (index, _) = matched.next().ok_or("missing teacher action")?;
        if matched.next().is_some() {
            return Err("ambiguous teacher action".into());
        }
        commit(&mut b, index)?;
        ply += 1;
    }
    if !is_game_over(&b.game.state) {
        return Err("incomplete teacher trajectory".into());
    }
    Ok(json!({"summary":b.summary_with_details(),"labels":labels}))
}

pub(super) fn replay(
    boards: Vec<Board>,
    pool: &rayon::ThreadPool,
    cfg: &Config,
) -> Result<Value, String> {
    if !cfg.full_strategist || cfg.burst != 1 {
        return Err("target replay requires single-action traces against Full Strategist".into());
    }
    let data =
        fs::read(cfg.follow.as_ref().ok_or("missing target traces")?).map_err(|e| e.to_string())?;
    let scripts: Vec<Script> = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    if boards.len() != scripts.len() {
        return Err("target game count mismatch".into());
    }
    let w = native::weights(&cfg.directory)?;
    let games = pool.install(|| {
        boards
            .into_par_iter()
            .zip(&scripts)
            .map(|(b, s)| run_game(b, s, &w))
            .collect::<Result<Vec<_>, String>>()
    })?;
    Ok(json!({"games":games}))
}
