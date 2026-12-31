use super::*;
use catalog::{Code, Input};
use polyfish::functions::{get_unit_at, is_tile_explored};

#[derive(Deserialize, Clone)]
struct Trace {
    turn: i32,
    used: usize,
    plan: Vec<Code>,
}

struct Root {
    board: Board,
    slots: Vec<usize>,
    trace: Trace,
}

fn index(b: &Board, code: Code) -> Option<usize> {
    let moves = &b.decision.as_ref().unwrap().legal;
    let mut ids = moves
        .iter()
        .enumerate()
        .filter(|(_, a)| move_code(a.as_ref(), 11) == code);
    let id = ids.next()?.0;
    ids.next().is_none().then_some(id)
}

fn visible(game: &Game, seat: i32) -> usize {
    game.state
        .tiles
        .values()
        .filter(|t| t.explorers.contains(&seat))
        .count()
}

fn probe(b: &Board, slot: usize, path: &[Code]) -> Result<&'static str, String> {
    let mut fork = downstream::fork(b);
    let seat = b.game.current_player_id();
    let known = visible(&fork.game, seat);
    let p = b.portfolio.as_ref().unwrap();
    let order = p.orders[slot];
    for (j, &code) in path.iter().enumerate() {
        if fork.portfolio.is_none() || is_game_over(&fork.game.state) {
            return Ok("terminal");
        }
        prepare(&mut fork)?;
        let Some(id) = index(&fork, code) else {
            return Ok("illegal");
        };
        let mv = fork.decision.as_ref().unwrap().legal[id].as_ref();
        if j + 1 == path.len() {
            if !orders::served(order, mv) {
                return Err("diagnostic step mismatch".into());
            }
            if !orders::ready(order, &fork.game, mv) {
                return Ok("spent_fog");
            }
            commit(&mut fork, id)?;
            let witnessed = match &fork.portfolio {
                Some(p) => p.witnessed[slot],
                None => fork.turn_details.as_ref().unwrap()[0]["witnessed"][slot] == true,
            };
            return Ok(
                if witnessed && orders::completed(order, &p.before, &fork.game, seat) {
                    "credit"
                } else {
                    "no_credit"
                },
            );
        }
        if code[0] == 10 {
            return Ok("ended");
        }
        commit(&mut fork, id)?;
        if visible(&fork.game, seat) > known {
            return Ok("early_reveal");
        }
    }
    Err("empty probe".into())
}

fn availability(b: &Board, slot: usize) -> Result<Value, String> {
    let p = b.portfolio.as_ref().unwrap();
    let seat = b.game.current_player_id();
    let order @ Order(_, s, d) = p.orders[slot];
    let left = orders::undiscovered(&b.game, seat, s, d).count();
    let initial_left = orders::undiscovered(&p.before, seat, s, d)
        .filter(|&idx| !is_tile_explored(&b.game.state, idx, seat))
        .count();
    let direct = b
        .decision
        .as_ref()
        .unwrap()
        .legal
        .iter()
        .find(|a| orders::served(order, a.as_ref()));
    let status = match direct {
        None => "illegal",
        Some(mv) => probe(b, slot, &[move_code(mv.as_ref(), 11)])?,
    };
    let source = get_unit_at(&b.game.state, s as i32);
    Ok(
        json!({"slot":slot, "status":status, "left":left, "initial_left":initial_left,
        "source":source.map(|u|[u.owner, i32::from(u.moved), i32::from(u.attacked)]),
        "destination":get_unit_at(&b.game.state,d as i32).map(|u|u.owner)}),
    )
}

fn game(
    mut b: Board,
    record: &Value,
    mut branches: Option<&mut Vec<Board>>,
) -> Result<(Value, Vec<Root>), String> {
    let seat = b.seat.unwrap();
    if record["seed"] != b.seed || record["seat"] != seat {
        return Err("wrong fixture".into());
    }
    let traces: Vec<Trace> =
        serde_json::from_value(record["traces"].clone()).map_err(|e| e.to_string())?;
    let mut roots = vec![];
    let mut reports = vec![];
    let mut pos = 0;
    for detail in record["turn_details"].as_array().ok_or("no turns")? {
        let turn = b.game.turn();
        if detail["turn"] != turn || b.game.current_player_id() != seat || b.ply != 0 {
            return Err("wrong turn start".into());
        }
        let completed: Vec<bool> =
            serde_json::from_value(detail["completed"].clone()).map_err(|e| e.to_string())?;
        let start = pos;
        let mut actual = vec![];
        while pos < traces.len() && traces[pos].turn == turn {
            let t = &traces[pos];
            if !(1..=3).contains(&t.used) || !(t.used..=10).contains(&t.plan.len()) {
                return Err("invalid commitment".into());
            }
            actual.extend_from_slice(&t.plan[..t.used]);
            pos += 1;
        }
        let terminal = actual.last().ok_or("turn missing actions")?[0] != 10;
        // The teacher mutates Strategist history when selecting this turn's orders.
        let snapshot = (branches.is_some() && !terminal && completed.contains(&false))
            .then(|| downstream::fork(&b));
        prepare(&mut b)?;
        let p = b.portfolio.as_ref().unwrap();
        if detail["orders"] != json!(p.orders)
            || detail["initially_met"] != json!(p.trace.initially_met)
            || completed.len() != p.orders.len()
        {
            return Err("wrong initial goals".into());
        }
        let slots: Vec<_> = p
            .orders
            .iter()
            .enumerate()
            .filter(|(i, o)| o.0 == 2 && !completed[*i] && !p.trace.initially_met[*i])
            .map(|(i, _)| i)
            .collect();
        let diagnose = !slots.is_empty() && branches.is_none();
        if !slots.is_empty()
            && let (Some(branches), Some(branch)) = (branches.as_deref_mut(), snapshot)
        {
            branches.push(branch);
        }
        let mut steps = vec![];
        let proof = if diagnose {
            witness::audit(&b, &actual, &completed)?
        } else {
            Value::Null
        };
        for trace in &traces[start..pos] {
            if diagnose && !terminal {
                let mut board = downstream::fork(&b);
                prepare(&mut board)?;
                roots.push(Root {
                    board,
                    slots: slots.clone(),
                    trace: trace.clone(),
                });
            }
            let root_ply = b.ply;
            for &code in &trace.plan[..trace.used] {
                if b.game.current_player_id() != seat
                    || b.game.turn() != turn
                    || b.portfolio.is_none()
                {
                    return Err("invalid turn boundary".into());
                }
                if b.decision.is_none() {
                    prepare(&mut b)?;
                }
                let id = index(&b, code)
                    .ok_or_else(|| format!("ambiguous or missing action {code:?}"))?;
                if diagnose {
                    let facts = slots
                        .iter()
                        .map(|&i| availability(&b, i))
                        .collect::<Result<Vec<_>, _>>()?;
                    steps.push(json!({"ply":b.ply,"root":root_ply,"facts":facts,"move":code}));
                }
                commit(&mut b, id)?;
            }
        }
        if b.turn_details.as_ref().unwrap().last() != Some(detail) {
            return Err(format!("replay grade mismatch {} {seat} {turn}", b.seed));
        }
        if diagnose {
            reports.push(json!({"turn":turn,"terminal":terminal,"proof":proof,"steps":steps}));
        }
    }
    if pos != traces.len() || !is_game_over(&b.game.state) {
        return Err("incomplete replay".into());
    }
    let summary = b.summary_with_details();
    if !summary
        .as_object()
        .unwrap()
        .iter()
        .all(|(k, v)| record.get(k) == Some(v))
        || record.as_object().unwrap().len() != summary.as_object().unwrap().len() + 1
    {
        return Err(format!("game summary mismatch {} {seat}", b.seed));
    }
    Ok((json!({"seed":b.seed,"seat":seat,"turns":reports}), roots))
}

pub(super) fn turn_starts(
    boards: Vec<Board>,
    pool: &rayon::ThreadPool,
    path: &Path,
    cfg: &Config,
) -> Result<Vec<Board>, String> {
    let records: Value = serde_json::from_reader(fs::File::open(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let records = records["games"].as_array().ok_or("missing replay games")?;
    if boards.len() != records.len() {
        return Err("game count mismatch".into());
    }
    let groups = pool.install(|| {
        boards
            .into_par_iter()
            .zip(records.par_iter())
            .map(|(b, r)| {
                let seat = b.seat;
                let mut turns = vec![];
                game(b, r, Some(&mut turns))?;
                for branch in &mut turns {
                    branch.seat = seat;
                    branch.teacher_goals = true;
                    branch.exploration.stop_after_turn = true;
                    branch.exploration.deconflict = cfg.unique_exploration;
                    branch.exploration.measure = true;
                }
                Ok::<_, String>(turns)
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    Ok(groups.into_iter().flatten().collect())
}

fn report(
    root: &Root,
    input: &Input,
    cfg: &Config,
    lines: &[native::Line],
    layers: &[u32],
) -> Result<Value, String> {
    let b = &root.board;
    let (tie, useful) = panel::selection(input, lines, cfg);
    let mut choices = vec![];
    let mut selected = None;
    for (i, line) in lines.iter().enumerate() {
        let path: Vec<_> = line.ids.iter().map(|&id| input.code(id)).collect();
        if path == root.trace.plan && selected.is_none() {
            selected = Some(i);
        }
        let overlap = input.rows[*line.ids.last().unwrap()][61] as u32;
        let done = (((line.key + (overlap << 21)) >> 14) & 127).reverse_bits() >> 25;
        choices.push(
            json!({"path":path,"n":line.prefix,"key":line.key,"done":done,"overlap":overlap}),
        );
    }
    let chosen = selected.ok_or_else(|| {
        format!(
            "recorded plan missing {} {} {}",
            b.seed,
            b.game.turn(),
            b.ply
        )
    })?;
    if chosen >= tie || (!useful && chosen != 0) {
        return Err("selection fell outside goal tier".into());
    }
    let mut evidence = vec![];
    for &slot in &root.slots {
        let order = b.portfolio.as_ref().unwrap().orders[slot];
        let mut stages = native::stages(input, cfg, layers, order)?;
        let direct = input.rows[..input.real]
            .iter()
            .find(|r| r[48] == 2. && r[49] as usize == order.1 && r[50] as usize == order.2);
        stages["direct"] = json!(direct.map(|r| json!({
            "gain":r[52] as u32,"drop":r[53] as u32,"overlap":r[61] as u32,
            "closes":r[62]>0.,"expected":(8.*r[39]) as u32
        })));
        for key in ["paths", "rejected"] {
            let entries = stages[key].as_array_mut().ok_or("missing path list")?;
            for x in entries.iter_mut() {
                let path: Vec<Code> =
                    serde_json::from_value(x["path"].clone()).map_err(|e| e.to_string())?;
                x["actual"] = json!(probe(b, slot, &path)?);
            }
            if key == "rejected" {
                entries.retain(|x| x["actual"] == "credit");
            }
        }
        stages["slot"] = json!(slot);
        evidence.push(stages);
    }
    Ok(
        json!({"id":[b.seed,b.game.current_player_id(),b.game.turn(),b.ply as i64],
        "chosen":chosen,"tie":tie,"useful":useful,"lines":choices,"used":root.trace.used,
        "slots":evidence,"initial":input.goals[0],"held":input.goals[1]}),
    )
}

pub(super) fn replay(
    boards: Vec<Board>,
    pool: &rayon::ThreadPool,
    cfg: &Config,
) -> Result<Value, String> {
    if cfg.panel.is_none()
        || !cfg.might
        || !cfg.full_strategist
        || !cfg.rerank
        || !cfg.binary
        || cfg.burst != 3
        || cfg.adaptive.is_some()
        || cfg.refresh != 0
    {
        return Err("unsupported exploration replay".into());
    }
    let records: Value = serde_json::from_reader(
        fs::File::open(cfg.follow.as_ref().ok_or("missing saved games")?)
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let records = records["games"].as_array().ok_or("no games")?;
    if boards.len() != records.len() {
        return Err("game count mismatch".into());
    }
    let w = native::weights(&cfg.directory)?;
    let mut gpu = native::Metal::configured(&w, cfg.pruning)?;
    gpu.load_generator(cfg.generator.as_deref().ok_or("no frozen generator")?)?;
    let mut games = vec![];
    let mut reports = vec![];
    let mut iter = boards.into_iter();
    for records in records.chunks(24) {
        let chunk: Vec<_> = iter.by_ref().take(records.len()).collect();
        let data = pool.install(|| {
            chunk
                .into_par_iter()
                .zip(records.par_iter())
                .map(|(b, r)| game(b, r, None))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let mut roots = vec![];
        for (summary, searches) in data {
            games.push(summary);
            roots.extend(searches);
        }
        for group in roots.chunks(96) {
            let inputs = pool.install(|| {
                group
                    .par_iter()
                    .map(|r| catalog::input(&r.board, cfg))
                    .collect::<Result<Vec<_>, _>>()
            })?;
            let lines = gpu.finalists(&inputs, cfg)?;
            let layers = &gpu.layers;
            let evidence = pool.install(|| {
                group
                    .par_iter()
                    .enumerate()
                    .map(|(i, r)| report(r, &inputs[i], cfg, &lines[i], &layers[i]))
                    .collect::<Result<Vec<_>, _>>()
            })?;
            reports.extend(evidence);
        }
    }
    Ok(json!({"games":games,"searches":reports,"device":gpu.name()}))
}
