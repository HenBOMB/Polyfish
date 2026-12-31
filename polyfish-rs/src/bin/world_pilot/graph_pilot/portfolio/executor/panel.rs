use super::*;
use adaptive::Ranking;
use catalog::{Code, Input};
use native::Line;
use polyfish::{Action, TurnRotation};

// Replay only recorded choices. Neither the engine scores nor the reference path can select a move.
pub(super) struct History(std::collections::HashMap<[i64; 4], Value>);

impl History {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| e.to_string())?;
        let source: Value = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        Self::from_games(source["games"].as_array().ok_or("missing games")?)
    }

    fn from_games(games: &[Value]) -> Result<Self, String> {
        let mut picks = std::collections::HashMap::new();
        for game in games {
            let seed = game["seed"].as_i64().ok_or("missing seed")?;
            let seat = game["seat"].as_i64().ok_or("missing seat")?;
            let (mut last, mut ply) = (None, 0);
            for trace in game["traces"].as_array().ok_or("missing traces")? {
                let turn = trace["turn"].as_i64().ok_or("missing turn")?;
                if last != Some(turn) {
                    last = Some(turn);
                    ply = 0;
                }
                let used = trace["used"].as_i64().ok_or("missing actions")?;
                let plan = trace["plan"].as_array().ok_or("missing plan")?;
                let id = [seed, seat, turn, ply];
                if !(1..=plan.len() as i64).contains(&used)
                    || picks.insert(id, trace["plan"].clone()).is_some()
                {
                    return Err(format!("invalid or duplicate trace {id:?}"));
                }
                ply += used;
            }
        }
        Ok(Self(picks))
    }

    pub fn take(&mut self, row: &Value) -> Result<usize, String> {
        let id: [i64; 4] = serde_json::from_value(row["id"].clone()).map_err(|e| e.to_string())?;
        let plan = self
            .0
            .remove(&id)
            .ok_or_else(|| format!("unrecorded search {id:?}"))?;
        let n = if row["rerank_eligible"] == true {
            row["tie"].as_u64().ok_or("missing tier")? as usize
        } else {
            1
        };
        row["lines"]
            .as_array()
            .ok_or("missing finalists")?
            .iter()
            .take(n)
            .position(|l| l["path"] == plan)
            .ok_or_else(|| format!("recorded plan unavailable at {id:?}"))
    }

    pub fn finish(self) -> Result<(), String> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(format!("{} unvisited searches", self.0.len()))
        }
    }
}

#[cfg(test)]
#[test]
fn replay_rejects_unavailable_or_unvisited_choices() {
    let source = json!({"seed":1,"seat":2,"traces":[
        {"plan":[[1],[2],[3]],"turn":4,"used":2},
        {"plan":[[4]],"turn":4,"used":1},
        {"plan":[[5]],"turn":5,"used":1}
    ]});
    let games = &[source];
    let mut row = json!({"id":[1,2,4,0],"tie":1,"rerank_eligible":true,
        "lines":[{"path":[[0]]},{"path":[[1],[2],[3]]}]});
    assert!(History::from_games(games).unwrap().take(&row).is_err());
    let mut replay = History::from_games(games).unwrap();
    row["tie"] = json!(2);
    assert_eq!(replay.take(&row).unwrap(), 1);
    assert!(replay.take(&row).is_err());
    assert_eq!(
        replay
            .take(&json!({"id":[1,2,4,2],"lines":[{"path":[[4]]}]}))
            .unwrap(),
        0
    );
    assert!(replay.finish().is_err());
    let mut replay = History::from_games(games).unwrap();
    assert_eq!(
        replay
            .take(&json!({"id":[1,2,5,0],"lines":[{"path":[[5]]}]}))
            .unwrap(),
        0
    );
}

pub(in super::super) struct Bridge<'a> {
    pub input: &'a mut dyn Iterator<Item = std::io::Result<String>>,
    pub output: &'a mut dyn Write,
}

impl Bridge<'_> {
    pub(super) fn decide(&mut self, rows: &[Value]) -> Result<Vec<Ranking>, String> {
        let active: Vec<_> = rows.iter().filter(|r| !r.is_null()).collect();
        if active.is_empty() {
            return Ok(rows.iter().map(|_| Ranking::Compact(0)).collect());
        }
        serde_json::to_writer(&mut self.output, &json!({"candidates":active}))
            .map_err(|e| e.to_string())?;
        writeln!(self.output)
            .and_then(|_| self.output.flush())
            .map_err(|e| e.to_string())?;
        self.receive(rows.iter().map(|r| !r.is_null()), active.len())
    }

    pub(super) fn binary(
        &mut self,
        rows: &[Vec<u8>],
        work: impl FnOnce() -> Result<(), String>,
    ) -> Result<Vec<Ranking>, String> {
        let n = rows.iter().filter(|r| !r.is_empty()).count();
        if n == 0 {
            return Ok(rows.iter().map(|_| Ranking::Compact(0)).collect());
        }
        let bytes = rows.iter().map(Vec::len).sum::<usize>();
        writeln!(self.output, "L1B1 {n} {bytes}").map_err(|e| e.to_string())?;
        for row in rows {
            self.output.write_all(row).map_err(|e| e.to_string())?;
        }
        self.output.flush().map_err(|e| e.to_string())?;
        work()?;
        self.receive(rows.iter().map(|r| !r.is_empty()), n)
    }

    fn receive(
        &mut self,
        active: impl Iterator<Item = bool>,
        count: usize,
    ) -> Result<Vec<Ranking>, String> {
        let msg = self
            .input
            .next()
            .ok_or("lost spatial scorer")?
            .map_err(|e| e.to_string())?;
        let indices: Vec<Ranking> = serde_json::from_str(&msg).map_err(|e| e.to_string())?;
        if indices.len() != count {
            return Err("wrong number of rankings".into());
        }
        let mut picks = indices.into_iter();
        Ok(active
            .map(|on| {
                if on {
                    picks.next().unwrap()
                } else {
                    Ranking::Compact(0)
                }
            })
            .collect())
    }
}

pub(super) fn strength(before: &[f32; V], after: &[f32; V], w: &[f32]) -> f32 {
    (0..V)
        .map(|k| (after[k] - before[k]) * w[8173 + k] / features::SCALE[k])
        .sum()
}

// Limited to offline labels or the explicit engine-rescoring control.
fn replay(
    b: &Board,
    view: &Game,
    w: &[f32],
    cfg: &Config,
    path: &[Code],
    prefix: usize,
    first: usize,
) -> Value {
    let p = b.portfolio.as_ref().unwrap();
    let seat = view.current_player_id();
    let root = Context::new(view, p, cfg.blind);
    let mut branch = view.clone();
    let (mut done, protect) = (root.complete, root.held);
    let (mut route, mut setup, mut key) = (0, 0, 0);
    let mut partial = (prefix == 0).then_some(0.);
    let mut total = 0.;
    let mut used = 0;
    for (j, &code) in path.iter().enumerate() {
        let generated;
        let mv = if j == 0 {
            b.decision.as_ref().unwrap().legal[first].as_ref()
        } else {
            generated = branch.legal_moves();
            let mut matching = generated
                .iter()
                .filter(|m| move_code(m.as_ref(), 11) == code);
            let Some(mv) = matching.next() else { break };
            if matching.next().is_some() {
                break;
            }
            mv.as_ref()
        };
        if move_code(mv, 11) != code {
            break;
        }
        let mut ctx = Context::new(&branch, p, cfg.blind);
        ctx.complete = done;
        let r = catalog::describe(&ctx, mv);
        let tribe = &branch.state.tribes[&seat];
        let reserve = ctx
            .route
            .iter()
            .map(|&tech| polyfish::functions::get_tech_cost(tribe, tech))
            .sum::<i32>();
        let stars = tribe.stars;
        if code[0] != 10 {
            let Ok(a) = Action::from_move(mv) else { break };
            if branch.simulate(&a, TurnRotation::SamePlayer).is_err() {
                break;
            }
        }
        let after = features::state(&branch, seat);
        done = (done & !(r[53] as u32)) | r[52] as u32;
        setup |= r[55] as u32;
        route += r[63] as u32;
        for (i, &order) in root.orders.iter().enumerate() {
            if !matches!(order.0, 2 | 5) {
                done = (done & !(1 << i))
                    | (u32::from(orders::completed(order, &p.before, &branch, seat)) << i);
            }
        }
        let budget = reserve
            - if r[63] > 0. {
                stars - after[0] as i32
            } else {
                0
            };
        key = exact::priority(done, protect, setup, after[0] as i32, budget, route)
            .saturating_sub((r[61] as u32) << 21);
        total = strength(&root.raw, &after, w);
        used = j + 1;
        if used == prefix && after[11] == root.raw[11] {
            partial = Some(total);
        }
        if code[0] == 10
            || is_game_over(&branch.state)
            || after[11] > root.raw[11]
            || r[62] > 0.
            || (j == 0 && code[0] == 9)
        {
            break;
        }
    }
    json!({"used":used,"key":key,"value":total,"prefix":partial,"done":done})
}

pub fn reference(b: &Board, input: &Input, lines: &[Line], w: &[f32], cfg: &Config) -> usize {
    let count = lines.iter().take_while(|l| l.key == lines[0].key).count();
    if count < 2 {
        return 0;
    }
    let view = observation(&b.game, b.game.current_player_id());
    let mut best = None;
    for (i, line) in lines[..count].iter().enumerate() {
        let path: Vec<_> = line.ids.iter().map(|&j| input.code(j)).collect();
        let actual = replay(b, &view, w, cfg, &path, line.prefix, line.ids[0]);
        if actual["used"] != path.len() || actual["key"] != line.key {
            continue;
        }
        let score = actual["value"].as_f64().unwrap();
        if best.is_none_or(|(_, v)| score > v + 0.00001) {
            best = Some((i, score));
        }
    }
    best.map_or(0, |(i, _)| i)
}

pub(super) fn selection(input: &Input, lines: &[Line], cfg: &Config) -> (usize, bool) {
    // Keep the original ranking horizon independent of the adaptive replay cap.
    let horizon = if cfg.adaptive.is_some() { 3 } else { cfg.burst };
    let count = lines.iter().take_while(|l| l.key == lines[0].key).count();
    let useful = count > 1
        && lines[..count].iter().any(|l| l.prefix > 0)
        && lines[1..count].iter().any(|l| {
            l.ids
                .iter()
                .take(horizon)
                .ne(lines[0].ids.iter().take(horizon))
        })
        && !(cfg.adaptive == Some(adaptive::Mode::ConsensusFast)
            && adaptive::guaranteed_split(input, &lines[..count]));
    (count, useful)
}

// L1B1 carries the same visible frame and tied lines as the JSON bridge, without base64.
pub fn binary_row(
    b: &Board,
    input: &Input,
    lines: &[Line],
    cfg: &Config,
) -> Result<Vec<u8>, String> {
    let (count, useful) = selection(input, lines, cfg);
    if !useful {
        return Ok(vec![]);
    }
    let seat = b.game.current_player_id();
    let view = observation(&b.game, seat);
    let frame = Encoder::new(false).observed_frame(&b.game, &view.state, seat, false)?;
    let packed = frame.pack();
    let mut bytes = Vec::with_capacity(packed.len() * 4 + 4 + count * 56);
    bytes.extend(packed.into_iter().flat_map(f32::to_le_bytes));
    bytes.extend_from_slice(&(count as u32).to_le_bytes());
    for line in &lines[..count] {
        bytes.extend_from_slice(&(line.ids.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(line.prefix as u32).to_le_bytes());
        bytes.extend_from_slice(&line.total.to_le_bytes());
        bytes.extend_from_slice(&line.partial.to_le_bytes());
        for &i in &line.ids {
            for field in input.code(i) {
                bytes.push(u8::try_from(field).map_err(|_| "action out of range")?);
            }
        }
    }
    Ok(bytes)
}

// Match semantic codes so duplicate actions cannot create a false pruning event.
pub(super) fn first_loss(
    input: &Input,
    path: &[Code],
    trace: &[u32],
    slots: usize,
) -> Result<Value, String> {
    let labels = [
        "missing",
        "not_legal_root",
        "closed",
        "reward_gate",
        "stars",
        "conflict_or_prerequisite",
        "margin",
        "proposal_limit",
        "beam",
        "generator",
    ];
    let stride = input.rows.len() + 11;
    let mut parents = vec![0];
    for (depth, layer) in trace.chunks_exact(slots * stride).enumerate() {
        let n = (depth + 1).min(path.len());
        let mut next = vec![];
        for (i, slot) in layer.chunks_exact(stride).enumerate() {
            if slot[0] as usize != n {
                continue;
            }
            if slot[1..=n].iter().any(|&a| a as usize >= input.rows.len()) {
                return Err("invalid pruning trace".into());
            }
            if slot[1..=n]
                .iter()
                .map(|&a| input.code(a as usize))
                .eq(path[..n].iter().copied())
            {
                next.push(i);
            }
        }
        if next.is_empty() {
            let stage = if depth >= path.len() {
                "lost_after_endpoint"
            } else {
                let mut last = 0;
                for i in 0..input.rows.len() {
                    if input.code(i) == path[depth] {
                        for &parent in &parents {
                            last = last.max(layer[parent * stride + 11 + i] as usize);
                        }
                    }
                }
                *labels.get(last).ok_or("invalid pruning stage")?
            };
            return Ok(json!({"depth":depth+1, "stage":stage}));
        }
        parents = next;
    }
    Ok(Value::Null)
}

pub fn row(
    b: &Board,
    input: &Input,
    lines: &[Line],
    w: &[f32],
    cfg: &Config,
    layers: Option<&[u32]>,
) -> Result<Value, String> {
    let diagnostic = cfg.panel.is_some();
    let (count, useful) = selection(input, lines, cfg);
    if !diagnostic && !useful {
        return Ok(Value::Null);
    }
    let seat = b.game.current_player_id();
    let view = observation(&b.game, seat);
    let mut rows = vec![];
    for line in lines
        .iter()
        .take(if diagnostic { lines.len() } else { count })
    {
        let codes: Vec<_> = line.ids.iter().map(|&i| input.code(i)).collect();
        let mut l = json!({"path":codes,"key":line.key,"score":line.total,"n":line.prefix,"base":line.partial});
        if diagnostic {
            l["real"] = replay(b, &view, w, cfg, &codes, line.prefix, line.ids[0]);
        }
        rows.push(l);
    }
    let mut result = json!({"lines":rows,"tie":count});
    if useful && (cfg.follow.is_none() || cfg.training_rows) {
        let frame = Encoder::new(false).observed_frame(&b.game, &view.state, seat, false)?;
        result["packed"] = json!(pack_base64(&frame));
    }
    if diagnostic {
        if cfg.follow.is_some() {
            result["rerank_eligible"] = json!(useful);
        }
        if cfg.probe_simulations > 0 {
            result["probe"] =
                probe::inspect(b, &view, input, w, cfg, layers.ok_or("missing GPU trace")?)?;
        }
        if cfg.training_rows {
            result["training"] = school::training_row(b, &view, input)?;
        }
        let engine = exact::winner(b, view, w, cfg)?;
        let slots = cfg.pruning.map_or(12, |s| s.beam);
        let loss = first_loss(
            input,
            &engine.plan,
            layers.ok_or("missing pruning trace")?,
            slots,
        )?;
        let survived = lines.iter().any(|l| {
            l.ids
                .iter()
                .map(|&i| input.code(i))
                .eq(engine.plan.iter().copied())
        });
        if survived != loss.is_null() {
            return Err("pruning trace disagrees with finalists".into());
        }
        let missing = input.branches.missing(input, &engine.plan);
        result["engine"] = json!({"path":engine.plan,"key":engine.key,"score":engine.value,"missing":missing,"loss":loss});
        result["id"] = json!([b.seed, seat as i64, b.game.turn() as i64, b.ply as i64]);
        result["orders"] = json!(b.portfolio.as_ref().unwrap().orders);
    }
    Ok(result)
}
