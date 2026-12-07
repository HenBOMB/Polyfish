//! Diagnostic engine for learned sequence ranking with exact observed move proposals.

use super::{fork_panel, move_forks, *};
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
#[path = "arena_native_eval.rs"]
mod arena_native_eval;
use polyfish::{TurnRotation, research::observation};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

struct Root {
    seed: i64,
    game: Game,
    goals: Vec<Goal>,
}

struct Live {
    game: Game,
    moves: Vec<Box<dyn Move>>,
    id: usize,
    pov: i32,
    goal: Option<Goal>,
    plies: usize,
    endpoint: Option<i32>,
    catalog: Vec<Goal>,
    bots: [Strategist; 2],
    events: TerminalEvents,
    seed: i64,
    target: Option<Vec<f32>>,
    arena_stats: ArenaStats,
}

#[derive(Default, Serialize)]
struct ArenaStats {
    actions: usize,
    turns: usize,
    immediate_passes: usize,
}

impl ArenaStats {
    fn record(&mut self, ply: usize, end_turn: bool, choices: usize, actions: usize) {
        self.actions += actions;
        if ply == 0 {
            self.turns += 1;
            self.immediate_passes += usize::from(end_turn && choices > 1);
        }
    }
}

struct Branch {
    game: Game,
    moves: Vec<Box<dyn Move>>,
    live: usize,
    valid: bool,
}

#[derive(Deserialize)]
struct Step {
    parent: usize,
    choice: Option<usize>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Begin {
        roots: Vec<usize>,
    },
    Goals {
        choices: Vec<Option<usize>>,
    },
    ArenaBegin {
        #[serde(default)]
        compact: bool,
        #[serde(default)]
        packed: bool,
    },
    ArenaCommitSequence {
        sequences: Vec<Vec<[usize; 4]>>,
    },
    ArenaCommit {
        choices: Vec<Option<usize>>,
    },
    ArenaStrategist {
        choices: Vec<Option<usize>>,
        #[serde(default)]
        standalone: bool,
    },
    NativePlan,
    NativeSearch,
    ArenaNativeStep {
        single_move: bool,
    },
    NativeTimings,
    AuditMany {
        sequences: Vec<Vec<Vec<[usize; 4]>>>,
    },
    Audit {
        sequences: Vec<Vec<[usize; 4]>>,
    },
    Imagine {
        first: bool,
        steps: Vec<Step>,
    },
    Commit {
        choices: Vec<Option<usize>>,
    },
    Results,
    Timings,
}

impl Request {
    fn name(&self) -> &'static str {
        match self {
            Self::Begin { .. } => "begin",
            Self::ArenaBegin { .. } => "arena_begin",
            Self::ArenaCommitSequence { .. } => "arena_commit_sequence",
            Self::ArenaCommit { .. } => "arena_commit",
            Self::ArenaStrategist { .. } => "arena_strategist",
            Self::NativePlan => "native_plan",
            Self::NativeSearch => "native_search",
            Self::ArenaNativeStep { .. } => "arena_native_step",
            Self::NativeTimings => "native_timings",
            Self::AuditMany { .. } => "audit_many",
            Self::Audit { .. } => "audit",
            Self::Goals { .. } => "goals",
            Self::Imagine { .. } => "imagine",
            Self::Commit { .. } => "commit",
            Self::Results => "results",
            Self::Timings => "timings",
        }
    }
}

#[derive(Default, Serialize)]
struct Timing {
    calls: usize,
    seconds: f64,
}

impl Timing {
    fn record(&mut self, start: Instant) {
        self.calls += 1;
        self.seconds += start.elapsed().as_secs_f64();
    }
}

#[derive(Default, Serialize)]
struct Timings {
    handlers: BTreeMap<&'static str, Timing>,
    send: BTreeMap<&'static str, Timing>,
    request_parse: Timing,
    shadow_simulation: Timing,
    shadow_legal: Timing,
    shadow_observation: Timing,
    live_legal: Timing,
}

fn codes(moves: &[Box<dyn Move>]) -> Vec<[usize; 4]> {
    moves.iter().map(|mv| move_code(mv.as_ref(), 11)).collect()
}

fn progress(game: &Game, pov: i32, goal: &Goal) -> i32 {
    let tribe = &game.state.tribes[&pov];
    let distance = tribe
        .units
        .iter()
        .map(|unit| {
            let site = unit.coords.idx;
            (site % 11 - goal.tile % 11)
                .abs()
                .max((site / 11 - goal.tile / 11).abs())
        })
        .min()
        .unwrap_or(11);
    match goal.kind {
        0 => -distance,
        1 => {
            let own = tribe.cities.iter().any(|city| city.idx == goal.tile);
            i32::from(own) * (1 + i32::from(distance == 0))
        }
        2 => (tribe.stars - goal.reserve).min(0),
        _ => unreachable!("goal catalog uses three kinds"),
    }
}

fn roots_for(args: &Args, entry: SeedEntry, input: &Path) -> Result<Vec<Root>, String> {
    let mut saved =
        move_forks::read_panel(&input.join(format!("{}.jsonl.gz", entry.seed)), entry.seed)?;
    let policy = move_forks::prefix_policy(&saved)?;
    let mut game = seed_game(entry, args.max_turns);
    let mut encoder = Encoder::new(false);
    let mut events = TerminalEvents::default();
    let mut bots = std::array::from_fn(|_| Strategist::new());
    let mut roots = Vec::new();
    while !saved.is_empty() && !is_game_over(&game.state) {
        let pov = game.current_player_id();
        if let Some(rows) = saved.remove(&(game.turn(), pov)) {
            let frame = encoder.frame(&game, pov, false)?;
            if rows
                .iter()
                .any(|row| row.turn.states.first() != Some(&frame))
            {
                return Err(format!(
                    "saved root mismatch for seed {} turn {}",
                    entry.seed,
                    game.turn()
                ));
            }
            roots.push(Root {
                seed: entry.seed,
                game: game.clone(),
                goals: rows[0].catalog.clone(),
            });
        }
        if !saved.is_empty() {
            fork_panel::fixed_turn(&mut game, &mut events, policy, &mut bots)?;
        }
    }
    if !saved.is_empty() {
        return Err(format!(
            "game ended before reaching all roots on {}",
            entry.seed
        ));
    }
    Ok(roots)
}

fn observed_live(
    live: &mut Live,
    encoder: &mut Encoder,
    stats: &mut Timings,
) -> Result<Value, String> {
    if let Some(endpoint) = live.endpoint {
        live.moves.clear();
        return Ok(json!({"progress": endpoint, "moves": []}));
    }
    let view = observation(&live.game, live.pov);
    let started = Instant::now();
    live.moves = legal_in_view(&live.game, &view);
    stats.live_legal.record(started);
    if live.plies + 1 == MAX_PLIES {
        live.moves.retain(|mv| mv.move_type() == MoveType::EndTurn);
    }
    if live.moves.is_empty() {
        return Err("live actor has no legal action".into());
    }
    let frame = encoder.observed_frame(&live.game, &view.state, live.pov, false)?;
    Ok(json!({"frame": frame, "moves": codes(&live.moves)}))
}

fn advance(
    game: &Game,
    moves: &[Box<dyn Move>],
    step: Step,
    live: usize,
    valid: bool,
    stats: &mut Timings,
) -> Result<Branch, String> {
    let started = Instant::now();
    let mut game = game.clone();
    let mut valid = valid;
    let mut needs_moves = false;
    if let Some(index) = step.choice {
        let mv = moves
            .get(index)
            .ok_or("imagined choice is outside its legal list")?;
        if mv.move_type() != MoveType::EndTurn {
            let action = Action::from_move(mv.as_ref()).map_err(|e| e.to_string())?;
            let pov = game.current_player_id();
            valid = game.simulate(&action, TurnRotation::SamePlayer).is_ok();
            needs_moves = valid && !is_game_over(&game.state) && game.current_player_id() == pov;
        }
    } else if !moves.is_empty() {
        return Err("live imagined path needs an action".into());
    }
    stats.shadow_simulation.record(started);
    let moves = if needs_moves {
        let started = Instant::now();
        let mut moves = game.legal_moves();
        moves.retain(|mv| mv.move_type() != MoveType::Resign);
        moves.sort_by_cached_key(|mv| mv.serialize().to_string());
        stats.shadow_legal.record(started);
        moves
    } else {
        Vec::new()
    };
    Ok(Branch {
        game,
        moves,
        live,
        valid,
    })
}

fn pack_base64(frame: &Frame) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::new();
    for f in frame
        .observation
        .iter()
        .chain(frame.nodes.iter().flatten())
        .chain(frame.village.iter())
    {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    let mut result = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        result.push(ALPHABET[((n >> 18) & 63) as usize] as char);
        result.push(ALPHABET[((n >> 12) & 63) as usize] as char);
        result.push(if chunk.len() > 1 {
            ALPHABET[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        result.push(if chunk.len() > 2 {
            ALPHABET[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    result
}

fn audit_path(b: &Live, seq: &[[usize; 4]]) -> Result<Value, String> {
    if is_game_over(&b.game.state) {
        return Ok(json!({"terminal": true}));
    }
    let goal = b.goal.as_ref().ok_or("audit board has no goal")?;
    let mut game = b.game.clone();
    let start = progress(&game, b.pov, goal);
    let mut legal = 0;
    for code in seq {
        if is_game_over(&game.state) || game.current_player_id() != b.pov {
            break;
        }
        let view = observation(&game, b.pov);
        let moves = legal_in_view(&game, &view);
        let Some(mv) = moves.iter().find(|m| move_code(m.as_ref(), 11) == *code) else {
            break;
        };
        if commit(&mut game, mv.as_ref()).is_err() {
            break;
        }
        legal += 1;
    }
    Ok(
        json!({"legal_prefix": legal, "length": seq.len(), "start_progress": start,
        "end_progress": progress(&game, b.pov, goal)}),
    )
}

/// Apply a planned prefix to the real board, stopping after information-changing actions.
pub(super) fn apply_real_sequence(
    game: &mut Game,
    pov: i32,
    sequence: &[[usize; 4]],
    events: &mut TerminalEvents,
    plies: &mut usize,
) -> Result<usize, String> {
    if sequence.len() > 5 {
        return Err("sequence exceeds five moves".into());
    }
    let mut applied = 0;
    for code in sequence {
        if is_game_over(&game.state) || game.current_player_id() != pov {
            break;
        }
        let view = observation(game, pov);
        let mut moves = legal_in_view(game, &view);
        if *plies + 1 >= MAX_PLIES {
            moves.retain(|m| m.move_type() == MoveType::EndTurn);
        }
        let Some(mv) = moves.iter().find(|m| move_code(m.as_ref(), 11) == *code) else {
            break;
        };
        let stop_after = mv.move_type() != MoveType::Step;
        let explored = game
            .state
            .tiles
            .values()
            .filter(|t| t.explorers.contains(&pov))
            .count();
        events.apply(game, mv.as_ref())?;
        *plies += 1;
        applied += 1;
        let new_explored = game
            .state
            .tiles
            .values()
            .filter(|t| t.explorers.contains(&pov))
            .count();
        if stop_after
            || new_explored != explored
            || is_game_over(&game.state)
            || game.current_player_id() != pov
        {
            break;
        }
    }
    Ok(applied)
}

fn finish_round(board: &mut Live, policy: FixedPolicy) -> Result<bool, String> {
    if !is_game_over(&board.game.state) && board.game.current_player_id() != board.pov {
        fork_panel::fixed_turn(&mut board.game, &mut board.events, policy, &mut board.bots)?;
        board.plies = 0;
        board.goal = None;
        board.target = None;
        return Ok(true);
    }
    Ok(false)
}

fn arena_row(
    board: &mut Live,
    new_turn: bool,
    compact: bool,
    packed: bool,
) -> Result<Value, String> {
    if is_game_over(&board.game.state) {
        board.moves.clear();
        let (outcome, score, elimination) = result_of(&board.game, board.pov);
        return Ok(json!({"terminal": true, "id": board.id, "seed": board.seed,
            "seat": board.pov, "turn": board.game.turn(), "outcome": outcome,
            "score_result": score, "elimination": elimination, "moves": [],
            "actor": board.arena_stats}));
    }
    let view = observation(&board.game, board.pov);
    if new_turn {
        board.catalog = catalog(&view.state, board.pov);
    }
    let mut row = if compact {
        board.moves = legal_in_view(&board.game, &view);
        if board.plies + 1 >= MAX_PLIES {
            board.moves.retain(|m| m.move_type() == MoveType::EndTurn);
        }
        if board.moves.is_empty() {
            return Err("live actor has no legal action".into());
        }
        json!({"moves": codes(&board.moves)})
    } else {
        let mut stats = Timings::default();
        let mut encoder = Encoder::new(false);
        observed_live(board, &mut encoder, &mut stats)?
    };
    if packed {
        let frame =
            Encoder::new(false).observed_frame(&board.game, &view.state, board.pov, false)?;
        row["packed"] = json!(pack_base64(&frame));
    }
    row["terminal"] = json!(false);
    row["id"] = json!(board.id);
    row["seed"] = json!(board.seed);
    row["seat"] = json!(board.pov);
    row["turn"] = json!(board.game.turn());
    if new_turn {
        row["goals"] = json!(board.catalog);
    }
    Ok(row)
}

pub(crate) fn run(args: &Args) -> Result<(), String> {
    let entries = seeds(args)?;
    let workers = pool(args)?;
    let roots: Vec<_> = if let Some(input) = args.replay_input.as_deref() {
        workers
            .install(|| {
                entries
                    .par_iter()
                    .map(|&entry| roots_for(args, entry, input))
                    .collect::<Result<Vec<_>, String>>()
            })?
            .into_iter()
            .flatten()
            .collect()
    } else {
        Vec::new()
    };
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    let send = |output: &mut std::io::BufWriter<_>, value: Value| -> Result<(), String> {
        serde_json::to_writer(&mut *output, &value).map_err(|e| e.to_string())?;
        writeln!(output)
            .and_then(|_| output.flush())
            .map_err(|e| e.to_string())
    };
    let meta: Vec<_> = roots
        .iter()
        .enumerate()
        .map(|(id, root)| {
            json!({"id": id, "seed": root.seed, "turn": root.game.turn(),
               "seat": root.game.current_player_id()})
        })
        .collect();
    send(&mut output, json!(meta))?;

    let mut encoder = Encoder::new(false);
    let mut live: Vec<Live> = Vec::new();
    let mut branches: Vec<Branch> = Vec::new();
    let mut stats = Timings::default();
    let mut compact = false;
    let mut packed = false;
    #[cfg(all(feature = "metal-eval", target_os = "macos"))]
    let mut native: Option<arena_native_eval::NativeEval> = None;
    for line in std::io::stdin().lock().lines() {
        let started = Instant::now();
        let request: Request =
            serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let op = request.name();
        if let Request::Timings = request {
            send(&mut output, json!(std::mem::take(&mut stats)))?;
            continue;
        }
        stats.request_parse.record(started);
        let started = Instant::now();
        let reply = match request {
            Request::Begin { roots: ids } => {
                live.clear();
                branches.clear();
                let mut rows = Vec::new();
                for id in ids {
                    let root = roots.get(id).ok_or("invalid root index")?;
                    let mut board = Live {
                        id,
                        game: root.game.clone(),
                        moves: Vec::new(),
                        goal: None,
                        pov: root.game.current_player_id(),
                        plies: 0,
                        endpoint: None,
                        catalog: root.goals.clone(),
                        bots: std::array::from_fn(|_| Strategist::new()),
                        events: TerminalEvents::default(),
                        seed: root.seed,
                        target: None,
                        arena_stats: ArenaStats::default(),
                    };
                    let mut row = observed_live(&mut board, &mut encoder, &mut stats)?;
                    row["goals"] = json!(root.goals);
                    rows.push(row);
                    live.push(board);
                }
                json!(rows)
            }
            Request::Goals { choices } => {
                if choices.len() != live.len() {
                    return Err("goal count differs from live board count".into());
                }
                for (row, choice) in live.iter_mut().zip(choices) {
                    if let Some(choice) = choice {
                        row.goal =
                            Some(row.catalog.get(choice).ok_or("invalid goal index")?.clone());
                    } else if row.goal.is_none() && !is_game_over(&row.game.state) {
                        return Err("missing goal for active board".into());
                    }
                }
                json!(null)
            }
            Request::Imagine { first, steps } => {
                let next = workers.install(|| {
                    steps
                        .into_par_iter()
                        .map(|step| {
                            let mut local_stats = Timings::default();
                            if first {
                                let index = step.parent;
                                let row = live.get(index).ok_or("invalid live index")?;
                                let started = Instant::now();
                                let view = observation(&row.game, row.pov);
                                local_stats.shadow_observation.record(started);
                                advance(&view, &row.moves, step, index, true, &mut local_stats)
                            } else {
                                let parent =
                                    branches.get(step.parent).ok_or("invalid branch index")?;
                                advance(
                                    &parent.game,
                                    &parent.moves,
                                    step,
                                    parent.live,
                                    parent.valid,
                                    &mut local_stats,
                                )
                            }
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                branches = next;
                let rows = branches
                    .iter()
                    .map(|path| {
                        let root = &live[path.live];
                        let goal = root.goal.as_ref().ok_or("branch has no goal")?;
                        Ok(json!({"moves": codes(&path.moves), "valid": path.valid,
                        "progress": progress(&path.game, root.pov, goal)}))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                json!(rows)
            }
            Request::Commit { choices } => {
                if choices.len() != live.len() {
                    return Err("commit count differs from live board count".into());
                }
                let mut rows = Vec::new();
                for (root, choice) in live.iter_mut().zip(choices) {
                    if let Some(index) = choice {
                        let mv = root
                            .moves
                            .get(index)
                            .ok_or("real choice is outside its legal list")?;
                        let goal = root.goal.as_ref().ok_or("real move has no goal")?;
                        if mv.move_type() == MoveType::EndTurn {
                            root.endpoint = Some(progress(&root.game, root.pov, goal));
                        }
                        drop(commit(&mut root.game, mv.as_ref())?);
                        root.plies += 1;
                        if root.endpoint.is_none()
                            && (is_game_over(&root.game.state)
                                || root.game.current_player_id() != root.pov)
                        {
                            root.endpoint = Some(progress(&root.game, root.pov, goal));
                        }
                    } else if root.endpoint.is_none() {
                        return Err("missing action for an active board".into());
                    }
                    rows.push(observed_live(root, &mut encoder, &mut stats)?);
                }
                json!(rows)
            }
            Request::ArenaBegin {
                compact: use_compact,
                packed: use_packed,
            } => {
                compact = use_compact;
                packed = use_packed;
                branches.clear();
                live = workers.install(|| {
                    entries
                        .par_iter()
                        .enumerate()
                        .flat_map_iter(|(i, &entry)| {
                            [1, 2].into_iter().map(move |pov| (i, entry, pov))
                        })
                        .map(|(i, entry, pov)| {
                            let mut board = Live {
                                id: i * 2 + (pov - 1) as usize,
                                game: seed_game(entry, args.max_turns),
                                moves: Vec::new(),
                                pov,
                                goal: None,
                                plies: 0,
                                endpoint: None,
                                catalog: Vec::new(),
                                bots: std::array::from_fn(|_| Strategist::new()),
                                events: TerminalEvents::default(),
                                seed: entry.seed,
                                target: None,
                                arena_stats: ArenaStats::default(),
                            };
                            if board.game.current_player_id() != pov
                                && !is_game_over(&board.game.state)
                            {
                                fork_panel::fixed_turn(
                                    &mut board.game,
                                    &mut board.events,
                                    args.fixed_policy,
                                    &mut board.bots,
                                )?;
                            }
                            Ok(board)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                let rows = workers.install(|| {
                    live.par_iter_mut()
                        .map(|b| arena_row(b, true, compact, packed))
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::ArenaCommit { choices } => {
                if choices.len() != live.len() {
                    return Err("commit count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter_mut()
                        .zip(choices.into_par_iter())
                        .map(|(b, choice)| {
                            if is_game_over(&b.game.state) {
                                if choice.is_some() {
                                    return Err("terminal board received action".into());
                                }
                                return arena_row(b, false, compact, packed);
                            }
                            let index = choice.ok_or("missing action for active board")?;
                            let mv = b
                                .moves
                                .get(index)
                                .ok_or("real choice is outside its legal list")?;
                            b.events.apply(&mut b.game, mv.as_ref())?;
                            b.arena_stats.record(
                                b.plies,
                                mv.move_type() == MoveType::EndTurn,
                                b.moves.len(),
                                1,
                            );
                            b.plies += 1;
                            let new_turn = finish_round(b, args.fixed_policy)?;
                            arena_row(b, new_turn, compact, packed)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::ArenaCommitSequence { sequences } => {
                if sequences.len() != live.len() {
                    return Err("sequence count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter_mut()
                        .zip(sequences.into_par_iter())
                        .map(|(b, sequence)| {
                            if is_game_over(&b.game.state) {
                                if !sequence.is_empty() {
                                    return Err("terminal board received sequence".into());
                                }
                                return arena_row(b, false, compact, packed);
                            }
                            if sequence.is_empty() {
                                return Err("active board received empty sequence".into());
                            }
                            let start = b.plies;
                            let applied = apply_real_sequence(
                                &mut b.game,
                                b.pov,
                                &sequence,
                                &mut b.events,
                                &mut b.plies,
                            )?;
                            if applied == 0 {
                                return Err("first sequence move is not legal".into());
                            }
                            b.arena_stats.record(
                                start,
                                sequence[0][0] == 10,
                                b.moves.len(),
                                applied,
                            );
                            let new_turn = finish_round(b, args.fixed_policy)?;
                            let mut row = arena_row(b, new_turn, compact, packed)?;
                            row["applied"] = json!(applied);
                            Ok(row)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::ArenaStrategist {
                choices,
                standalone,
            } => {
                if choices.len() != live.len() {
                    return Err("goal count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter_mut()
                        .zip(choices.into_par_iter())
                        .map(|(b, choice)| {
                            if is_game_over(&b.game.state) {
                                if choice.is_some() {
                                    return Err("terminal board received goal".into());
                                }
                                return arena_row(b, false, compact, packed);
                            }
                            let goal = if standalone {
                                None
                            } else {
                                Some(
                                    b.catalog
                                        .get(choice.ok_or("missing goal for active board")?)
                                        .ok_or("invalid goal index")?
                                        .clone(),
                                )
                            };
                            b.goal = goal.clone();
                            for ply in 0..MAX_PLIES {
                                let view = observation(&b.game, b.pov);
                                let moves = legal_in_view(&b.game, &view);
                                let index = if ply + 1 == MAX_PLIES {
                                    moves
                                        .iter()
                                        .position(|m| m.move_type() == MoveType::EndTurn)
                                } else if let Some(goal) = &goal {
                                    fork_panel::strategist_index(
                                        &mut b.bots[(b.pov - 1) as usize],
                                        &view,
                                        goal,
                                        &moves,
                                    )
                                } else {
                                    fork_panel::fixed_index(
                                        FixedPolicy::Strategist,
                                        &mut b.bots[(b.pov - 1) as usize],
                                        &view,
                                        &moves,
                                    )
                                }
                                .ok_or("strategist has no legal action")?;
                                b.events.apply(&mut b.game, moves[index].as_ref())?;
                                b.arena_stats.record(
                                    ply,
                                    moves[index].move_type() == MoveType::EndTurn,
                                    moves.len(),
                                    1,
                                );
                                b.plies += 1;
                                if is_game_over(&b.game.state)
                                    || b.game.current_player_id() != b.pov
                                {
                                    break;
                                }
                            }
                            finish_round(b, args.fixed_policy)?;
                            arena_row(b, true, compact, packed)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::AuditMany { sequences } => {
                if sequences.len() != live.len() {
                    return Err("audit count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter()
                        .zip(sequences.into_par_iter())
                        .map(|(b, paths)| {
                            paths
                                .iter()
                                .map(|path| audit_path(b, path))
                                .collect::<Result<Vec<_>, String>>()
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::NativePlan => {
                #[cfg(all(feature = "metal-eval", target_os = "macos"))]
                {
                    use crate::native::PlanInput;
                    if native.is_none() {
                        native = Some(arena_native_eval::NativeEval::load(args)?);
                    }
                    let positions: Vec<usize> = live
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| {
                            b.endpoint.is_none() && !is_game_over(&b.game.state) && b.goal.is_none()
                        })
                        .map(|(i, _)| i)
                        .collect();
                    let inputs = workers.install(|| {
                        positions
                            .par_iter()
                            .map(|&i| {
                                let b = &live[i];
                                let view = observation(&b.game, b.pov);
                                let frame = Encoder::new(false).observed_frame(
                                    &b.game,
                                    &view.state,
                                    b.pov,
                                    false,
                                )?;
                                Ok(PlanInput {
                                    obs: frame.pack_compact(),
                                    goals: b.catalog.clone(),
                                })
                            })
                            .collect::<Result<Vec<_>, String>>()
                    })?;
                    let predictions = native.as_ref().unwrap().plans(inputs)?;
                    let mut rows = vec![Value::Null; live.len()];
                    for (i, (choice, target)) in positions.into_iter().zip(predictions) {
                        let b = &mut live[i];
                        b.goal = Some(
                            b.catalog
                                .get(choice)
                                .ok_or("native goal out of bounds")?
                                .clone(),
                        );
                        b.target = Some(target);
                        rows[i] = json!(choice);
                    }
                    json!(rows)
                }
                #[cfg(not(all(feature = "metal-eval", target_os = "macos")))]
                {
                    return Err("native planning requires macOS metal-eval".into());
                }
            }
            Request::NativeSearch | Request::ArenaNativeStep { .. } => {
                #[cfg(all(feature = "metal-eval", target_os = "macos"))]
                {
                    use crate::native::ActorInput;
                    if native.is_none() {
                        native = Some(arena_native_eval::NativeEval::load(args)?);
                    }
                    let positions: Vec<usize> = live
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| b.endpoint.is_none() && !is_game_over(&b.game.state))
                        .map(|(i, _)| i)
                        .collect();
                    let inputs = workers.install(|| {
                        positions
                            .par_iter()
                            .map(|&i| {
                                let b = &live[i];
                                let view = observation(&b.game, b.pov);
                                let frame = Encoder::new(false).observed_frame(
                                    &b.game,
                                    &view.state,
                                    b.pov,
                                    false,
                                )?;
                                Ok(ActorInput {
                                    obs: frame.pack_compact(),
                                    goal: b.goal.clone().ok_or("native board has no goal")?,
                                    target: b
                                        .target
                                        .clone()
                                        .ok_or("native board has no plan target")?,
                                    legal: codes(&b.moves),
                                    shared_board: None,
                                })
                            })
                            .collect::<Result<Vec<_>, String>>()
                    })?;
                    let outputs = native.as_ref().unwrap().search(inputs)?;
                    match request {
                        Request::ArenaNativeStep { single_move } => {
                            let mut paths: Vec<_> = (0..live.len()).map(|_| None).collect();
                            for (i, candidates) in positions.into_iter().zip(outputs) {
                                paths[i] = Some(
                                    candidates
                                        .into_iter()
                                        .next()
                                        .ok_or("native search returned no legal root candidate")?,
                                );
                            }
                            let rows = workers.install(|| {
                                live.par_iter_mut()
                                    .zip(paths.into_par_iter())
                                    .map(|(b, path)| {
                                        let Some(path) = path else {
                                            return arena_row(b, false, true, false);
                                        };
                                        let first = b
                                            .moves
                                            .get(path.root_index)
                                            .ok_or("native root index is invalid")?;
                                        if path.moves.first()
                                            != Some(&move_code(first.as_ref(), 11))
                                        {
                                            return Err(
                                                "native root code and legal index differ".into()
                                            );
                                        }
                                        let start = b.plies;
                                        let end = first.move_type() == MoveType::EndTurn;
                                        let applied = if single_move {
                                            b.events.apply(&mut b.game, first.as_ref())?;
                                            b.plies += 1;
                                            1
                                        } else {
                                            apply_real_sequence(
                                                &mut b.game,
                                                b.pov,
                                                &path.moves,
                                                &mut b.events,
                                                &mut b.plies,
                                            )?
                                        };
                                        if applied == 0 {
                                            return Err(
                                                "native first action did not execute".into()
                                            );
                                        }
                                        b.arena_stats.record(start, end, b.moves.len(), applied);
                                        let new_turn = finish_round(b, args.fixed_policy)?;
                                        let mut row = arena_row(b, new_turn, true, false)?;
                                        let object =
                                            row.as_object_mut().ok_or("invalid arena row")?;
                                        object.remove("moves");
                                        object.insert("applied".into(), json!(applied));
                                        Ok(row)
                                    })
                                    .collect::<Result<Vec<_>, String>>()
                            })?;
                            json!(rows)
                        }
                        _ => {
                            let mut rows = vec![Value::Null; live.len()];
                            for (i, paths) in positions.into_iter().zip(outputs) {
                                rows[i] = arena_native_eval::paths_json(paths);
                            }
                            json!(rows)
                        }
                    }
                }
                #[cfg(not(all(feature = "metal-eval", target_os = "macos")))]
                {
                    return Err("native search requires macOS metal-eval".into());
                }
            }
            Request::NativeTimings => {
                #[cfg(all(feature = "metal-eval", target_os = "macos"))]
                {
                    native.as_ref().map_or(Value::Null, |n| n.timing_report())
                }
                #[cfg(not(all(feature = "metal-eval", target_os = "macos")))]
                {
                    Value::Null
                }
            }
            Request::Audit { sequences } => {
                if sequences.len() != live.len() {
                    return Err("audit count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter()
                        .zip(sequences.into_par_iter())
                        .map(|(b, seq)| audit_path(b, &seq))
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::Results => {
                let rows = live.par_iter_mut().map(|root| {
                    let endpoint = root.endpoint.ok_or("actor did not finish its turn")?;
                    let goal = root.goal.as_ref().ok_or("result has no goal")?;
                    let mut events = TerminalEvents::default();
                    let mut bots = std::array::from_fn(|_| Strategist::new());
                    if !is_game_over(&root.game.state) {
                        fork_panel::fixed_turn(&mut root.game, &mut events, args.fixed_policy, &mut bots)?;
                    }
                    let reply = progress(&root.game, root.pov, goal);
                    while !is_game_over(&root.game.state) {
                        fork_panel::fixed_turn(&mut root.game, &mut events, args.fixed_policy, &mut bots)?;
                    }
                    let (outcome, _, _) = result_of(&root.game, root.pov);
                    Ok(json!({"end": endpoint, "reply": reply, "outcome": outcome, "plies": root.plies}))
                }).collect::<Result<Vec<_>, String>>()?;
                json!(rows)
            }
            Request::Timings => unreachable!(),
        };
        stats.handlers.entry(op).or_default().record(started);
        let started = Instant::now();
        send(&mut output, reply)?;
        stats.send.entry(op).or_default().record(started);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_legal_order_matches_research_intersection() {
        let game = seed_game(
            SeedEntry {
                seed: 900001,
                tribes: None,
            },
            30,
        );
        let view = observation(&game, game.current_player_id());
        let mut fast = view.legal_moves();
        fast.retain(|m| m.move_type() != MoveType::Resign);
        fast.sort_by_cached_key(|m| m.serialize().to_string());
        let expected = legal_in_view(&view, &view);
        assert_eq!(codes(&fast), codes(&expected));
    }

    #[test]
    fn sequence_stops_after_end_turn() {
        let mut game = seed_game(
            SeedEntry {
                seed: 900001,
                tribes: None,
            },
            30,
        );
        let pov = game.current_player_id();
        let view = observation(&game, pov);
        let moves = legal_in_view(&game, &view);
        let end = moves
            .iter()
            .find(|m| m.move_type() == MoveType::EndTurn)
            .unwrap();
        let code = move_code(end.as_ref(), 11);
        let mut events = TerminalEvents::default();
        let mut plies = 0;
        let applied =
            apply_real_sequence(&mut game, pov, &[code, code], &mut events, &mut plies).unwrap();
        assert_eq!(applied, 1);
        assert_ne!(game.current_player_id(), pov);
    }
}
