use super::native::{Client, best, select};
use super::trajectory::TrajectoryTiming;
use super::*;
use polyfish::ai::eval_backend::{self, PlayerBackend};
use polyfish::ai::eval_server::{EvalServerConfig, Evaluator};
use polyfish::ai::network::PolyZeroNet;
use polyfish::ai::strategist::Strategist;
use polyfish::replay::load_replay;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

#[path = "actor_search_probe.rs"]
pub(super) mod actor_search_probe;
#[path = "attack_arena.rs"]
pub(super) mod attack_arena;
#[path = "fork_panel.rs"]
mod fork_panel;
#[path = "move_forks.rs"]
pub(super) mod move_forks;
#[path = "portfolio/main.rs"]
pub(super) mod portfolio;
#[path = "ppo.rs"]
mod ppo;
#[path = "reach_search.rs"]
mod reach_search;
pub(super) mod sequence_corpus;
pub(super) use fork_panel::run as fork_panel;

#[cfg(all(feature = "metal-eval", target_os = "macos"))]
#[path = "comparison/a1_turn.rs"]
mod a1_turn;

enum Player<'a> {
    Graph(&'a Client),
    Fixed(FixedPolicy),
    ForcedGoal(&'a [Goal]),
    Ppo(&'a Evaluator),
    Replay(&'a mut VecDeque<(i32, i32, Action)>),
}

impl Player<'_> {
    fn encoder(&self) -> Encoder {
        match self {
            Self::Graph(client) => Encoder::new(client.roads),
            _ => Encoder::default(),
        }
    }
}

struct Played {
    pov: i32,
    root: i32,
    catalog: Vec<Goal>,
    chosen: usize,
    states: Vec<Frame>,
    plies: Vec<Ply>,
    commands: Vec<Action>,
    pre_end: usize,
    summary: Value,
    goal_executor: Option<GoalExecutor>,
    root_policy: Option<FixedPolicy>,
    continuation_policy: Option<FixedPolicy>,
}

fn trace_state(game: &Game, events: &TerminalEvents) -> Value {
    let stats = events.outcome(game, false).sides;
    let sides = stats.map(|side| {
        let tribe = &game.state.tribes[&side.player];
        let cities: Vec<_> = tribe
            .cities
            .iter()
            .map(|city| json!({"tile":city.idx,"level":city.level}))
            .collect();
        let units: Vec<_> = tribe
            .units
            .iter()
            .map(|unit| {
                json!({"tile":unit.coords.idx,"kind":format!("{:?}", unit.unit_type),
                "hp":unit.health,"veteran":unit.veteran})
            })
            .collect();
        json!({"stats":side,"tribe":format!("{:?}", tribe.tribe_type),
            "capital":tribe.starting_tile_coords.idx,"cities":cities,"units":units})
    });
    json!(sides)
}

fn trace_unit(game: &Game, tile: Result<usize, String>) -> Option<Value> {
    let tile = tile.ok()? as i32;
    let unit = game
        .state
        .tribes
        .values()
        .flat_map(|t| &t.units)
        .find(|u| u.coords.idx == tile)?;
    Some(json!({"kind":format!("{:?}", unit.unit_type),"hp":unit.health,"owner":unit.owner}))
}

fn played_turn(
    game: &mut Game,
    events: &mut TerminalEvents,
    player: &mut Player<'_>,
    encoder: &mut Encoder,
    args: &Args,
    capture: bool,
    forced: Option<usize>,
    mirror_seed: Option<i64>,
    strategist: &mut Strategist,
) -> Result<Played, String> {
    let pov = game.state.settings.current_player_turn_id;
    let root = game.state.settings.turn;
    let start = Instant::now();
    let mut trace = args
        .comparison_trace
        .then(|| json!({"start":trace_state(game, events)}));
    let mut view = polyfish::research::observation(game, pov);
    let goal_executor =
        matches!(player, Player::Graph(_) | Player::ForcedGoal(_)).then_some(args.goal_executor);
    let a1_actor = goal_executor == Some(GoalExecutor::A1);
    let model_actor = a1_actor || goal_executor == Some(GoalExecutor::Model);
    let goals = match player {
        Player::ForcedGoal(goals) => goals.to_vec(),
        _ if capture || matches!(player, Player::Graph(_)) => catalog(&view.state, pov),
        _ => Vec::new(),
    };
    let need_frame = capture || model_actor;
    let mut frame = (need_frame || matches!(player, Player::Graph(_)))
        .then(|| encoder.observed_frame(game, &view.state, pov, capture))
        .transpose()?;
    let (mut chosen, target) = match player {
        Player::Graph(client) => {
            let plans = client.plan(frame.as_ref().unwrap(), &goals)?;
            let selected = select(args, &goals, &plans, client.latent)?;
            let chosen = match forced {
                Some(idx) => idx,
                None => selected,
            };
            if let Some(trace) = &mut trace {
                let candidates: Vec<_> = goals.iter().zip(plans.chunks_exact(client.latent + 3))
                    .map(|(goal, row)| json!({"goal":goal,"proposal":row[0],"direct":row[1],"value":row[2]}))
                    .collect();
                trace["plan"] = json!({"candidates":candidates,"chosen":chosen});
            }
            let start = chosen * (client.latent + 3) + 3;
            (chosen, plans[start..start + client.latent].to_vec())
        }
        _ => (forced.unwrap_or(0), Vec::new()),
    };
    let hindsight = capture && matches!(player, Player::Replay(_));
    let initial_goals: Vec<_> = if hindsight {
        goals
            .iter()
            .map(|g| goal_reached(&game.state, pov, g))
            .collect()
    } else {
        Vec::new()
    };
    let reached = |game: &Game| {
        goals
            .iter()
            .zip(&initial_goals)
            .position(|(goal, was_reached)| !was_reached && goal_reached(&game.state, pov, goal))
    };
    let mut states = Vec::new();
    let mut plies = Vec::new();
    let mut commands = Vec::new();
    let mut trace_moves = Vec::new();
    let mut pre_end = None;
    let mut steps = 0;
    let mut immediate_pass = false;
    let mut completion_path = Vec::new();
    #[cfg(all(feature = "metal-eval", target_os = "macos"))]
    let mut a1_turn = a1_turn::TurnSearch::default();
    for ply in 0..MAX_PLIES {
        let mut completion_starts = Vec::new();
        let moves = legal_in_view(game, &view);
        let codes: Vec<_> = if need_frame {
            moves.iter().map(|m| move_code(m.as_ref(), 11)).collect()
        } else {
            Vec::new()
        };
        let picked = match player {
            Player::Replay(tape) => {
                let (turn, seat, command) = tape.pop_front().ok_or("early end of replay")?;
                if (turn, seat) != (root, pov) {
                    return Err("replay turn or seat differs from the engine".into());
                }
                moves.iter().position(|m| {
                    Action::from_move(m.as_ref()).is_ok_and(|action| action == command)
                })
            }
            _ if ply + 1 == MAX_PLIES => moves
                .iter()
                .position(|m| m.move_type() == MoveType::EndTurn),
            Player::Graph(client) if a1_actor => {
                #[cfg(all(feature = "metal-eval", target_os = "macos"))]
                {
                    let sampling = mirror_seed
                        .filter(|_| args.self_play_temperature > 0.0)
                        .map(|seed| {
                            let draw = crate::sampling::decision_seed(
                                args.self_play_sampling_seed,
                                0,
                                seed,
                                pov,
                                root,
                                ply,
                            );
                            (args.self_play_temperature, draw)
                        });
                    Some(a1_turn.choose(
                        client,
                        frame.as_ref().unwrap(),
                        &goals[chosen],
                        &target,
                        &codes,
                        sampling,
                    )?)
                }
                #[cfg(not(all(feature = "metal-eval", target_os = "macos")))]
                {
                    let _ = client;
                    return Err("the A1 goal executor requires macOS metal-eval".into());
                }
            }
            Player::Graph(client) if model_actor && moves.len() > 1 => {
                let scores =
                    client.act(frame.as_ref().unwrap(), &goals[chosen], &target, &codes)?;
                Some(
                    if let Some(seed) = mirror_seed.filter(|_| args.self_play_temperature > 0.0) {
                        use crate::sampling::{SamplingSpec, choose, draw};
                        let spec = SamplingSpec {
                            temperature: args.self_play_temperature.into(),
                            draw: draw(args.self_play_sampling_seed, 0, seed, pov, root, ply),
                        };
                        choose(&scores, Some(spec))?.index
                    } else {
                        best(&scores)?
                    },
                )
            }
            Player::Graph(_) if model_actor => (!moves.is_empty()).then_some(0),
            Player::Fixed(policy) => fork_panel::fixed_index(*policy, strategist, &view, &moves),
            Player::Graph(_) | Player::ForcedGoal(_)
                if args.goal_executor == GoalExecutor::Directed =>
            {
                fork_panel::directed_index(&view, &goals[chosen], &moves, ply)
            }
            Player::Graph(_) | Player::ForcedGoal(_) => {
                let goal = &goals[chosen];
                let fallback = fork_panel::strategist_index(strategist, &view, goal, &moves);
                if args.goal_executor == GoalExecutor::StrategistSearch && goal.kind == 0 {
                    if ply == 0 {
                        if let Some(found) = reach_search::find(&view, &moves, goal.tile) {
                            completion_starts = found.starts;
                            completion_path.extend(found.rest.into_iter().rev());
                            Some(found.first)
                        } else {
                            fallback
                        }
                    } else if let Some(action) = completion_path.last()
                        && let Some(index) = moves.iter().position(|mv| {
                            Action::from_move(mv.as_ref()).is_ok_and(|actual| actual == *action)
                        })
                        && reach_search::still_completes(
                            &view,
                            completion_path.iter().rev(),
                            goal.tile,
                        )
                    {
                        completion_path.pop();
                        Some(index)
                    } else {
                        completion_path.clear();
                        fallback
                    }
                } else {
                    fallback
                }
            }
            Player::Ppo(evaluator) => Some(ppo::greedy(evaluator, &view, &moves)?),
        }
        .ok_or_else(|| format!("no matching legal move at turn {root} seat {pov} ply {ply}"))?;
        let mv = &moves[picked];
        if mv.move_type() == MoveType::EndTurn {
            pre_end = Some(ply);
            immediate_pass = ply == 0 && moves.len() > 1;
            if let Some(trace) = &mut trace {
                trace["before_end_turn"] = trace_state(game, events);
            }
            if hindsight {
                chosen = reached(game).unwrap_or_else(|| first_goal(&goals));
            }
        }
        if capture {
            states.push(frame.take().unwrap());
            plies.push(Ply {
                legal: codes,
                chosen: picked,
                completion_starts,
            });
            commands.push(Action::from_move(mv.as_ref()).map_err(|e| e.to_string())?);
        }
        let trace_move = trace.as_ref().map(|_| {
            json!({"command":mv.serialize(),"description":mv.describe(&game.state),
                "source_unit":trace_unit(game, mv.source_idx()),
                "target_unit":trace_unit(game, mv.target_idx())})
        });
        let reserve_floor = (goal_executor.is_some()
            && !model_actor
            && goals[chosen].kind == 2
            && mv.move_type() != MoveType::EndTurn)
            .then(|| goals[chosen].reserve.min(view.state.tribes[&pov].stars));
        #[cfg(all(feature = "metal-eval", target_os = "macos"))]
        let explored_before = (a1_actor && mv.move_type() == MoveType::Step)
            .then(|| a1_turn::explored_tiles(game, pov));
        events.apply(game, mv.as_ref())?;
        #[cfg(all(feature = "metal-eval", target_os = "macos"))]
        if a1_actor
            && explored_before.is_none_or(|before| before != a1_turn::explored_tiles(game, pov))
        {
            a1_turn.clear();
        }
        if reserve_floor.is_some_and(|floor| game.state.tribes[&pov].stars < floor) {
            return Err(format!(
                "bank move spent below reserve on turn {root} seat {pov} ply {ply}"
            ));
        }
        if let Some(mut row) = trace_move {
            if mv.move_type() == MoveType::Attack {
                row["target_after"] = json!(trace_unit(game, mv.target_idx()));
            }
            trace_moves.push(row);
        }
        steps += 1;
        if is_game_over(&game.state) || game.state.settings.current_player_turn_id != pov {
            break;
        }
        view = polyfish::research::observation(game, pov);
        if need_frame {
            frame = Some(encoder.observed_frame(game, &view.state, pov, capture)?);
        }
    }
    if !is_game_over(&game.state) && game.state.settings.current_player_turn_id == pov {
        return Err("comparison exceeded its per-turn move guard".into());
    }
    let summary = if capture {
        if goal_executor == Some(GoalExecutor::StrategistSearch)
            && !goal_reached(&game.state, pov, &goals[chosen])
        {
            for ply in &mut plies {
                ply.completion_starts.clear();
            }
        }
        if hindsight && pre_end.is_none() {
            chosen = reached(game).unwrap_or_else(|| first_goal(&goals));
        }
        states.push(encoder.frame(game, pov, true)?);
        Value::Null
    } else {
        let tribe = &game.state.tribes[&pov];
        let mut summary = json!({"seat":pov,"turn":root,"moves":steps,"seconds":start.elapsed().as_secs_f64(),
            "immediate_pass":immediate_pass,
            "cities":tribe.cities.len(),"income":polyfish::functions::get_tribe_spt(&game.state,tribe),
            "kills":tribe.kills,"casualties":tribe.casualties});
        if let Some(mut trace) = trace {
            if pre_end.is_none() {
                trace["before_end_turn"] = trace_state(game, events);
            }
            trace["commands"] = json!(trace_moves);
            summary["trace"] = trace;
        }
        summary
    };
    Ok(Played {
        pov,
        root,
        catalog: goals,
        chosen,
        states,
        plies,
        commands,
        pre_end: pre_end.unwrap_or(steps),
        summary,
        goal_executor,
        root_policy: None,
        continuation_policy: None,
    })
}

impl Played {
    fn write(
        self,
        game: &Game,
        encoder: &mut Encoder,
        seed: i64,
        sink: &TrajectorySink,
        provenance: Option<f32>,
        hindsight: bool,
        discard: bool,
    ) -> Result<(), String> {
        if discard {
            return Ok(());
        }
        let id = format!("{seed}:{}", self.pov);
        self.write_for(game, encoder, seed, sink, provenance, hindsight, &id)
    }

    fn write_for(
        self,
        game: &Game,
        encoder: &mut Encoder,
        seed: i64,
        sink: &TrajectorySink,
        provenance: Option<f32>,
        hindsight: bool,
        id: &str,
    ) -> Result<(), String> {
        let reply = encoder.frame(game, self.pov, true)?;
        let turn = Turn {
            states: self.states,
            plies: self.plies,
            pre_end: self.pre_end,
            reply,
            outcomes: features::outcomes(&game.state, self.pov),
            mobility: false,
        };
        sink.write_json(|| json!({"schema":SCHEMA,"type":"turn","id":id,
            "seed":seed,"seat":self.pov,"root":self.root,"chosen":self.chosen,"catalog":self.catalog,
            "factual":provenance.is_none(),"result":provenance,"hindsight":hindsight,
            "goal_executor":self.goal_executor,"root_policy":self.root_policy,
            "continuation_policy":self.continuation_policy,
            "turn":turn,"commands":self.commands}))
    }
}

struct ForkStart {
    game: Game,
    events: TerminalEvents,
    goals: Vec<Goal>,
    chosen: usize,
    strategists: [Strategist; 2],
}

fn write_fork(
    mut fork: ForkStart,
    seed: i64,
    args: &Args,
    client: &Client,
    sink: &TrajectorySink,
) -> Result<(), String> {
    let pov = fork.game.state.settings.current_player_turn_id;
    let side = (pov - 1) as usize;
    let mut player = Player::Graph(client);
    let mirror_seed = (args.mode == Mode::GraphMirror).then_some(seed);
    let alternate = (fork.chosen + 1 + seed.rem_euclid(fork.goals.len() as i64 - 1) as usize)
        % fork.goals.len();
    let mut encoder = player.encoder();
    let mut other = player.encoder();
    let first = played_turn(
        &mut fork.game,
        &mut fork.events,
        &mut player,
        &mut encoder,
        args,
        true,
        Some(alternate),
        mirror_seed,
        &mut fork.strategists[side],
    )?;
    if !is_game_over(&fork.game.state) {
        played_turn(
            &mut fork.game,
            &mut fork.events,
            &mut player,
            &mut other,
            args,
            false,
            None,
            mirror_seed,
            &mut fork.strategists[1 - side],
        )?;
    }
    let reply = fork.game.clone();
    for _ in 0..80 {
        if is_game_over(&fork.game.state) {
            return first.write(
                &reply,
                &mut encoder,
                seed,
                sink,
                Some(result_of(&fork.game, pov).0),
                false,
                args.graph_discard_records,
            );
        }
        let next_side = (fork.game.current_player_id() - 1) as usize;
        let turn_encoder = if next_side == side {
            &mut encoder
        } else {
            &mut other
        };
        played_turn(
            &mut fork.game,
            &mut fork.events,
            &mut player,
            turn_encoder,
            args,
            false,
            None,
            mirror_seed,
            &mut fork.strategists[next_side],
        )?;
    }
    Err("comparison branch exceeded its turn guard".into())
}

fn play_game(
    game: &mut Game,
    seed: i64,
    mut players: [Player<'_>; 2],
    args: &Args,
    sink: Option<&TrajectorySink>,
    hindsight: bool,
) -> Result<(TerminalOutcome, Vec<Value>), String> {
    let mut encoders = [players[0].encoder(), players[1].encoder()];
    let mut strategists = std::array::from_fn::<_, 2, _>(|_| Strategist::new());
    let mut events = TerminalEvents::default();
    let mut pending: Option<Played> = None;
    let mut fork = None;
    let mut summaries = Vec::new();
    for _ in 0..80 {
        if is_game_over(&game.state) {
            break;
        }
        let pov = game.state.settings.current_player_turn_id;
        let side = (pov - 1) as usize;
        let before = (sink.is_some()
            && !hindsight
            && fork.is_none()
            && game.state.settings.turn >= args.graph_fork_min_turn + seed.rem_euclid(10) as i32
            && pov == 1 + seed.rem_euclid(2) as i32)
            .then(|| {
                (
                    game.clone(),
                    events.clone(),
                    strategists.each_ref().map(Strategist::fork),
                )
            });
        let turn = played_turn(
            game,
            &mut events,
            &mut players[side],
            &mut encoders[side],
            args,
            sink.is_some(),
            None,
            (args.mode == Mode::GraphMirror).then_some(seed),
            &mut strategists[side],
        )?;
        if let Some(sink) = sink {
            if let Some(prev) = pending.take() {
                let idx = (prev.pov - 1) as usize;
                prev.write(
                    game,
                    &mut encoders[idx],
                    seed,
                    sink,
                    None,
                    hindsight,
                    args.graph_discard_records,
                )?;
            }
            if let Some((initial, initial_events, initial_strategists)) = before {
                if turn.catalog.len() > 1 {
                    fork = Some(ForkStart {
                        game: initial,
                        events: initial_events,
                        goals: turn.catalog.clone(),
                        chosen: turn.chosen,
                        strategists: initial_strategists,
                    });
                }
            }
            pending = Some(turn);
        } else {
            summaries.push(turn.summary);
        }
    }
    if !is_game_over(&game.state) {
        return Err("comparison exceeded its game turn guard".into());
    }
    let (_, _, elimination) = result_of(game, 1);
    let terminal = events.outcome(game, elimination);
    if let Some(sink) = sink {
        if let Some(prev) = pending {
            let idx = (prev.pov - 1) as usize;
            prev.write(
                game,
                &mut encoders[idx],
                seed,
                sink,
                None,
                hindsight,
                args.graph_discard_records,
            )?;
        }
        if let (Some(fork), Player::Graph(client)) = (fork, &players[0]) {
            write_fork(fork, seed, args, client, sink)?;
        }
        for pov in [1, 2] {
            if args.graph_discard_records {
                break;
            }
            let (result, score, _) = result_of(game, pov);
            sink.write_json(|| {
                json!({"schema":SCHEMA,"type":"result","id":format!("{seed}:{pov}"),
                "seed":seed,"seat":pov,"result":result,"score_result":score,"terminal":terminal,
                    "max_turns":game.state.settings.max_turns,
                "tribes": [game.state.tribes[&1].tribe_type, game.state.tribes[&2].tribe_type]})
            })?;
        }
    }
    Ok((terminal, summaries))
}

fn graph_output(args: &Args) -> Result<&Path, String> {
    let output = Path::new(args.output.as_deref().ok_or("comparison needs --output")?);
    fs::create_dir_all(output).map_err(|e| e.to_string())?;
    Ok(output)
}

fn file_game(
    output: &Path,
    seed: i64,
    work: impl FnOnce(&TrajectorySink) -> Result<(), String>,
) -> Result<(), String> {
    timed_file_game(output, seed, work).map(|_| ())
}

fn timed_file_game(
    output: &Path,
    seed: i64,
    work: impl FnOnce(&TrajectorySink) -> Result<(), String>,
) -> Result<TrajectoryTiming, String> {
    let path = output.join(format!("{seed}.jsonl.gz"));
    let temp = output.join(format!("{seed}.staging.gz"));
    if path.exists() {
        return Err(format!("graph shard already exists at {}", path.display()));
    }
    let sink = TrajectorySink::create(temp.to_str().ok_or("non-UTF8 graph shard path")?)?;
    let result = work(&sink).and_then(|_| sink.finish()).and_then(|_| {
        let started = Instant::now();
        fs::rename(&temp, path).map_err(|e| e.to_string())?;
        Ok(sink.timing(started.elapsed()))
    });
    if result.is_err() {
        drop(sink);
        let _ = fs::remove_file(temp);
    }
    result
}

fn pool(args: &Args) -> Result<rayon::ThreadPool, String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.native_workers.max(1))
        .build()
        .map_err(|e| e.to_string())
}

include!("replay.rs");

pub(super) fn run(args: &Args, client: Option<&Client>) -> Result<(), String> {
    if args.mode == Mode::GraphMirror {
        let started = Instant::now();
        let output = graph_output(args)?;
        let client = client.ok_or("graph mirror needs --model")?;
        let entries = seeds(args)?;
        let timing = pool(args)?.install(|| {
            entries
                .par_iter()
                .map(|entry| {
                    let mut game = seed_game(*entry, args.max_turns);
                    let mut play = |sink: &TrajectorySink| {
                        play_game(
                            &mut game,
                            entry.seed,
                            [Player::Graph(client), Player::Graph(client)],
                            args,
                            Some(sink),
                            false,
                        )
                        .map(|_| ())
                    };
                    if args.graph_discard_records {
                        play(&TrajectorySink::discard()).map(|_| TrajectoryTiming::default())
                    } else {
                        timed_file_game(output, entry.seed, play)
                    }
                    .map_err(|err| format!("seed {}: {err}", entry.seed))
                })
                .try_reduce(TrajectoryTiming::default, |mut total, shard| {
                    total += shard;
                    Ok(total)
                })
        })?;
        println!(
            "{}",
            json!({"games":entries.len(), "goal_executor":args.goal_executor,
            "seconds":started.elapsed().as_secs_f64(),
            "trajectory_output":(!args.graph_discard_records).then(|| timing.report()),
            "search_width":(args.goal_executor == GoalExecutor::A1).then_some(args.search_width),
            "search_depth":(args.goal_executor == GoalExecutor::A1).then_some(args.search_depth),
            "self_play_temperature":args.self_play_temperature,
            "self_play_sampling_seed":args.self_play_sampling_seed})
        );
        return Ok(());
    }
    if let Some(model_path) = args.comparison_ppo.as_deref() {
        let device = eval_backend::select_device().map_err(|e| e.to_string())?;
        let vb = unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                &[model_path],
                candle_core::DType::F32,
                &device,
            )
        }
        .map_err(|e| e.to_string())?;
        let model = Arc::new(PolyZeroNet::new(vb).map_err(|e| e.to_string())?);
        let backend = eval_backend::resolve_eval_backend_kind(&args.ppo_backend)
            .map_err(|e| e.to_string())?;
        let workers = args.comparison_eval_servers.max(1);
        let (servers, _, evaluator, _) = eval_backend::build_two_player_evaluators(
            backend,
            workers,
            EvalServerConfig {
                max_batch: 256,
                coalesce_timeout: Duration::from_millis(1),
                cache_capacity: Some(524288 / workers),
                pipeline_workers: 2,
            },
            PlayerBackend {
                model_path,
                candle_net: &model,
            },
            None,
        );
        let result = if args.mode == Mode::PpoCollect {
            ppo::collect(args, &evaluator)
        } else {
            arena(args, client, Some(&evaluator))
        };
        drop(evaluator);
        drop(servers);
        result
    } else if args.mode == Mode::PpoCollect {
        Err("ppo-collect needs --comparison-ppo".into())
    } else {
        arena(args, client, None)
    }
}

fn arena(
    args: &Args,
    client: Option<&Client>,
    evaluator: Option<&Evaluator>,
) -> Result<(), String> {
    let start = Instant::now();
    let entries: Vec<_> = seeds(args)?
        .into_iter()
        .flat_map(|entry| [(entry, 1), (entry, 2)])
        .collect();
    let rows: Result<Vec<_>, String> = pool(args)?.install(|| {
        entries
            .par_iter()
            .map(|&(entry, seat)| {
                let mut game = seed_game(entry, args.max_turns);
                let standalone = evaluator.map_or(Player::Fixed(args.fixed_policy), Player::Ppo);
                let (first, second) = match client {
                    Some(c) => (Player::Graph(c), standalone),
                    None => (standalone, Player::Fixed(FixedPolicy::Greedy)),
                };
                let seats = if seat == 1 {
                    [first, second]
                } else {
                    [second, first]
                };
                let (terminal, turns) = play_game(&mut game, entry.seed, seats, args, None, false)?;
                let (result, score, _) = result_of(&game, seat);
                Ok(
                    json!({"seed":entry.seed,"seat":seat,"result":result,"score_result":score,
            "terminal":terminal,"turns":turns}),
                )
            })
            .collect()
    });
    let rows = rows?;
    let sink = TrajectorySink::create(
        args.output
            .as_deref()
            .ok_or("comparison arena needs --output")?,
    )?;
    for row in &rows {
        sink.write(row)?;
    }
    sink.finish()?;
    println!(
        "{}",
        json!({"games":rows.len(),"seconds":start.elapsed().as_secs_f64()})
    );
    Ok(())
}
