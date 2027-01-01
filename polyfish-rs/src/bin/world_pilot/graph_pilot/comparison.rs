use super::*;
type Planner<'a> = dyn Fn(&Frame, &[Goal]) -> Result<usize, String> + Sync + 'a;

pub(super) enum Player<'a> {
    Graph(&'a Planner<'a>),
    Replay(&'a mut VecDeque<(i32, i32, Action)>),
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
    hindsight: bool,
}

fn played_turn(
    game: &mut Game,
    events: &mut TerminalEvents,
    player: &mut Player<'_>,
    capture: bool,
    forced: Option<usize>,
    strategist: &mut Strategist,
) -> Result<Played, String> {
    let pov = game.state.settings.current_player_turn_id;
    let root = game.state.settings.turn;

    let mut view = polyfish::research::observation(game, pov);
    let goals = catalog(&view.state, pov);
    let frame = frame::observed_frame(game, &view.state, pov, capture)?;
    let mut chosen = match player {
        Player::Graph(client) => match forced {
            Some(index) => index,
            None => client(&frame, &goals)?,
        },
        Player::Replay(_) => 0,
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
    let mut states = if capture { vec![frame] } else { Vec::new() };
    let mut plies = Vec::new();
    let mut commands = Vec::new();

    let mut pre_end = None;
    for ply in 0..MAX_PLIES {
        let moves = legal_in_view(game, &view);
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

            Player::Graph(_) => {
                strategist::strategist_index(strategist, &view, &goals[chosen], &moves)
            }
        }
        .ok_or_else(|| format!("no matching legal move at turn {root} seat {pov} ply {ply}"))?;
        let mv = &moves[picked];
        if mv.move_type() == MoveType::EndTurn {
            pre_end = Some(ply);
            if hindsight {
                chosen = reached(game).unwrap_or_else(|| first_goal(&goals));
            }
        }
        if capture {
            plies.push(Ply {
                legal: moves.iter().map(|m| move_code(m.as_ref(), 11)).collect(),
                chosen: picked,
            });
            commands.push(Action::from_move(mv.as_ref()).map_err(|e| e.to_string())?);
        }

        let reserve_floor = (matches!(player, Player::Graph(_))
            && goals[chosen].kind == 2
            && mv.move_type() != MoveType::EndTurn)
            .then(|| goals[chosen].reserve.min(view.state.tribes[&pov].stars));
        events.apply(game, mv.as_ref())?;
        if reserve_floor.is_some_and(|floor| game.state.tribes[&pov].stars < floor) {
            return Err(format!(
                "bank move spent below reserve on turn {root} seat {pov} ply {ply}"
            ));
        }
        if is_game_over(&game.state) || game.state.settings.current_player_turn_id != pov {
            break;
        }
        view = polyfish::research::observation(game, pov);

        if capture {
            states.push(frame::observed_frame(game, &view.state, pov, true)?);
        }
    }
    if !is_game_over(&game.state) && game.state.settings.current_player_turn_id == pov {
        return Err("graph turn exceeded its move guard".into());
    }
    if capture {
        if hindsight && pre_end.is_none() {
            chosen = reached(game).unwrap_or_else(|| first_goal(&goals));
        }
        states.push(frame::frame(game, pov, true)?);
    }
    Ok(Played {
        pov,
        root,
        catalog: goals,
        chosen,
        states,
        hindsight,
        pre_end: pre_end.unwrap_or(plies.len()),
        plies,
        commands,
    })
}

impl Played {
    fn write(
        self,
        game: &Game,
        seed: i64,
        sink: &mut TrajectorySink,
        provenance: Option<f32>,
    ) -> Result<(), String> {
        let id = format!("{seed}:{}", self.pov);
        let reply = frame::frame(game, self.pov, true)?;
        let turn = Turn {
            states: self.states,
            plies: self.plies,
            pre_end: self.pre_end,
            reply,
            outcomes: features::outcomes(&game.state, self.pov),
            mobility: false,
        };
        sink.write_json(json!({"schema":SCHEMA,"type":"turn","id":id,
            "seed":seed,"seat":self.pov,"root":self.root,"chosen":self.chosen,"catalog":self.catalog,
            "factual":provenance.is_none(),"result":provenance,"hindsight":self.hindsight,
            "goal_executor":(!self.hindsight).then_some("strategist"),
            "root_policy":null,"continuation_policy":null,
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
    client: &Planner<'_>,
    sink: &mut TrajectorySink,
) -> Result<(), String> {
    let pov = fork.game.state.settings.current_player_turn_id;
    let side = (pov - 1) as usize;
    let mut player = Player::Graph(client);

    let alternate = (fork.chosen + 1 + seed.rem_euclid(fork.goals.len() as i64 - 1) as usize)
        % fork.goals.len();
    let first = played_turn(
        &mut fork.game,
        &mut fork.events,
        &mut player,
        true,
        Some(alternate),
        &mut fork.strategists[side],
    )?;
    if !is_game_over(&fork.game.state) {
        played_turn(
            &mut fork.game,
            &mut fork.events,
            &mut player,
            false,
            None,
            &mut fork.strategists[1 - side],
        )?;
    }
    let reply = fork.game.clone();
    for _ in 0..80 {
        if is_game_over(&fork.game.state) {
            return first.write(&reply, seed, sink, Some(result_of(&fork.game, pov).0));
        }
        let next_side = (fork.game.current_player_id() - 1) as usize;
        played_turn(
            &mut fork.game,
            &mut fork.events,
            &mut player,
            false,
            None,
            &mut fork.strategists[next_side],
        )?;
    }
    Err("comparison branch exceeded its turn guard".into())
}

pub(super) fn play_game(
    game: &mut Game,
    seed: i64,
    mut players: [Player<'_>; 2],
    sink: &mut TrajectorySink,
) -> Result<TerminalOutcome, String> {
    let hindsight = matches!(players[0], Player::Replay(_));
    let mut strategists = std::array::from_fn::<_, 2, _>(|_| Strategist::new());
    let mut events = TerminalEvents::default();
    let mut pending: Option<Played> = None;
    let mut fork = None;

    for _ in 0..80 {
        if is_game_over(&game.state) {
            break;
        }
        let pov = game.state.settings.current_player_turn_id;
        let side = (pov - 1) as usize;
        let before = (!hindsight
            && fork.is_none()
            && game.state.settings.turn >= 3 + seed.rem_euclid(10) as i32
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
            true,
            None,
            &mut strategists[side],
        )?;
        if let Some(prev) = pending.take() {
            prev.write(game, seed, sink, None)?;
        }
        if let Some((initial, initial_events, initial_strategists)) = before
            && turn.catalog.len() > 1
        {
            fork = Some(ForkStart {
                game: initial,
                events: initial_events,
                goals: turn.catalog.clone(),
                chosen: turn.chosen,
                strategists: initial_strategists,
            });
        }
        pending = Some(turn);
    }
    if !is_game_over(&game.state) {
        return Err("comparison exceeded its game turn guard".into());
    }
    let (_, _, elimination) = result_of(game, 1);
    let terminal = events.outcome(game, elimination);
    if let Some(prev) = pending {
        prev.write(game, seed, sink, None)?;
    }
    if let (Some(fork), Player::Graph(client)) = (fork, &players[0]) {
        write_fork(fork, seed, client, sink)?;
    }
    for pov in [1, 2] {
        let (result, score, _) = result_of(game, pov);
        sink.write_json({
            json!({"schema":SCHEMA,"type":"result","id":format!("{seed}:{pov}"),
                "seed":seed,"seat":pov,"result":result,"score_result":score,"terminal":terminal,
                    "max_turns":game.state.settings.max_turns,
                "tribes": [game.state.tribes[&1].tribe_type, game.state.tribes[&2].tribe_type]})
        })?;
    }
    Ok(terminal)
}

#[cfg(all(feature = "metal-eval", target_os = "macos"))]
pub(super) fn mirror(args: &Args, client: &Planner<'_>) -> Result<(), String> {
    let started = Instant::now();
    let output = graph_output(args)?;
    let entries = seeds(args)?;
    pool(args)?.install(|| {
        entries.par_iter().try_for_each(|entry| {
            let mut game = seed_game(*entry, args.max_turns);
            file_game(output, entry.seed, |sink| {
                play_game(
                    &mut game,
                    entry.seed,
                    [Player::Graph(client), Player::Graph(client)],
                    sink,
                )
                .map(|_| ())
            })
            .map_err(|err| format!("seed {}: {err}", entry.seed))
        })
    })?;
    println!(
        "{}",
        json!({"games":entries.len(),"goal_executor":"strategist","seconds":started.elapsed().as_secs_f64()})
    );
    Ok(())
}
