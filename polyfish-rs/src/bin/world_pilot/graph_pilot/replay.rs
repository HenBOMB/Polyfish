use super::comparison::{Player, play_game};
use super::*;
use polyfish::replay::load_replay;

pub(super) fn strategist_replay(args: &Args) -> Result<(), String> {
    let output = graph_output(args)?;
    let entries = seeds(args)?;
    pool(args)?.install(|| {
        entries.par_iter().try_for_each(|&entry| {
            collect_strategist_replay(output, entry, args.max_turns)
                .map_err(|error| format!("seed {}: {error}", entry.seed))
        })
    })?;
    println!(
        "{}",
        json!({"games": entries.len(), "policy": "strategist"})
    );
    Ok(())
}

fn collect_strategist_replay(
    output: &Path,
    entry: SeedEntry,
    max_turns: i32,
) -> Result<(), String> {
    use polyfish::replay::{
        ReplayMetadata, ReplayPlayerMetadata, ReplayRecorder, ReplayResult, ReplaySource,
        save_replay,
    };

    let path = output.join(format!("{}.replay.json", entry.seed));
    let staging = output.join(format!("{}.staging", entry.seed));
    if path.exists() {
        return Err(format!("replay already exists at {}", path.display()));
    }
    let mut game = seed_game(entry, max_turns);
    let mut strategists = [Strategist::new(), Strategist::new()];
    let mut recorder = ReplayRecorder::new(
        game.state.clone(),
        ReplayMetadata {
            source: ReplaySource::PolyfishSelfPlay,
            game_id: None,
            created_at: None,
            map_width: 11,
            map_height: 11,
            mapgen_profile: game.state.settings.mapgen_profile,
            max_turns,
            game_mode: game.state.settings.mode,
            players: game
                .state
                .tribes
                .values()
                .map(|tribe| ReplayPlayerMetadata {
                    player_id: tribe.id,
                    tribe: tribe.tribe_type,
                    name: None,
                })
                .collect(),
            source_diagnostics: Some(json!({"seed": entry.seed, "policy": "strategist"})),
        },
    );
    for _ in 0..80 {
        if is_game_over(&game.state) {
            break;
        }
        let pov = game.current_player_id();
        let turn = game.turn();
        for ply in 0..MAX_PLIES {
            let view = polyfish::research::observation(&game, pov);
            let moves = legal_in_view(&game, &view);
            let picked = if ply + 1 == MAX_PLIES {
                moves
                    .iter()
                    .position(|mv| mv.move_type() == MoveType::EndTurn)
            } else {
                strategists[(pov - 1) as usize].choose(&view, &moves)
            }
            .ok_or("strategist replay policy has no legal action")?;
            let action = Action::from_move(moves[picked].as_ref()).map_err(|e| e.to_string())?;
            let _undo = game.play(&action).map_err(|e| e.to_string())?;
            recorder
                .record_command(turn, pov, action)
                .map_err(|e| e.to_string())?;
            if is_game_over(&game.state) || game.current_player_id() != pov {
                break;
            }
        }
        if !is_game_over(&game.state) && game.current_player_id() == pov {
            return Err("strategist replay exceeded the move guard".into());
        }
    }
    if !is_game_over(&game.state) {
        return Err("strategist replay exceeded the turn guard".into());
    }
    let (result, _, elimination) = result_of(&game, 1);
    let winner_player_id = if result > 0.0 {
        Some(1)
    } else if result < 0.0 {
        Some(2)
    } else {
        None
    };
    let replay = recorder.finish(Some(ReplayResult {
        winner_player_id,
        draw: winner_player_id.is_none(),
        scores: game
            .state
            .tribes
            .values()
            .map(|tribe| (tribe.id, tribe.score))
            .collect(),
        reason: Some(crate::terminal::replay_ending(&game, elimination).into()),
    }));
    save_replay(&replay, &staging).map_err(|e| e.to_string())?;
    fs::rename(staging, path).map_err(|e| e.to_string())
}

pub(super) fn replay(args: &Args) -> Result<(), String> {
    let input = args
        .replay_input
        .as_ref()
        .ok_or("graph replay needs --replay-input")?;
    let output = graph_output(args)?;
    let mut files = if input.is_file() {
        vec![input.clone()]
    } else {
        let mut paths = Vec::new();
        for entry in fs::read_dir(input).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_file() && path.to_string_lossy().ends_with(".replay.json") {
                paths.push(path);
            }
        }
        paths
    };
    if files.is_empty() {
        return Err("no canonical .replay.json games found".into());
    }
    files.sort();
    let mut seeds = std::collections::HashSet::new();
    let mut jobs = Vec::new();
    for path in &files {
        let replay = load_replay(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let seed = replay.initial_state.initial_seed;
        if !seeds.insert(seed) {
            return Err(format!("duplicate replay seed {seed}"));
        }
        jobs.push((seed, path));
    }
    pool(args)?.install(|| {
        jobs.par_iter().try_for_each(|&(seed, path)| {
            let replay = load_replay(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut game =
                polyfish::replay::ReplayExecutor::initialize(&replay).map_err(|e| e.to_string())?;
            if game.map_size() != 11
                || game.state.tribes.len() != 2
                || !game.state.settings._fow
                || !matches!(
                    game.state.settings.mode,
                    ModeType::Domination | ModeType::Might
                )
            {
                return Err(format!(
                    "seed {seed}: expected a fogged 11×11 two-player Domination or Might replay"
                ));
            }
            let [mut left, mut right] = [VecDeque::new(), VecDeque::new()];
            for turn in replay.turns {
                let tape = match turn.player_id {
                    1 => &mut left,
                    2 => &mut right,
                    _ => return Err("invalid replay seat".into()),
                };
                tape.extend(
                    turn.commands
                        .into_iter()
                        .map(|action| (turn.turn_number, turn.player_id, action)),
                );
            }
            file_game(output, seed, |sink| {
                let terminal = play_game(
                    &mut game,
                    seed,
                    [Player::Replay(&mut left), Player::Replay(&mut right)],
                    sink,
                )?;
                if !left.is_empty() || !right.is_empty() {
                    return Err(format!("seed {seed}: unconsumed replay commands"));
                }
                if let Some(expected) = replay.result {
                    let first = result_of(&game, 1).0;
                    let winner = if first > 0.0 {
                        Some(1)
                    } else if first < 0.0 {
                        Some(2)
                    } else {
                        None
                    };
                    if winner != expected.winner_player_id
                        || (first == 0.0) != expected.draw
                        || terminal.sides.iter().any(|side| {
                            expected
                                .scores
                                .get(&side.player)
                                .is_some_and(|score| *score != side.score)
                        })
                    {
                        return Err(format!("seed {seed}: terminal result differs from replay"));
                    }
                }
                Ok(())
            })
        })
    })?;
    println!("{}", json!({"games": files.len(), "replay_parity": true}));
    Ok(())
}
