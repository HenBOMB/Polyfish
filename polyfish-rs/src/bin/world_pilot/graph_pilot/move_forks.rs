use super::*;
use flate2::read::GzDecoder;
use polyfish::types::StructureType;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader};

const MOVE_SCHEMA: &str = "polyfish-move-forks-v1";
const ALTERNATIVES: usize = 4;

#[derive(Deserialize)]
pub(super) struct SavedTurn {
    pub(super) seed: i64,
    pub(super) seat: i32,
    pub(super) root: i32,
    pub(super) chosen: usize,
    pub(super) catalog: Vec<Goal>,
    pub(super) commands: Vec<Action>,
    pub(super) turn: SavedFrames,
    root_policy: Option<FixedPolicy>,
}

pub(super) fn prefix_policy(
    groups: &BTreeMap<(i32, i32), Vec<SavedTurn>>,
) -> Result<FixedPolicy, String> {
    let mut policies = groups
        .values()
        .flatten()
        .map(|turn| turn.root_policy.unwrap_or_else(legacy_prefix));
    let first = policies.next().unwrap_or_else(legacy_prefix);
    if policies.any(|policy| policy != first) {
        return Err("saved fork panel mixes prefix policies".into());
    }
    Ok(first)
}

#[derive(Deserialize)]
pub(super) struct SavedFrames {
    pub(super) states: Vec<Frame>,
    pre_end: usize,
}

#[derive(Serialize)]
struct Alternative {
    code: [usize; 4],
    command: Action,
    after: Frame,
}

pub(super) fn read_panel(
    path: &Path,
    seed: i64,
) -> Result<BTreeMap<(i32, i32), Vec<SavedTurn>>, String> {
    let file = fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut groups = BTreeMap::<_, Vec<SavedTurn>>::new();
    for line in BufReader::new(GzDecoder::new(file)).lines() {
        let mut row: Value =
            serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        if row["schema"] != SCHEMA {
            return Err(format!("unsupported panel schema in {}", path.display()));
        }
        if row["type"] != "turn" {
            continue;
        }
        // Fog truth is unnecessary for checking or predicting the observed board.
        for state in row["turn"]["states"]
            .as_array_mut()
            .ok_or("missing frames")?
        {
            state
                .as_object_mut()
                .ok_or("invalid frame")?
                .remove("enemy");
        }
        let row: SavedTurn = serde_json::from_value(row).map_err(|e| e.to_string())?;
        if row.seed != seed
            || row.turn.states.len() != row.commands.len() + 1
            || row.turn.pre_end > row.commands.len()
        {
            return Err("saved move or seed metadata is inconsistent".into());
        }
        groups.entry((row.root, row.seat)).or_default().push(row);
    }
    for rows in groups.values_mut() {
        rows.sort_by_key(|row| row.chosen);
    }
    Ok(groups)
}

fn alternatives(
    game: &Game,
    encoder: &mut Encoder,
    factual: Option<&Action>,
    rng: &mut StdRng,
) -> Result<Vec<Alternative>, String> {
    let pov = game.current_player_id();
    let view = polyfish::research::observation(game, pov);
    let mut moves: Vec<_> = legal_in_view(game, &view)
        .into_iter()
        .filter(|mv| mv.move_type() != MoveType::EndTurn)
        .map(|mv| {
            let code = move_code(mv.as_ref(), 11);
            Ok((
                code,
                Action::from_move(mv.as_ref()).map_err(|e| e.to_string())?,
            ))
        })
        .collect::<Result<_, String>>()?;
    moves.shuffle(rng);
    if let Some(index) = moves
        .iter()
        .position(|(_, command)| Some(command) == factual)
    {
        moves.swap(0, index);
    }
    // Cover distinct action families first, then fill with distinct model action codes.
    let mut seen = HashSet::new();
    let mut selected = Vec::new();
    let mut rest = Vec::new();
    for (code, command) in moves {
        if seen.insert(code[0]) {
            selected.push((code, command));
        } else {
            rest.push((code, command));
        }
    }
    let mut codes = HashSet::new();
    selected
        .into_iter()
        .chain(rest)
        .filter(|(code, _)| codes.insert(*code))
        .take(ALTERNATIVES)
        .map(|(code, command)| {
            let mut branch = game.clone();
            drop(
                branch
                    .play(&command)
                    .map_err(|e| format!("{command:?}: {e}"))?,
            );
            Ok(Alternative {
                code,
                command,
                after: encoder.frame(&branch, pov, false)?,
            })
        })
        .collect()
}

fn sample_group(
    game: &Game,
    rows: &[SavedTurn],
    encoder: &mut Encoder,
    rng: &mut StdRng,
    sink: &TrajectorySink,
) -> Result<(usize, usize), String> {
    let first = &rows[0];
    // Replay the factual trace and an alternative with the greatest divergence in commands.
    let other = rows.iter().skip(1).max_by_key(|row| {
        row.commands
            .iter()
            .zip(&first.commands)
            .filter(|(a, b)| a != b)
            .count()
            + row.commands.len().abs_diff(first.commands.len())
    });
    let mut saved = Vec::new();
    let mut forks = 0;
    for row in std::iter::once(first).chain(other) {
        let mut branch = game.clone();
        for ply in 0..=row.turn.pre_end {
            let before = encoder.frame(&branch, row.seat, false)?;
            if before != row.turn.states[ply] {
                return Err(format!(
                    "observation parity failed at turn {} seat {} goal {} ply {ply}",
                    row.root, row.seat, row.chosen
                ));
            }
            if (ply == 0 || ply == row.turn.pre_end / 2 || ply == row.turn.pre_end)
                && !saved.contains(&before)
                && !is_game_over(&branch.state)
                && branch.current_player_id() == row.seat
            {
                let actions = alternatives(&branch, encoder, row.commands.get(ply), rng)?;
                forks += actions.len();
                sink.write(
                    &json!({ "schema": MOVE_SCHEMA, "seed": row.seed, "seat": row.seat,
                    "turn": row.root, "branch": row.chosen, "ply": ply, "before": &before,
                    "actions": actions }),
                )?;
                saved.push(before);
            }
            if ply != row.turn.pre_end {
                let command = &row.commands[ply];
                drop(branch.play(command).map_err(|e| {
                    format!(
                        "turn {} goal {} ply {ply} {command:?}: {e}",
                        row.root, row.chosen
                    )
                })?);
            }
        }
    }
    Ok((saved.len(), forks))
}

fn replay_panel(
    entry: SeedEntry,
    args: &Args,
    input: &Path,
    sink: &TrajectorySink,
) -> Result<(usize, usize), String> {
    let groups = read_panel(&input.join(format!("{}.jsonl.gz", entry.seed)), entry.seed)?;
    let policy = prefix_policy(&groups)?;
    let mut game = seed_game(entry, args.max_turns);
    let mut events = TerminalEvents::default();
    let mut encoder = Encoder::default();
    let mut rng = StdRng::seed_from_u64(entry.seed as u64);
    let mut counts = (0, 0);
    let mut strategists = std::array::from_fn(|_| Strategist::new());
    for ((turn, seat), rows) in groups {
        for _ in 0..80 {
            if (game.turn(), game.current_player_id()) == (turn, seat) || is_game_over(&game.state)
            {
                break;
            }
            fork_panel::fixed_turn(&mut game, &mut events, policy, &mut strategists)?;
        }
        if is_game_over(&game.state) || (game.turn(), game.current_player_id()) != (turn, seat) {
            return Err(format!(
                "saved turn {turn} seat {seat} could not be recovered"
            ));
        }
        let (boards, forks) = sample_group(&game, &rows, &mut encoder, &mut rng, sink)?;
        counts.0 += boards;
        counts.1 += forks;
    }
    Ok(counts)
}

fn fresh_panel(
    entry: SeedEntry,
    args: &Args,
    sink: &TrajectorySink,
) -> Result<(usize, usize), String> {
    let mut game = seed_game(entry, args.max_turns);
    let pov = 1 + entry.seed.rem_euclid(2) as i32;
    let mut events = TerminalEvents::default();
    let mut encoder = Encoder::default();
    let mut rng = StdRng::seed_from_u64(entry.seed as u64);
    let mut counts = (0, 0);
    let mut strategists = std::array::from_fn(|_| Strategist::new());
    let build_filter = args
        .graph_fork_build_structure
        .map(|code| StructureType::from_repr(code).ok_or("unknown fork-build structure"))
        .transpose()?;
    for _ in 0..80 {
        if is_game_over(&game.state) {
            return Ok(counts);
        }
        let turn = game.turn();
        if let Some(structure) = build_filter {
            let mut recorded = false;
            fork_panel::fixed_turn_observed(
                &mut game,
                &mut events,
                args.fixed_policy,
                &mut strategists,
                |game, view, moves, ply, _| {
                    if recorded || turn < args.graph_fork_min_turn {
                        return Ok(());
                    }
                    for mv in moves.iter().filter(|mv| mv.move_type() == MoveType::Build) {
                        let command = Action::from_move(mv.as_ref()).map_err(|e| e.to_string())?;
                        if !matches!(command, Action::Build { structure: kind, .. } if kind == structure)
                        {
                            continue;
                        }
                        let seat = game.current_player_id();
                        let before = encoder.observed_frame(game, &view.state, seat, false)?;
                        let actions = alternatives(game, &mut encoder, Some(&command), &mut rng)?;
                        if !actions.iter().any(|action| action.command == command) {
                            return Err("preferred build was missing from the exact forks".into());
                        }
                        counts.0 += 1;
                        counts.1 += actions.len();
                        sink.write(&json!({
                            "schema": MOVE_SCHEMA, "seed": entry.seed, "seat": seat, "turn": turn,
                            "branch": 0, "ply": ply, "before": before, "actions": actions,
                            "root_policy": args.fixed_policy,
                        }))?;
                        recorded = true;
                        break;
                    }
                    Ok(())
                },
            )?;
            continue;
        }
        if game.current_player_id() == pov && turn >= args.graph_fork_min_turn && turn % 2 == 0 {
            let mut branch = game.clone();
            let mut strategist = strategists[(pov - 1) as usize].fork();
            for ply in 0..2 {
                let view = polyfish::research::observation(&branch, pov);
                let moves = legal_in_view(&branch, &view);
                let factual =
                    fork_panel::fixed_index(args.fixed_policy, &mut strategist, &view, &moves)
                        .map(|index| moves[index].as_ref());
                let command = factual
                    .map(Action::from_move)
                    .transpose()
                    .map_err(|e| e.to_string())?;
                let before = encoder.observed_frame(&branch, &view.state, pov, false)?;
                let actions = alternatives(&branch, &mut encoder, command.as_ref(), &mut rng)?;
                counts.0 += 1;
                counts.1 += actions.len();
                sink.write(
                    &json!({ "schema": MOVE_SCHEMA, "seed": entry.seed, "seat": pov,
                    "turn": turn, "branch": 0, "ply": ply, "before": before, "actions": actions,
                    "root_policy": args.fixed_policy }),
                )?;
                if ply == 0
                    && let Some(command) = command
                {
                    drop(branch.play(&command).map_err(|e| e.to_string())?);
                    if is_game_over(&branch.state) || branch.current_player_id() != pov {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        fork_panel::fixed_turn(&mut game, &mut events, args.fixed_policy, &mut strategists)?;
    }
    Err("new fork panel exceeded its turn guard".into())
}

pub(in crate::graph_pilot) fn run(args: &Args) -> Result<(), String> {
    let input = args.replay_input.as_deref();
    if input.is_none() && !args.graph_fresh_forks {
        return Err("move forks need --replay-input or --graph-fresh-forks".into());
    }
    let output = graph_output(args)?;
    let entries = seeds(args)?;
    let start = Instant::now();
    let totals = pool(args)?.install(|| {
        entries
            .par_iter()
            .map(|&entry| {
                let mut counts = (0, 0);
                file_game(output, entry.seed, |sink| {
                    counts = match input {
                        Some(input) => replay_panel(entry, args, input, sink)?,
                        None => fresh_panel(entry, args, sink)?,
                    };
                    Ok(())
                })
                .map_err(|error| format!("move fork seed {}: {error}", entry.seed))?;
                Ok::<_, String>(counts)
            })
            .try_reduce(|| (0, 0), |a, b| Ok((a.0 + b.0, a.1 + b.1)))
    })?;
    println!(
        "{}",
        json!({"maps":entries.len(), "boards":totals.0,
        "actions":totals.1, "seconds":start.elapsed().as_secs_f64()})
    );
    Ok(())
}
