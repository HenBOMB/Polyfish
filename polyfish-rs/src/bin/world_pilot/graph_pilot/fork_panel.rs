use super::*;

use polyfish::ai::scoring::score_move;
use polyfish::ai::strategist::{MacroGoal, OrderKind};
use polyfish::functions::calculate_combat_preview;
use polyfish::{TurnRotation, types::AbilityType};

const DIRECTED_PLIES: usize = 12;

fn tile_distance(a: i32, b: i32) -> i32 {
    (a % 11 - b % 11).abs().max((a / 11 - b / 11).abs())
}

pub(super) fn preview(view: &Game, mv: &dyn Move) -> Option<Game> {
    let action = Action::from_move(mv).ok()?;
    let mut projected = view.clone();
    // Use the actor's observation for previews, including reserve checks.
    drop(projected.simulate(&action, TurnRotation::SamePlayer).ok()?);
    Some(projected)
}

fn owns_unit_on(game: &Game, pov: i32, tile: i32) -> bool {
    game.state.tribes[&pov]
        .units
        .iter()
        .any(|unit| unit.coords.idx == tile)
}

fn goal_bonus(view: &Game, goal: &Goal, mv: &dyn Move, occupied: bool, threatened: bool) -> f32 {
    if goal.kind == 2 {
        return 0.0;
    }
    let source = mv.source_idx().ok().map(|tile| tile as i32);
    let target = mv.target_idx().ok().map(|tile| tile as i32);
    let exact = Some(goal.tile);
    if mv.move_type() == MoveType::Capture && source == exact {
        return 220.0;
    }
    if mv.move_type() == MoveType::Step
        && let (Some(src), Some(dest)) = (source, target)
    {
        if dest == goal.tile {
            return 210.0;
        }
        let remaining = tile_distance(dest, goal.tile);
        let progress = tile_distance(src, goal.tile) - remaining;
        if goal.kind == 0 && !occupied && progress > 0 {
            return 135.0 + 5.0 * progress as f32 - 10.0 * remaining as f32;
        }
        if goal.kind == 1 && threatened && progress > 0 && remaining <= 2 {
            return 22.0 + 5.0 * progress as f32;
        }
    }
    if goal.kind == 1 && source == exact {
        if mv.move_type() == MoveType::Summon && threatened {
            return 165.0;
        }
        if mv.ability_type().ok() == Some(AbilityType::Recover) {
            return 45.0;
        }
    }
    if mv.move_type() == MoveType::Attack
        && let (Some(src), Some(dest)) = (source, target)
        && (dest == goal.tile || (goal.kind == 1 && tile_distance(dest, goal.tile) <= 2))
        && let Some(combat) = calculate_combat_preview(&view.state, src, dest)
        && (!combat.attacker_dies || combat.defender_dies)
    {
        return if dest == goal.tile {
            180.0
        } else if combat.defender_dies {
            65.0
        } else {
            28.0
        };
    }
    0.0
}

pub(super) fn directed_index(
    view: &Game,
    goal: &Goal,
    moves: &[Box<dyn Move>],
    ply: usize,
) -> Option<usize> {
    let pass = moves
        .iter()
        .position(|mv| mv.move_type() == MoveType::EndTurn);
    if ply >= DIRECTED_PLIES
        && let Some(pass) = pass
    {
        return Some(pass);
    }
    let pov = view.current_player_id();
    let occupied = goal.kind != 2 && owns_unit_on(view, pov, goal.tile);
    let threatened = goal.kind == 1
        && view.state.tribes.get(&(3 - pov)).is_some_and(|enemy| {
            enemy
                .units
                .iter()
                .any(|unit| tile_distance(unit.coords.idx, goal.tile) <= 3)
        });
    let mut candidates: Vec<_> = moves
        .iter()
        .enumerate()
        .filter(|(_, mv)| mv.move_type() != MoveType::EndTurn)
        .map(|(i, mv)| {
            (
                i,
                score_move(view, mv.as_ref())
                    + goal_bonus(view, goal, mv.as_ref(), occupied, threatened),
            )
        })
        .collect();
    candidates.sort_unstable_by(|(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
    let floor = goal.reserve.min(view.state.tribes[&pov].stars);
    candidates
        .into_iter()
        .find_map(|(i, score)| {
            let mv = moves[i].as_ref();
            if score < -1.0 && pass.is_some() {
                return None;
            }
            if goal.kind == 2
                && !matches!(
                    mv.move_type(),
                    MoveType::Step | MoveType::Attack | MoveType::Capture
                )
            {
                let projected = preview(view, mv)?;
                if projected.state.tribes[&pov].stars < floor {
                    return None;
                }
            }
            if occupied && mv.source_idx().ok() == Some(goal.tile as usize) {
                if mv.move_type() == MoveType::Step {
                    return None;
                }
                if matches!(mv.move_type(), MoveType::Attack | MoveType::Ability)
                    && !owns_unit_on(&preview(view, mv)?, pov, goal.tile)
                {
                    return None;
                }
            }
            Some(i)
        })
        .or(pass)
}

pub(super) fn strategist_index(
    strategist: &mut Strategist,
    view: &Game,
    goal: &Goal,
    moves: &[Box<dyn Move>],
) -> Option<usize> {
    let order = match goal.kind {
        0 => OrderKind::Reach,
        1 => OrderKind::Defend,
        2 => {
            let pov = view.current_player_id();
            let floor = goal.reserve.min(view.state.tribes[&pov].stars);
            // Preserve the indices in the collector's recorded legal-action list.
            let indices: Vec<_> = moves
                .iter()
                .enumerate()
                .filter_map(|(index, mv)| {
                    (matches!(
                        mv.move_type(),
                        MoveType::EndTurn | MoveType::Step | MoveType::Attack | MoveType::Capture
                    ) || preview(view, mv.as_ref())
                        .is_some_and(|next| next.state.tribes[&pov].stars >= floor))
                    .then_some(index)
                })
                .collect();
            let allowed: Vec<_> = indices
                .iter()
                .map(|&i| dyn_clone::clone_box(moves[i].as_ref()))
                .collect();
            return strategist.choose(view, &allowed).map(|i| indices[i]);
        }
        _ => return None,
    };
    strategist.choose_with_goal(
        view,
        moves,
        Some(&MacroGoal {
            orders: vec![(order, goal.tile)],
            ..MacroGoal::default()
        }),
    )
}

pub(super) fn fixed_index(
    policy: FixedPolicy,
    strategist: &mut Strategist,
    view: &Game,
    moves: &[Box<dyn Move>],
) -> Option<usize> {
    match policy {
        FixedPolicy::Strategist => strategist.choose(view, moves),
        FixedPolicy::Greedy => greedy_index(view, moves),
    }
}

pub(super) fn fixed_turn(
    game: &mut Game,
    events: &mut TerminalEvents,
    policy: FixedPolicy,
    strategists: &mut [Strategist; 2],
) -> Result<(), String> {
    fixed_turn_observed(game, events, policy, strategists, |_, _, _, _, _| Ok(()))
}

pub(super) fn fixed_turn_observed(
    game: &mut Game,
    events: &mut TerminalEvents,
    policy: FixedPolicy,
    strategists: &mut [Strategist; 2],
    mut observe: impl FnMut(&Game, &Game, &[Box<dyn Move>], usize, usize) -> Result<(), String>,
) -> Result<(), String> {
    let pov = game.current_player_id();
    let strategist = &mut strategists[(pov - 1) as usize];
    for ply in 0..MAX_PLIES {
        let view = polyfish::research::observation(game, pov);
        let moves = legal_in_view(game, &view);
        let idx = if ply + 1 == MAX_PLIES {
            moves
                .iter()
                .position(|mv| mv.move_type() == MoveType::EndTurn)
        } else {
            fixed_index(policy, strategist, &view, &moves)
        }
        .ok_or("fixed policy has no legal action")?;
        observe(game, &view, &moves, ply, idx)?;
        events.apply(game, moves[idx].as_ref())?;
        if is_game_over(&game.state) || game.current_player_id() != pov {
            return Ok(());
        }
    }
    Err("fixed policy exceeded its move guard".into())
}

fn write_forks(
    game: &Game,
    events: &TerminalEvents,
    encoder: &mut Encoder,
    args: &Args,
    sink: &TrajectorySink,
    seed: i64,
    goals: &[Goal],
    prefix_policy: FixedPolicy,
    strategists: &[Strategist; 2],
) -> Result<(), String> {
    let pov = game.current_player_id();
    let id = format!("{seed}:{pov}:{}", game.turn());
    for chosen in 0..goals.len() {
        let mut branch = game.clone();
        let mut branch_events = events.clone();
        let mut bots = strategists.each_ref().map(Strategist::fork);
        let mut own = played_turn(
            &mut branch,
            &mut branch_events,
            &mut Player::ForcedGoal(goals),
            encoder,
            args,
            true,
            Some(chosen),
            None,
            &mut bots[(pov - 1) as usize],
        )?;
        own.root_policy = Some(prefix_policy);
        own.continuation_policy = Some(args.fixed_policy);
        if !is_game_over(&branch.state) {
            fixed_turn(
                &mut branch,
                &mut branch_events,
                args.fixed_policy,
                &mut bots,
            )?;
        }
        let reply = branch.clone();
        for _ in 0..80 {
            if is_game_over(&branch.state) {
                break;
            }
            fixed_turn(
                &mut branch,
                &mut branch_events,
                args.fixed_policy,
                &mut bots,
            )?;
        }
        if !is_game_over(&branch.state) {
            return Err("exact fork continuation did not reach a terminal board".into());
        }
        let (result, score, eliminated) = result_of(&branch, pov);
        own.write_for(
            &reply,
            encoder,
            seed,
            sink,
            (chosen != 0).then_some(result),
            false,
            &id,
        )?;
        if chosen == 0 {
            sink.write(
                &json!({"schema": SCHEMA, "type": "result", "id": id, "seed": seed,
                "seat": pov, "result": result, "score_result": score,
                "terminal": branch_events.outcome(&branch, eliminated)}),
            )?;
        }
    }
    Ok(())
}

fn panel_game(entry: SeedEntry, args: &Args, sink: &TrajectorySink) -> Result<(), String> {
    let mut game = seed_game(entry, args.max_turns);
    let mut events = TerminalEvents::default();
    let mut encoder = Encoder::new(false);
    let mut strategists = std::array::from_fn(|_| Strategist::new());
    let pov = 1 + entry.seed.rem_euclid(2) as i32;
    let mut saved = args
        .replay_input
        .as_ref()
        .map(|path| {
            move_forks::read_panel(&path.join(format!("{}.jsonl.gz", entry.seed)), entry.seed)
        })
        .transpose()?;
    let prefix_policy = match saved.as_ref() {
        Some(roots) => move_forks::prefix_policy(roots)?,
        None => args.fixed_policy,
    };
    for _ in 0..80 {
        let turn = game.turn();
        if let Some(roots) = saved.as_mut() {
            if roots.is_empty() {
                return Ok(());
            }
            if is_game_over(&game.state) {
                return Err("game ended before reaching all saved fork roots".into());
            }
            let seat = game.current_player_id();
            if let Some(rows) = roots.remove(&(turn, seat)) {
                let frame = encoder.frame(&game, seat, false)?;
                let goals = &rows[0].catalog;
                if goals.len() != rows.len()
                    || rows.iter().enumerate().any(|(i, row)| {
                        row.chosen != i
                            || row.catalog != *goals
                            || row.turn.states.first() != Some(&frame)
                    })
                {
                    return Err(format!(
                        "saved fork root or catalog mismatch at turn {turn} seat {seat}"
                    ));
                }
                write_forks(
                    &game,
                    &events,
                    &mut encoder,
                    args,
                    sink,
                    entry.seed,
                    goals,
                    prefix_policy,
                    &strategists,
                )?;
            }
        } else {
            if is_game_over(&game.state) || turn > args.graph_fork_min_turn + 12 {
                return Ok(());
            }
            if game.current_player_id() == pov
                && turn >= args.graph_fork_min_turn
                && (turn - args.graph_fork_min_turn) % 4 == 0
            {
                let goals = catalog(&polyfish::research::observation(&game, pov).state, pov);
                if goals.len() >= 2 {
                    write_forks(
                        &game,
                        &events,
                        &mut encoder,
                        args,
                        sink,
                        entry.seed,
                        &goals,
                        prefix_policy,
                        &strategists,
                    )?;
                }
            }
        }
        fixed_turn(&mut game, &mut events, prefix_policy, &mut strategists)?;
    }
    Err("fork panel exceeded its turn guard".into())
}

pub(crate) fn run(args: &Args) -> Result<(), String> {
    let output = graph_output(args)?;
    if let Some(source) = args.replay_input.as_ref()
        && source.canonicalize().map_err(|err| err.to_string())?
            == output.canonicalize().map_err(|err| err.to_string())?
    {
        return Err("saved fork panel must differ from the output directory".into());
    }
    let entries = seeds(args)?;
    let start = Instant::now();
    pool(args)?.install(|| {
        entries.par_iter().try_for_each(|&entry| {
            file_game(output, entry.seed, |sink| panel_game(entry, args, sink))
                .map_err(|error| format!("fork panel seed {}: {error}", entry.seed))
        })
    })?;
    println!(
        "{}",
        json!({"maps": entries.len(), "seconds": start.elapsed().as_secs_f64()})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn start() -> Game {
        seed_game(
            SeedEntry {
                seed: 90461026,
                tribes: None,
            },
            30,
        )
    }

    #[test]
    fn banking_allows_free_actions_at_the_reserve() {
        let mut game = start();
        let pov = game.current_player_id();
        let goal = Goal {
            kind: 2,
            tile: -1,
            reserve: game.state.tribes[&pov].stars,
        };
        let mut played = false;
        for ply in 0..=DIRECTED_PLIES {
            let view = polyfish::research::observation(&game, pov);
            let moves = legal_in_view(&game, &view);
            let selected = &moves[directed_index(&view, &goal, &moves, ply).unwrap()];
            if selected.move_type() == MoveType::EndTurn {
                assert!(played);
                return;
            }
            let action = Action::from_move(selected.as_ref()).unwrap();
            drop(game.play(&action).unwrap());
            assert!(game.state.tribes[&pov].stars >= goal.reserve);
            played = true;
        }
        panic!("bank fixture failed to finish the turn");
    }

    #[test]
    fn reach_prefers_direct_legal_step_and_holds_the_tile() {
        let mut game = start();
        let pov = game.current_player_id();
        let view = polyfish::research::observation(&game, pov);
        let moves = legal_in_view(&game, &view);
        let step = moves
            .iter()
            .find(|mv| mv.move_type() == MoveType::Step)
            .unwrap();
        let tile = step.target_idx().unwrap();
        let goal = Goal {
            kind: 0,
            tile: tile as i32,
            reserve: 0,
        };
        let picked = &moves[directed_index(&view, &goal, &moves, 0).unwrap()];
        assert_eq!(picked.move_type(), MoveType::Step);
        assert_eq!(picked.target_idx(), Ok(tile));
        drop(
            game.play(&Action::from_move(picked.as_ref()).unwrap())
                .unwrap(),
        );
        let view = polyfish::research::observation(&game, pov);
        let moves = legal_in_view(&game, &view);
        let picked = &moves[directed_index(&view, &goal, &moves, 1).unwrap()];
        assert!(picked.move_type() != MoveType::Step || picked.source_idx() != Ok(tile));
    }

    #[test]
    fn strategist_reaches_and_holds_an_empty_visible_waypoint() {
        let mut game = start();
        let pov = game.current_player_id();
        let view = polyfish::research::observation(&game, pov);
        let goal = legal_in_view(&game, &view)
            .iter()
            .filter(|mv| mv.move_type() == MoveType::Step)
            .filter_map(|mv| mv.target_idx().ok())
            .find(|&tile| {
                polyfish::functions::get_structure_type_at(&view.state, tile as i32).is_none()
            })
            .map(|tile| Goal {
                kind: 0,
                tile: tile as i32,
                reserve: 0,
            })
            .expect("visible legal waypoint");
        let mut strategist = Strategist::new();
        let mut occupied = false;
        for _ in 0..MAX_PLIES {
            let view = polyfish::research::observation(&game, pov);
            let moves = legal_in_view(&game, &view);
            let mv = &moves[strategist_index(&mut strategist, &view, &goal, &moves).unwrap()];
            if mv.move_type() == MoveType::EndTurn {
                assert!(occupied);
                return;
            }
            drop(commit(&mut game, mv.as_ref()).unwrap());
            let now = owns_unit_on(&game, pov, goal.tile);
            assert!(
                !occupied || now,
                "Strategist abandoned the reached waypoint"
            );
            occupied = now;
        }
        panic!("waypoint fixture failed to finish the turn");
    }

    #[test]
    fn strategist_banks_the_reserve_across_a_full_turn() {
        let mut game = start();
        let pov = game.current_player_id();
        let goal = Goal {
            kind: 2,
            tile: -1,
            reserve: game.state.tribes[&pov].stars,
        };
        let mut strategist = Strategist::new();
        for ply in 0..MAX_PLIES {
            let view = polyfish::research::observation(&game, pov);
            let moves = legal_in_view(&game, &view);
            let mv = &moves[strategist_index(&mut strategist, &view, &goal, &moves).unwrap()];
            if mv.move_type() == MoveType::EndTurn {
                assert!(ply > 0, "the fixture has a free action worth taking");
                return;
            }
            drop(commit(&mut game, mv.as_ref()).unwrap());
            assert!(game.state.tribes[&pov].stars >= goal.reserve);
        }
        panic!("bank fixture failed to finish the turn");
    }
}
