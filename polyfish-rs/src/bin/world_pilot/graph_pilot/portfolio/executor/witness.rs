use super::*;
use catalog::Code;
use polyfish::functions::is_tile_explored;

const EXPLORE: u8 = 2;

#[derive(Clone, Serialize)]
struct Witness {
    method: &'static str,
    moves: Vec<Code>,
    completed: Vec<bool>,
    terminal: bool,
    win: bool,
    served: usize,
    revealed: Vec<i32>,
    direct_revealed: Vec<i32>,
}

#[derive(Serialize)]
struct Miss {
    slot: usize,
    order: Order,
    root_legal: bool,
    root_ready: bool,
    same_source_slots: Vec<usize>,
    footprint: Vec<i32>,
    actual_reveal: bool,
    any: Option<Witness>,
    preserve: Option<Witness>,
    joint: Option<Witness>,
    win: Option<Witness>,
    preserve_win: Option<Witness>,
    joint_win: Option<Witness>,
}

impl Miss {
    fn record(&mut self, path: Witness, required: &[bool]) {
        if !path.completed[self.slot] {
            return;
        }
        let preserves = required
            .iter()
            .zip(&path.completed)
            .all(|(&keep, &met)| !keep || met);
        let all = path.completed.iter().all(|&met| met);
        self.any.get_or_insert_with(|| path.clone());
        if preserves {
            self.preserve.get_or_insert_with(|| path.clone());
        }
        if all {
            self.joint.get_or_insert_with(|| path.clone());
        }
        if path.win {
            self.win.get_or_insert_with(|| path.clone());
            if preserves {
                self.preserve_win.get_or_insert_with(|| path.clone());
            }
            if all {
                self.joint_win.get_or_insert(path);
            }
        }
    }

    fn revealed(&self, board: &Board, pov: i32) -> Vec<i32> {
        self.footprint
            .iter()
            .copied()
            .filter(|&tile| is_tile_explored(&board.game.state, tile, pov))
            .collect()
    }
}

fn unique_move(b: &Board, action: Code) -> Result<Option<usize>, String> {
    let legal = &b.decision.as_ref().unwrap().legal;
    let mut ids = legal
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (move_code(m.as_ref(), 11) == action).then_some(i));
    let first = ids.next();
    if ids.next().is_some() {
        return Err(format!("ambiguous witness move {action:?}"));
    }
    Ok(first)
}

fn direct(b: &Board, goal: Order) -> Option<usize> {
    b.decision
        .as_ref()
        .unwrap()
        .legal
        .iter()
        .position(|m| orders::served(goal, m.as_ref()))
}

fn ending(b: &Board) -> Result<usize, String> {
    let moves = &b.decision.as_ref().unwrap().legal;
    if let Some(i) = moves
        .iter()
        .position(|m| m.move_type() == MoveType::EndTurn)
    {
        return Ok(i);
    }
    // City level-ups can force a reward before a player can end the turn.
    if !moves.is_empty() && moves.iter().all(|m| m.move_type() == MoveType::Reward) {
        return Ok(0);
    }
    Err(format!(
        "no legal EndTurn or forced reward in witness {} {}, {} choices",
        b.seed,
        b.game.turn(),
        moves.len()
    ))
}

fn grade(b: &Board) -> Result<Vec<bool>, String> {
    let row = b
        .turn_details
        .as_ref()
        .and_then(|rows| rows.last())
        .ok_or("witness did not reach a graded turn boundary")?;
    serde_json::from_value(row["completed"].clone()).map_err(|e| e.to_string())
}

// Each order needs at least one tile still hidden when it acts. Place a uniquely
// contributing order last, then repeat. Actual movement and reveals still need replay.
fn schedule(footprints: &[Vec<i32>], mut slots: Vec<usize>) -> Vec<usize> {
    let mut last = vec![];
    while !slots.is_empty() {
        let Some(i) = slots.iter().position(|&i| {
            footprints[i].iter().any(|tile| {
                slots
                    .iter()
                    .all(|&j| i == j || !footprints[j].contains(tile))
            })
        }) else {
            break;
        };
        last.push(slots.remove(i));
    }
    slots.extend(last.into_iter().rev());
    slots
}

fn replay_actual(
    board: &Board,
    actual: &[Code],
    completed: &[bool],
    misses: &mut [Miss],
) -> Result<(), String> {
    let mut branch = downstream::fork(board);
    let pov = branch.game.current_player_id();
    for (ply, &action) in actual.iter().enumerate() {
        if branch.portfolio.is_none() {
            return Err("witness received moves after turn boundary".into());
        }
        prepare(&mut branch)?;
        let id = unique_move(&branch, action)?.ok_or("missing factual action in witness")?;
        if action[0] == 10 && ply + 1 != actual.len() {
            return Err("factual EndTurn before final action".into());
        }
        if action[0] == 10 {
            for miss in &mut *misses {
                miss.actual_reveal = !miss.revealed(&branch, pov).is_empty();
            }
        }
        commit(&mut branch, id)?;
    }
    if branch.portfolio.is_some() || grade(&branch)? != completed {
        return Err("witness factual replay diverged from turn grade".into());
    }
    if actual.last().is_some_and(|c| c[0] != 10) {
        for miss in misses {
            miss.actual_reveal = !miss.revealed(&branch, pov).is_empty();
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Finish {
    Stop,
    Replay,
    Teacher,
}

fn attempt(
    board: &Board,
    miss: &mut Miss,
    prefix: &[usize],
    rest: &[Code],
    finish: Finish,
    method: &'static str,
    required: &[bool],
) -> Result<(), String> {
    let mut branch = downstream::fork(board);
    let pov = branch.game.current_player_id();
    let mut moves = Vec::new();
    let mut served = None;
    let mut direct_revealed = Vec::new();
    let mut revealed = Vec::new();
    let mut replay = rest.iter().copied().filter(|c| c[0] != 10);
    while branch.portfolio.is_some() {
        prepare(&mut branch)?;
        let p = branch.portfolio.as_ref().unwrap();
        let choice = if let Some(&slot) = prefix.get(moves.len()) {
            let Some(i) = direct(&branch, p.orders[slot]) else {
                return Ok(());
            };
            if !orders::ready(
                p.orders[slot],
                &branch.game,
                branch.decision.as_ref().unwrap().legal[i].as_ref(),
            ) {
                return Ok(());
            }
            i
        } else {
            match finish {
                Finish::Stop => ending(&branch)?,
                Finish::Teacher => {
                    let view = observation(&branch.game, pov);
                    expert(&mut branch, &view)?
                }
                Finish::Replay => {
                    let mut next = None;
                    for code in replay.by_ref() {
                        if let Some(index) = unique_move(&branch, code)? {
                            next = Some(index);
                            break;
                        }
                    }
                    match next {
                        Some(id) => id,
                        None => ending(&branch)?,
                    }
                }
            }
        };
        let mv = branch.decision.as_ref().unwrap().legal[choice].as_ref();
        let code = move_code(mv, 11);
        unique_move(&branch, code)?;
        let fulfills = served.is_none() && orders::ready(miss.order, &branch.game, mv);
        let before = fulfills.then(|| miss.revealed(&branch, pov));
        if mv.move_type() == MoveType::EndTurn {
            revealed = miss.revealed(&branch, pov);
        }
        commit(&mut branch, choice)?;
        if let Some(before) = before {
            served = Some(moves.len());
            direct_revealed = miss.revealed(&branch, pov);
            direct_revealed.retain(|tile| !before.contains(tile));
        }
        moves.push(code);
    }
    let Some(served) = served else { return Ok(()) };
    if moves.last().unwrap()[0] != 10 {
        if !is_game_over(&branch.game.state) {
            return Err("witness ended before EndTurn".into());
        }
        revealed = miss.revealed(&branch, pov);
    }
    let terminal = is_game_over(&branch.game.state);
    let path = Witness {
        method,
        moves,
        completed: grade(&branch)?,
        terminal,
        win: terminal && result_of(&branch.game, pov).0 == 1.,
        served,
        revealed,
        direct_revealed,
    };
    miss.record(path, required);
    Ok(())
}

pub(super) fn audit(board: &Board, actual: &[Code], completed: &[bool]) -> Result<Value, String> {
    let p = board
        .portfolio
        .as_ref()
        .ok_or("missing portfolio in witness")?;
    if board.ply != 0 || p.orders.len() != completed.len() || board.decision.is_none() {
        return Err("witness requires a prepared turn start and matching grades".into());
    }
    let held = &p.trace.initially_met;
    let required: Vec<_> = held.iter().zip(completed).map(|(&a, &b)| a || b).collect();
    let mut slots = Vec::new();
    let mut footprints = vec![vec![]; p.orders.len()];
    let mut misses = Vec::new();
    for (slot, &order @ Order(kind, source, target)) in p.orders.iter().enumerate() {
        if kind != EXPLORE {
            continue;
        }
        let tiles = &mut footprints[slot];
        tiles.extend(orders::undiscovered(
            &p.before,
            p.trace.seat,
            source,
            target,
        ));
        tiles.sort_unstable();
        slots.push(slot);
        if completed[slot] {
            continue;
        }
        let id = direct(board, order);
        let root_ready = id.is_some_and(|i| {
            orders::ready(
                order,
                &board.game,
                board.decision.as_ref().unwrap().legal[i].as_ref(),
            )
        });
        let same_source_slots: Vec<_> = p
            .orders
            .iter()
            .enumerate()
            .filter_map(|(i, other)| (i != slot && other.1 == source).then_some(i))
            .collect();
        misses.push(Miss {
            slot,
            order,
            root_legal: id.is_some(),
            root_ready,
            same_source_slots,
            footprint: tiles.clone(),
            actual_reveal: false,
            any: None,
            preserve: None,
            joint: None,
            win: None,
            preserve_win: None,
            joint_win: None,
        });
    }
    replay_actual(board, actual, completed, &mut misses)?;
    let together = schedule(&footprints, slots);
    let ended_early = actual.last().is_some_and(|c| c[0] != 10);
    for miss in &mut misses {
        let single = [miss.slot];
        attempt(board, miss, &single, &[], Finish::Stop, "direct", &required)?;
        if miss.joint.is_none() || ended_early && miss.joint_win.is_none() {
            attempt(
                board,
                miss,
                &together,
                actual,
                Finish::Replay,
                "explore_then_replay",
                &required,
            )?;
        }
        if miss.preserve.is_none() || ended_early && miss.preserve_win.is_none() {
            let subset = together
                .iter()
                .copied()
                .filter(|&i| required[i] || i == miss.slot)
                .collect();
            let subset = schedule(&footprints, subset);
            attempt(
                board,
                miss,
                &subset,
                actual,
                Finish::Replay,
                "preserve_then_replay",
                &required,
            )?;
        }
        if miss.joint.is_none() {
            attempt(
                board,
                miss,
                &together,
                &[],
                Finish::Teacher,
                "explore_then_teacher",
                &required,
            )?;
        }
        if miss.preserve.is_none() || ended_early && miss.win.is_none() {
            attempt(
                board,
                miss,
                &single,
                actual,
                Finish::Replay,
                "direct_then_replay",
                &required,
            )?;
        }
        if !ended_early && miss.joint.is_none() {
            let code = [2, miss.order.1, miss.order.2, 192];
            for i in (1..actual.len()).rev() {
                let mut reordered = actual.to_vec();
                reordered.insert(i, code);
                attempt(
                    board,
                    miss,
                    &[],
                    &reordered,
                    Finish::Replay,
                    "insert_step",
                    &required,
                )?;
                if miss.joint.is_some() {
                    break;
                }
            }
        }
        if miss.joint.is_none() {
            attempt(
                board,
                miss,
                &single,
                &[],
                Finish::Teacher,
                "direct_then_teacher",
                &required,
            )?;
        }
    }
    Ok(json!({"orders":misses, "held":held, "actual":completed,"footprints":footprints}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_nested_reveals_from_small_to_large() {
        let tiles = vec![vec![3, 4, 5], vec![3], vec![3, 4]];
        assert_eq!(schedule(&tiles, vec![0, 1, 2]), [1, 2, 0]);
    }

    #[test]
    fn a_different_step_that_explores_the_area_does_not_serve_the_order() {
        let mut b = Board::new(
            SeedEntry {
                seed: 99003000,
                tribes: Some((TribeType::XinXi, TribeType::Imperius)),
            },
            30,
            Some(1),
            MapSize::Tiny,
            ModeType::Might,
            FixedPolicy::Strategist,
            false,
            true,
        );
        while !is_game_over(&b.game.state) {
            b.prepare(false).unwrap();
            let decision = b.decision.take().unwrap();
            let pov = b.game.current_player_id();
            let mut counterexample = None;
            for (i, &Order(kind, source, target)) in decision.candidates.iter().enumerate() {
                if kind != EXPLORE {
                    continue;
                }
                let tiles: Vec<_> = orders::undiscovered(&b.game, pov, source, target).collect();
                if let Some(alternate) = decision.candidates.iter().find(|&&Order(k, s, t)| {
                    k == EXPLORE
                        && s == source
                        && t != target
                        && orders::undiscovered(&b.game, pov, s, t)
                            .any(|tile| tiles.contains(&tile))
                }) {
                    counterexample = Some((i, *alternate));
                    break;
                }
            }
            let Some((slot, alternate)) = counterexample else {
                b.decision = Some(decision);
                let ids = b.teacher_selection().unwrap();
                b.execute_turn(ids).unwrap();
                continue;
            };
            b.plan(&decision, vec![slot]).unwrap();
            b.decision = Some(decision);
            let codes = [direct(&b, alternate).unwrap(), ending(&b).unwrap()]
                .map(|index| move_code(b.decision.as_ref().unwrap().legal[index].as_ref(), 11));
            let report = audit(&b, &codes, &[false]).unwrap();
            let miss = &report["orders"][0];
            assert_eq!(miss["actual_reveal"], true);
            assert_eq!(miss["joint"]["completed"], json!([true]));
            assert_eq!(miss["joint"]["moves"][1][0], 10);
            assert_ne!(miss["joint"]["moves"][0], json!(codes[0]));
            assert!(
                !miss["joint"]["direct_revealed"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
            return;
        }
        panic!("no overlapping legal steps in seeded fixture");
    }
}
