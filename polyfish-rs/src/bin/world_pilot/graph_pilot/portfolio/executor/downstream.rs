use super::*;
use catalog::Code;

const LIMIT: usize = 4;

// Keep the recorded choice first, then the earliest supported plan for each other opening.
fn candidates(row: &Value, played: usize) -> Vec<usize> {
    let lines = row["lines"].as_array().unwrap();
    let tier = row["tie"].as_u64().unwrap() as usize;
    let mut ids = Vec::new();
    for i in std::iter::once(played).chain(0..tier) {
        let line = &lines[i];
        let path = line["path"].as_array().unwrap();
        let real = &line["real"];
        if line["key"] != lines[0]["key"]
            || real["key"] != line["key"]
            || real["used"] != path.len()
            || real["prefix"].is_null()
            || line["n"] != path.iter().filter(|a| a[0] != 10).count()
            || ids.iter().any(|&j: &usize| lines[j]["path"][0] == path[0])
        {
            continue;
        }
        ids.push(i);
        if ids.len() == LIMIT {
            break;
        }
    }
    if ids.len() < 2 {
        ids.clear();
    }
    ids
}

pub(super) fn fork(b: &Board) -> Board {
    // Neither seat advances automatically. Both use the same observed-action loop below.
    let mut branch = Board::from_game(b.game.clone(), b.seed, None, true);
    branch.bots = b.bots.each_ref().map(Strategist::fork);
    branch.actors = b
        .actors
        .each_ref()
        .map(|bot| bot.as_ref().map(Strategist::fork));
    branch.events = b.events.clone();
    branch.funding_intent = b.funding_intent;
    branch.ply = b.ply;
    branch.portfolio = b.portfolio.clone();
    branch.turn_details = Some(vec![]);
    branch
}

// Keep every compatible assignment. Replace at most one conflicting order.
fn alternatives(p: &Portfolio) -> Vec<Vec<usize>> {
    let selected: Vec<_> = p
        .orders
        .iter()
        .map(|order| p.candidates.iter().position(|item| item == order).unwrap())
        .collect();
    let mut plans = Vec::new();
    for (index, &order) in p.candidates.iter().enumerate() {
        if selected.contains(&index) {
            continue;
        }
        let mut plan = selected.clone();
        let mut conflicts = p
            .orders
            .iter()
            .enumerate()
            .filter_map(|(slot, &prior)| (!order.compatible(prior)).then_some(slot));
        if let Some(slot) = conflicts.next() {
            if conflicts.next().is_some() {
                continue;
            }
            plan[slot] = index;
        } else if plan.len() < MAX_ORDERS {
            let slot = p
                .orders
                .iter()
                .position(|o| o.0 == SAVE_FOR_TECH)
                .unwrap_or(plan.len());
            plan.insert(slot, index);
        } else {
            continue;
        }
        plans.push(plan);
    }
    plans
}

pub(super) fn goal_options(b: &Board) -> Result<(Value, Vec<Vec<usize>>), String> {
    use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
    use std::hash::{DefaultHasher, Hash, Hasher};
    if b.ply != 0 || b.seat != Some(b.game.current_player_id()) {
        return Ok((Value::Null, vec![]));
    }
    let p = b.portfolio.as_ref().ok_or("missing orders")?;
    let mut plans = alternatives(p);
    if plans.is_empty() {
        return Ok((Value::Null, plans));
    }
    // Sample from public information only, independently of game ordering and batch size.
    let mut hash = DefaultHasher::new();
    b.game.turn().hash(&mut hash);
    for &Order(kind, src, dst) in &p.candidates {
        (kind, src, dst).hash(&mut hash);
    }
    plans.shuffle(&mut StdRng::seed_from_u64(hash.finish()));
    plans.truncate(LIMIT);
    let mut choices = vec![p.orders.clone()];
    for plan in &plans {
        choices.push(plan.iter().map(|&i| p.candidates[i]).collect());
    }
    let mut row = visible_frame(&b.game, p.seat)?;
    row["choices"] = json!(choices);
    Ok((row, plans))
}

fn visible_frame(game: &Game, seat: i32) -> Result<Value, String> {
    let frame = frame::frame(game, seat, false)?;
    Ok(json!({"packed":pack_base64(&frame)}))
}

fn goal_rollout(b: &Board, replacement: Option<&[usize]>) -> Result<Value, String> {
    let mut branch = fork(b);
    let seat = b.game.current_player_id();
    if let Some(indices) = replacement {
        branch.assign(b.portfolio.as_ref().unwrap().candidates.clone(), indices)?;
    }
    let mut moves = Vec::new();
    let (after, terminal_action) = loop {
        branch.prepare()?;
        let view = observation(&branch.game, seat);
        let index = branch.expert(&view)?;
        let mv = branch.decision.as_ref().unwrap().legal[index].as_ref();
        moves.push(move_code(mv, 11));
        let ending = mv.move_type() == MoveType::EndTurn;
        let pre = ending
            .then(|| visible_frame(&branch.game, seat))
            .transpose()?;
        branch.step(index)?;
        if let Some(pre) = pre {
            break (pre, false);
        }
        if is_game_over(&branch.game.state) {
            break (visible_frame(&branch.game, seat)?, true);
        }
    };
    let detail = branch
        .turn_details
        .take()
        .and_then(|mut turns| turns.pop())
        .ok_or("missing goal rollout grade")?;
    while !is_game_over(&branch.game.state) {
        branch.execute_turn()?;
    }
    Ok(
        json!({"orders":detail["orders"], "completed":detail["completed"], "moves":moves,
        "after":after, "terminal_action":terminal_action, "result":result_of(&branch.game, seat).0}),
    )
}

pub(super) fn goal_root(b: &Board) -> Option<Box<Board>> {
    (b.game.turn() >= goal_rng(b).0 && !alternatives(b.portfolio.as_ref().unwrap()).is_empty())
        .then(|| Box::new(fork(b)))
}

fn goal_rng(b: &Board) -> (i32, rand::rngs::StdRng) {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let seat = b.game.current_player_id();
    let mut rng = StdRng::seed_from_u64((b.seed as u64).rotate_left(1) ^ (seat - 1) as u64);
    (rng.random_range(3..=12), rng)
}

pub(super) fn goal_fork(b: &Board, limit: usize) -> Result<Value, String> {
    use rand::seq::SliceRandom;
    let seat = b.game.current_player_id();
    let (_, mut rng) = goal_rng(b);
    let p = b.portfolio.as_ref().unwrap();
    let mut plans = alternatives(p);
    plans.shuffle(&mut rng);
    let mut branches = vec![goal_rollout(b, None)?];
    for plan in plans.iter().take(limit) {
        branches.push(goal_rollout(b, Some(plan))?);
    }
    Ok(
        json!({"turn":b.game.turn(), "before":visible_frame(&b.game, seat)?,
        "candidates":p.candidates, "available":plans.len(), "branches":branches}),
    )
}

pub(super) fn play(
    b: &Board,
    line: usize,
    path: &[Code],
    before: &[f32; V],
    held: u32,
    w: &[f32],
) -> Result<Value, String> {
    let seat = b.game.current_player_id();
    let mut branch = fork(b);
    let prefix = path.last().unwrap()[0] != 10;
    let mut own = Vec::new();
    let mut reply = Vec::new();
    let mut fallback = false;
    let mut used = 0;
    while !is_game_over(&branch.game.state) {
        let actor = branch.game.current_player_id();
        if actor == seat && branch.portfolio.is_none() {
            break;
        }
        branch.prepare()?;
        let legal = &branch.decision.as_ref().unwrap().legal;
        let index = if actor == seat && used < path.len() {
            let mut matching = legal
                .iter()
                .enumerate()
                .filter(|(_, mv)| move_code(mv.as_ref(), 11) == path[used]);
            let Some((i, _)) = matching.next() else { break };
            if matching.next().is_some() {
                break;
            }
            used += 1;
            i
        } else {
            fallback |= actor == seat;
            let view = observation(&branch.game, actor);
            branch.expert(&view)?
        };
        let action = branch.decision.as_ref().unwrap().legal[index].as_ref();
        let moves = if actor == seat { &mut own } else { &mut reply };
        moves.push(move_code(action, 11));
        branch.step(index)?;
    }
    if used != path.len() {
        return Ok(json!({"line":line,"legal":false,"used":used,"own":own,
            "prefix":prefix,"fallback":fallback,"reply":reply}));
    }
    let terminal = is_game_over(&branch.game.state);
    let result = terminal.then(|| result_of(&branch.game, seat).0);
    let after = features::state(&observation(&branch.game, seat), seat);
    let value = panel::strength(before, &after, w);
    let done = branch.turn_details.as_ref().unwrap()[0]["completed"]
        .as_array()
        .ok_or("missing own goal outcomes")?
        .iter()
        .enumerate()
        .fold(0u32, |mask, (i, ok)| mask | (u32::from(ok == true) << i));
    let key = exact::priority(done, held, 0, 0, 0, 0);
    Ok(
        json!({"line":line,"legal":true,"used":used,"own":own,"reply":reply,
        "prefix":prefix,"fallback":fallback,"key":key,"done":done,"held":held,
        "after":after,"value":value,"terminal":terminal,"result":result}),
    )
}

pub(super) fn label(b: &Board, row: &mut Value, played: usize, w: &[f32]) -> Result<(), String> {
    let view = observation(&b.game, b.game.current_player_id());
    let root = Context::new(&view, b.portfolio.as_ref().unwrap(), false);
    let mut branches = Vec::new();
    for line in candidates(row, played) {
        let path: Vec<Code> = serde_json::from_value(row["lines"][line]["path"].clone())
            .map_err(|e| e.to_string())?;
        branches.push(play(b, line, &path, &root.raw, root.held, w)?);
    }
    row["downstream"] = json!({"before":root.raw,"branches":branches});
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_goal_edits_keep_compatible_orders_and_funding() {
        use orders::EXPLORE;
        let entry = crate::SeedEntry {
            seed: 98701004,
            tribes: None,
        };
        let mut b = Board::new(entry, 30, Some(1), MapSize::Tiny, ModeType::Might, true);
        let catalog = vec![
            Order(EXPLORE, 2, 3),
            Order(EXPLORE, 4, 5),
            Order::for_technology(TechnologyType::Organization),
            Order(EXPLORE, 2, 5),
            Order(EXPLORE, 4, 6),
            Order(EXPLORE, 7, 8),
        ];
        b.assign(catalog, &[0, 1, 2]).unwrap();
        assert_eq!(
            alternatives(b.portfolio.as_ref().unwrap()),
            [vec![0, 4, 2], vec![0, 1, 5, 2]]
        );
    }

    #[test]
    fn goal_choices_only_use_public_turn_inputs() {
        let entry = crate::SeedEntry {
            seed: 99100900,
            tribes: None,
        };
        let mut b = Board::new(entry, 8, Some(1), MapSize::Tiny, ModeType::Might, true);
        while !is_game_over(&b.game.state) {
            b.prepare().unwrap();
            let (row, plans) = goal_options(&b).unwrap();
            if !plans.is_empty() {
                assert_eq!(row.as_object().unwrap().len(), 2);
                assert_eq!(row["packed"], visible_frame(&b.game, 1).unwrap()["packed"]);
                assert_eq!(
                    row["choices"][0],
                    json!(b.portfolio.as_ref().unwrap().orders)
                );
                assert!(plans.len() <= LIMIT);
                b.seed += 1;
                assert_eq!(goal_options(&b).unwrap(), (row.clone(), plans.clone()));
                for (i, plan) in plans.iter().enumerate() {
                    b.assign(b.portfolio.as_ref().unwrap().candidates.clone(), plan)
                        .unwrap();
                    assert_eq!(
                        row["choices"][i + 1],
                        json!(b.portfolio.as_ref().unwrap().orders)
                    );
                }
                b.ply = 1;
                assert!(goal_options(&b).unwrap().0.is_null());
                return;
            }
            b.execute_turn().unwrap();
        }
        panic!("no alternative plan");
    }

    #[test]
    fn goal_fork_is_repeatable_and_does_not_advance_the_game() {
        let entry = crate::SeedEntry {
            seed: 99100900,
            tribes: None,
        };
        let mut b = Board::new(entry, 8, Some(1), MapSize::Tiny, ModeType::Might, true);
        while !is_game_over(&b.game.state) {
            b.prepare().unwrap();
            let before = json!(b.game.state);
            if let Some(saved) = goal_root(&b) {
                let panel = goal_fork(&saved, 2).unwrap();
                assert_eq!(panel, goal_fork(&b, 2).unwrap());
                assert_eq!(before, json!(b.game.state));
                let branches = panel["branches"].as_array().unwrap();
                assert!((2..=3).contains(&branches.len()));
                assert_eq!(
                    branches[0]["orders"],
                    json!(b.portfolio.as_ref().unwrap().orders)
                );
                assert!(
                    branches[1..]
                        .iter()
                        .all(|r| r["orders"] != branches[0]["orders"])
                );
                let control = &branches[0];
                let (stop, actions) = control["moves"].as_array().unwrap().split_last().unwrap();
                assert_eq!(stop[0], 10);
                assert!(!actions.is_empty());
                for action in actions {
                    let index = b
                        .decision
                        .as_ref()
                        .unwrap()
                        .legal
                        .iter()
                        .position(|mv| json!(move_code(mv.as_ref(), 11)) == *action)
                        .unwrap();
                    b.step(index).unwrap();
                    b.prepare().unwrap();
                }
                assert_eq!(b.game.current_player_id(), 1);
                assert_eq!(control["terminal_action"], false);
                assert_eq!(control["after"], visible_frame(&b.game, 1).unwrap());
                return;
            }
            b.execute_turn().unwrap();
        }
        panic!("expected a turn with an alternative");
    }

    #[test]
    fn winning_capture_records_the_terminal_board() {
        let entry = crate::SeedEntry {
            seed: 96584000,
            tribes: None,
        };
        let mut b = Board::new(entry, 30, Some(1), MapSize::Tiny, ModeType::Might, true);
        let city = b.game.state.tribes[&2].starting_tile_coords;
        b.game.state.tribes.get_mut(&2).unwrap().units.clear();
        let unit = &mut b.game.state.tribes.get_mut(&1).unwrap().units[0];
        unit.coords = city;
        unit.prev_coords = city;
        b.game
            .state
            .tiles
            .get_mut(&city.idx)
            .unwrap()
            .explorers
            .insert(1);
        b.game.post_load();
        b.prepare().unwrap();
        let before = visible_frame(&b.game, 1).unwrap();
        let branch = goal_rollout(&b, None).unwrap();
        let capture = b
            .decision
            .as_ref()
            .unwrap()
            .legal
            .iter()
            .position(|mv| {
                mv.move_type() == MoveType::Capture && mv.source_idx() == Ok(city.idx as usize)
            })
            .unwrap();
        b.step(capture).unwrap();
        assert!(is_game_over(&b.game.state));
        assert_eq!(branch["result"], 1.0);
        assert_eq!(branch["terminal_action"], true);
        assert_ne!(branch["after"], before);
        assert_eq!(branch["after"], visible_frame(&b.game, 1).unwrap());
    }

    #[test]
    fn diversify_supported_openings_before_observing_results() {
        let line = |a| {
            json!({"path":[[2,0,a,192]],"key":1,"n":1,
            "real":{"used":1,"key":1,"prefix":0.0}})
        };
        let mut row = json!({"tie":7,"lines":[line(1),line(2),line(2),line(3),
            line(4),line(5),line(6),line(7)]});
        assert_eq!(candidates(&row, 6), [6, 0, 1, 3]);
        row["lines"][0]["real"]["key"] = json!(0);
        row["lines"][3]["real"]["prefix"] = Value::Null;
        row["lines"][4]["real"]["used"] = json!(0);
        assert_eq!(candidates(&row, 6), [6, 1, 5]);
        row["tie"] = json!(3);
        assert!(candidates(&row, 1).is_empty());
    }

    #[test]
    fn exchange_matches_live_full_strategist_and_isolates_prefixes() {
        let entry = crate::SeedEntry {
            seed: 98701004,
            tribes: None,
        };
        let mut b = Board::new(entry, 30, Some(1), MapSize::Tiny, ModeType::Might, true);
        b.prepare().unwrap();
        let seat = b.game.current_player_id();
        let view = observation(&b.game, seat);
        let ctx = Context::new(&view, b.portfolio.as_ref().unwrap(), false);
        let run = |path: &[Code]| play(&b, 0, path, &ctx.raw, ctx.held, &[0.; 8185]).unwrap();
        let legal = &b.decision.as_ref().unwrap().legal;
        let codes: Vec<_> = legal.iter().map(|mv| move_code(mv.as_ref(), 11)).collect();
        let stop = codes.iter().position(|a| a[0] == 10).unwrap();
        let open = *codes.iter().find(|a| a[0] != 10).unwrap();
        let first = run(&[codes[stop]]);
        let partial = run(&[open]);
        assert_eq!(partial["prefix"], true);
        assert_eq!(partial["fallback"], true);
        assert_eq!(partial["own"].as_array().unwrap().last().unwrap()[0], 10);
        assert_eq!(run(&[open, [99; 4]])["legal"], false);
        assert_eq!(run(&[codes[stop]]), first);
        assert_eq!(first["reply"].as_array().unwrap().last().unwrap()[0], 10);
        assert_eq!(first["fallback"], false);
        b.step(stop).unwrap();
        assert_eq!(
            first["after"],
            json!(features::state(&observation(&b.game, seat), seat))
        );
    }
}
