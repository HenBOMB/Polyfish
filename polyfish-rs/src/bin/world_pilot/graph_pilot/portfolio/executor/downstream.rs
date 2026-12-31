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
    let mut branch = Board::from_game(b.game.clone(), b.seed, None, b.opponent, false, true);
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
        prepare(&mut branch)?;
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
            expert(&mut branch, &view)?
        };
        let action = branch.decision.as_ref().unwrap().legal[index].as_ref();
        let moves = if actor == seat { &mut own } else { &mut reply };
        moves.push(move_code(action, 11));
        commit(&mut branch, index)?;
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
        let mut b = Board::new(
            entry,
            30,
            Some(1),
            MapSize::Tiny,
            ModeType::Might,
            FixedPolicy::Strategist,
            false,
            true,
        );
        b.teacher_goals = true;
        prepare(&mut b).unwrap();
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
        commit(&mut b, stop).unwrap();
        assert_eq!(
            first["after"],
            json!(features::state(&observation(&b.game, seat), seat))
        );
    }
}
