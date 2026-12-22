use super::*;
use flate2::read::GzDecoder;
use std::io::BufReader;

struct TurnStart {
    goal: Goal,
    frame: Frame,
    commands: Vec<Action>,
}

#[derive(Deserialize, PartialEq)]
struct Ending {
    tribes: [TribeType; 2],
    max_turns: Option<i32>,
    terminal: RecordedEnding,
}

#[derive(Deserialize, PartialEq)]
struct RecordedEnding {
    turn: i32,
    ending: String,
}

pub(super) fn load(
    args: &Args,
    mut entry: SeedEntry,
    input: &Path,
    per_game: usize,
) -> Result<Vec<Root>, String> {
    let path = input.join(format!("{}.jsonl.gz", entry.seed));
    let fail = |message: &str| format!("{}: {message}", path.display());
    let file = std::fs::File::open(&path).map_err(|error| fail(&error.to_string()))?;
    let mut turns = BTreeMap::new();
    let mut results = BTreeMap::new();
    let mut ending = None;
    for line in BufReader::new(GzDecoder::new(file)).lines() {
        let line = line.map_err(|error| fail(&error.to_string()))?;
        let mut row: Value =
            serde_json::from_str(&line).map_err(|error| fail(&error.to_string()))?;
        if row["schema"] != SCHEMA || row["seed"].as_i64() != Some(entry.seed) {
            return Err(fail("inconsistent game schema or seed"));
        }
        let seat = row["seat"]
            .as_i64()
            .filter(|seat| (1..=2).contains(seat))
            .ok_or_else(|| fail("invalid game seat"))? as i32;
        if row["type"] == "result" {
            let result = row["result"]
                .as_f64()
                .filter(|value| [-1., 0., 1.].contains(value))
                .ok_or_else(|| fail("invalid result"))? as f32;
            let record: Ending =
                serde_json::from_value(row).map_err(|error| fail(&error.to_string()))?;
            if ending.as_ref().is_some_and(|first| first != &record)
                || results.insert(seat, result).is_some()
            {
                return Err(fail("inconsistent game results"));
            }
            ending = Some(record);
        } else if row["type"] == "turn" && row["factual"] == true {
            let turn = row["root"]
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| fail("missing factual turn number"))?;
            let index = row["chosen"]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| fail("missing factual goal index"))?;
            let goal = row
                .get_mut("catalog")
                .and_then(|goals| goals.get_mut(index))
                .ok_or_else(|| fail("factual goal does not exist"))?;
            let goal =
                serde_json::from_value(goal.take()).map_err(|error| fail(&error.to_string()))?;
            let mut observed = row
                .get_mut("turn")
                .and_then(|turn| turn.get_mut("states"))
                .and_then(|states| states.get_mut(0))
                .ok_or_else(|| fail("missing factual observation"))?
                .take();
            observed
                .as_object_mut()
                .ok_or_else(|| fail("missing factual observation"))?
                .remove("enemy");
            let frame =
                serde_json::from_value(observed).map_err(|error| fail(&error.to_string()))?;
            let commands = serde_json::from_value::<Vec<Action>>(row["commands"].take())
                .map_err(|error| fail(&error.to_string()))?;
            if commands.is_empty()
                || turns
                    .insert(
                        (turn, seat),
                        TurnStart {
                            goal,
                            frame,
                            commands,
                        },
                    )
                    .is_some()
            {
                return Err(fail("empty or duplicated factual turn"));
            }
        }
    }
    let ending = ending
        .filter(|_| results.len() == 2 && !turns.is_empty())
        .ok_or_else(|| fail("incomplete factual game"))?;
    entry.tribes = Some((ending.tribes[0], ending.tribes[1]));
    let max_turns = ending.max_turns.unwrap_or_else(|| {
        if ending.terminal.ending == "turn_cap" {
            ending.terminal.turn
        } else {
            args.max_turns
        }
    });
    if !(1..=30).contains(&max_turns) {
        return Err(fail("invalid game turn cap"));
    }
    let mut game = seed_game(entry, max_turns);
    let mut encoder = Encoder::new(false);
    let total = turns.len();
    let count = total.min(per_game);
    let mut sample = (0..count)
        .map(|i| (2 * i + 1) * total / (2 * count))
        .peekable();
    let mut roots = Vec::with_capacity(count);
    for index in 0..total {
        let pov = game.current_player_id();
        let turn = game.turn();
        let start = turns
            .remove(&(turn, pov))
            .ok_or_else(|| fail(&format!("missing factual turn {turn} seat {pov}")))?;
        if is_game_over(&game.state) || encoder.frame(&game, pov, false)? != start.frame {
            return Err(fail(&format!(
                "factual observation differs at turn {turn} seat {pov}"
            )));
        }
        if sample.peek() == Some(&index) {
            sample.next();
            roots.push(Root {
                seed: entry.seed,
                game: game.clone(),
                goals: vec![start.goal],
            });
        }
        for action in start.commands {
            if is_game_over(&game.state) || game.current_player_id() != pov {
                return Err(fail("recorded command falls outside its factual turn"));
            }
            drop(
                game.play(&action)
                    .map_err(|error| fail(&format!("factual replay: {error}")))?,
            );
        }
    }
    let reason = if result_of(&game, 1).2 {
        "elimination"
    } else {
        "turn_cap"
    };
    if !is_game_over(&game.state)
        || game.turn() != ending.terminal.turn
        || reason != ending.terminal.ending
        || results
            .iter()
            .any(|(&seat, &outcome)| result_of(&game, seat).0 != outcome)
    {
        return Err(fail("final factual outcome did not replay"));
    }
    Ok(roots)
}
