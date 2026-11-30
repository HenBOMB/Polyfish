use polyfish::game::Game;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;

fn summary(game: &Game) -> Value {
    let players: Vec<_> = (1..=2)
        .filter_map(|pid| {
            game.state.tribes.get(&pid).map(|t| {
                json!({
                    "player": pid, "stars": t.stars, "score": t.score,
                    "spt": polyfish::functions::get_tribe_spt(&game.state, t),
                    "cities": t.cities.iter().map(|c| c.idx).collect::<Vec<_>>(),
                    "units": t.units.iter().map(|u| json!({
                        "id": u.id, "tile": u.coords.idx,
                        "type": format!("{:?}", u.unit_type), "hp": u.health
                    })).collect::<Vec<_>>()
                })
            })
        })
        .collect();
    json!({"turn": game.state.settings.turn,
        "player": game.state.settings.current_player_turn_id, "players": players})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: audit_saved_history <mid.json> <final.json> <output-dir>".into());
    }
    let raw_mid: Value = serde_json::from_str(&std::fs::read_to_string(&args[1])?)?;
    let raw_final: Value = serde_json::from_str(&std::fs::read_to_string(&args[2])?)?;
    let prefix = raw_mid["history"]
        .as_array()
        .ok_or("missing midpoint history")?;
    let history = raw_final["history"]
        .as_array()
        .ok_or("missing final history")?;
    if !history.starts_with(prefix) {
        return Err("midpoint history is not a prefix of final history".into());
    }
    let output = Path::new(&args[3]);
    std::fs::create_dir_all(output)?;
    // Native arena snapshots already contain derived fields; post_load changes them.
    let mut game = Game {
        state: serde_json::from_value(raw_mid.clone())?,
    };
    let mut log = std::fs::File::create(output.join("plies.jsonl"))?;
    let mut last_key = None;
    for (idx, cmd) in history.iter().enumerate().skip(prefix.len()) {
        let key = (
            game.state.settings.turn,
            game.state.settings.current_player_turn_id,
        );
        if last_key != Some(key) {
            std::fs::write(
                output.join(format!("turn_{}_p{}.json", key.0, key.1)),
                serde_json::to_vec(&game.state)?,
            )?;
            last_key = Some(key);
        }
        let before = summary(&game);
        let legal = game.legal_moves();
        let m = legal
            .iter()
            .find(|m| m.serialize() == *cmd)
            .ok_or_else(|| {
                format!(
                    "STOP at history {idx}, turn {} player {}: illegal {cmd}",
                    key.0, key.1
                )
            })?;
        let description = m.describe(&game.state);
        game.play_move(m.as_ref());
        if game.state._history.last() != Some(cmd) {
            return Err(format!("STOP at history {idx}: move did not apply").into());
        }
        writeln!(
            log,
            "{}",
            json!({"history_idx": idx, "turn": key.0,
            "player": key.1, "command": cmd, "move": description,
            "before": before, "after": summary(&game)})
        )?;
    }
    let expected = Game {
        state: serde_json::from_value(raw_final.clone())?,
    };
    let result = json!({"plies": history.len() - prefix.len(),
        "prefix_plies": prefix.len(), "summary_matches": summary(&game) == summary(&expected),
        "actual": summary(&game), "expected": summary(&expected)});
    std::fs::write(
        output.join("validation.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    std::fs::write(
        output.join("reconstructed_final.json"),
        serde_json::to_vec(&game.state)?,
    )?;
    println!(
        "{}",
        json!({"output": output, "plies": result["plies"],
        "summary_matches": result["summary_matches"]})
    );
    Ok(())
}
