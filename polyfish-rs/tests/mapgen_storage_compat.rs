use std::collections::BTreeSet;

use polyfish::game::Game;
use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::replay::{
    ReplayCommand, ReplayMetadata, ReplayPlayback, ReplayPlayerMetadata, ReplayRecorder,
    ReplaySource, load_replay_reader,
};
use polyfish::types::{MapSize, MapType, TribeType};
use serde_json::{Value, json};

fn generated() -> polyfish::states::GameState {
    generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes: vec![TribeType::Imperius, TribeType::Bardur],
        seed: 731,
        version: 115,
        symmetric: false,
    })
}

fn numbers(value: &Value) -> BTreeSet<i64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect()
}

#[test]
fn generated_save_loads_legacy_collections_and_round_trips() {
    let mut save = serde_json::to_value(generated()).unwrap();
    let tribe = &mut save["tribes"]["1"];
    tribe["knownPlayers"] = json!([2, -7, 64, 2]);
    tribe["builtUniqueImprovements"] = json!([25, 23, 25]);
    tribe["relations"] =
        json!({"-7": {"state": 1, "lastAttackTurn": 9}, "64": {"embassyLevel": 2}});
    tribe["memoryUnits"] = json!({"-3": {"type": 2, "hpNorm": 0.5, "lastSeenTurn": 4}});
    tribe["memoryAttacks"] = json!({"-3": 8, "9999": 12});
    tribe["units"][0]["effects"] = json!([8, 1, 8]);
    save["tiles"]["0"]["explorers"] = json!([1, -7, 64, 1]);
    save["tiles"]["0"]["effects"] = json!([4, 1, 4]);
    let structure = save["structures"]
        .as_object()
        .unwrap()
        .values()
        .find(|value| value.is_object())
        .unwrap()
        .clone();
    save["structures"]["-3"] = Value::Null;
    save["structures"]["9999"] = structure.clone();

    let game = Game::from_json(&save.to_string()).unwrap();
    let saved: Value = serde_json::from_str(&game.to_json().unwrap()).unwrap();
    let tribe = &saved["tribes"]["1"];
    for (actual, expected) in [
        (&tribe["knownPlayers"], vec![-7, 2, 64]),
        (&tribe["builtUniqueImprovements"], vec![23, 25]),
        (&tribe["units"][0]["effects"], vec![1, 8]),
        (&saved["tiles"]["0"]["explorers"], vec![-7, 1, 64]),
        (&saved["tiles"]["0"]["effects"], vec![1, 4]),
    ] {
        assert_eq!(numbers(actual), expected.into_iter().collect());
        assert_eq!(actual.as_array().unwrap().len(), numbers(actual).len());
    }
    assert_eq!(tribe["relations"]["-7"]["lastAttackTurn"], 9);
    assert_eq!(tribe["relations"]["64"]["embassyLevel"], 2);
    assert_eq!(
        tribe["memoryUnits"]["-3"],
        json!({"type": 2, "hpNorm": 0.5, "lastSeenTurn": 4})
    );
    assert_eq!(tribe["memoryAttacks"], json!({"-3": 8, "9999": 12}));
    assert!(saved["structures"].as_object().unwrap().contains_key("-3"));
    assert!(saved["structures"]["-3"].is_null());
    assert_eq!(saved["structures"]["9999"], structure);
    assert_eq!(saved["structures"], save["structures"]);

    let again = Game::from_json(&saved.to_string()).unwrap();
    let again: Value = serde_json::from_str(&again.to_json().unwrap()).unwrap();
    assert_eq!(saved, again);
}

#[test]
fn generated_state_survives_public_replay_loading_and_playback() {
    let state = generated();
    let metadata = ReplayMetadata {
        source: ReplaySource::Other,
        game_id: None,
        created_at: None,
        map_width: 11,
        map_height: 11,
        mapgen_profile: state.settings.mapgen_profile,
        max_turns: state.settings.max_turns,
        game_mode: state.settings.mode,
        players: state
            .tribes
            .iter()
            .map(|(&player_id, tribe)| ReplayPlayerMetadata {
                player_id,
                tribe: tribe.tribe_type,
                name: None,
            })
            .collect(),
        source_diagnostics: None,
    };
    let turn = state.settings.turn;
    let player = state.settings.current_player_turn_id;
    let mut recorder = ReplayRecorder::new(state, metadata);
    recorder
        .record_command(turn, player, ReplayCommand::EndTurn)
        .unwrap();
    let bytes = serde_json::to_vec(&recorder.finish(None)).unwrap();
    let replay = load_replay_reader(bytes.as_slice(), None).unwrap();
    let expected = serde_json::to_value(&replay.initial_state).unwrap();
    let mut playback = ReplayPlayback::new(replay).unwrap();
    assert!(playback.advance().unwrap());
    assert_ne!(
        playback.game().state.settings.current_player_turn_id,
        player
    );
    playback.seek(0).unwrap();
    let actual = serde_json::to_value(&playback.game().state).unwrap();
    assert_eq!(actual["structures"], expected["structures"]);
    assert_eq!(actual["resources"], expected["resources"]);
}
