use std::sync::Arc;

use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    routing::{get, post},
};
use polyfish::mapgen::{MapGenSettings, generate_for_simulator};
use polyfish::replay::{Replay, ReplayPlayback};
use polyfish::research::{self, MatchConfig, MatchResult, Opponent};
use polyfish::states::GameState;
use polyfish::types::{CityRewardType, MapType, MoveType, StructureType, TribeType};
use polyfish::{Action, Game};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{AppState, ResetRequest};

type WebError = (StatusCode, String);
type WebResult = Result<Json<Value>, WebError>;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/research/options", get(options))
        .route("/research/current", get(current))
        .route("/research/move", post(play))
        .route("/research/bot", post(bot))
        .route("/research/save", get(save))
        .route("/research/load", post(load))
        .route("/research/replay", post(open_replay))
        .route("/research/replay/seek", post(seek_replay))
}

fn bad_request(message: impl ToString) -> WebError {
    (StatusCode::BAD_REQUEST, message.to_string())
}

async fn options() -> Json<Value> {
    Json(json!({
        "mapSizes": research::BOARD_SIZES.map(|size| size.get_size()),
        "mapTypes": research::MAP_TYPES.map(|(kind, value, label)| json!({
            "id": kind, "value": value, "label": label,
        })),
        "tribes": research::REGULAR_TRIBES.map(|(_, value, label)| json!({
            "value": value, "label": label,
        })),
    }))
}

fn config(game: &Game) -> Result<MatchConfig, WebError> {
    game.state
        .settings
        .research
        .filter(|config| config.preset_version == research::PRESET_VERSION)
        .ok_or_else(|| bad_request("Start a research match first"))
}

pub(super) fn reset(state: &AppState, req: &ResetRequest) -> WebResult {
    let size = research::board_size(req.map_size.unwrap_or(121))
        .ok_or_else(|| bad_request("Choose 121, 196, 256, 324, 400, or 900 tiles"))?;
    let kind = research::map_type(req.map_type.as_deref().unwrap_or("drylands"))
        .ok_or_else(|| bad_request("Unsupported map type"))?;
    let learned_available = size.get_size() == 11 && kind == MapType::Drylands && state.network.is_some();
    let opponent =
        req.opponent_preset
            .unwrap_or(if learned_available {
                Opponent::Learned
            } else {
                Opponent::Heuristic
            });
    if opponent == Opponent::Learned && !learned_available {
        return Err(bad_request(
            "The learned opponent needs 11×11 Drylands and a compatible checkpoint",
        ));
    }
    let seed = req.seed.unwrap_or_else(rand::random);
    let mut tribe_rng = StdRng::seed_from_u64(seed as u64);
    let starters = [
        TribeType::XinXi,
        TribeType::Imperius,
        TribeType::Bardur,
        TribeType::Oumaji,
    ];
    let mut tribe = |value: Option<&str>| match value {
        Some(name) if name.eq_ignore_ascii_case("random") => {
            Ok(starters[tribe_rng.random_range(0..starters.len())])
        }
        Some(name) => research::research_tribe(name)
            .ok_or_else(|| bad_request(format!("Unsupported tribe: {name}"))),
        None => Ok(TribeType::Imperius),
    };
    let tribes = [tribe(req.tribe1.as_deref())?, tribe(req.tribe2.as_deref())?];
    if req.max_turns.is_some_and(|turns| turns < 1) {
        return Err(bad_request("The turn limit must be positive"));
    }
    let board = generate_for_simulator(MapGenSettings {
        size,
        map_type: kind,
        tribes: tribes.to_vec(),
        seed,
        version: research::RULES_VERSION,
        ..Default::default()
    });
    let mut game = research::new_match_from_state(board, MatchConfig::new(opponent, 2));
    if let Some(max_turns) = req.max_turns {
        game.state.settings.max_turns = max_turns;
    }
    let mut live = state.game.lock().unwrap();
    *state.replay.lock().unwrap() = None;
    *live = game;
    Ok(Json(snapshot(&live, state.network.is_some(), false)))
}

fn board_view(game: &Game, replaying: bool) -> (Game, bool) {
    let cfg = game.state.settings.research;
    let active = game.current_player_id();
    let bot_turn = !replaying
        && research::result(game) == MatchResult::InProgress
        && cfg
            .is_some_and(|config| config.opponent != Opponent::Human && config.bot_seat == active);
    let pov = cfg.map_or(active, |config| config.observing_player(active));
    let mut observed = research::observation(game, pov);
    observed.state.settings.current_player_turn_id = pov;
    (observed, bot_turn)
}

pub(super) fn graphical_snapshot(game: &Game, has_network: bool) -> Option<Value> {
    let config = game.state.settings.research?;
    let (observed, bot_turn) = board_view(game, false);
    let state = &observed.state;
    let result = research::result(game);
    let mut tiles: Vec<_> = state.tiles.values().collect();
    tiles.sort_by_key(|tile| tile.coords.idx);
    let legal_moves: Vec<_> = if !bot_turn && result == MatchResult::InProgress {
        research::legal_actions(game, &observed)
            .iter()
            .map(|action| action.serialize())
            .collect()
    } else {
        Vec::new()
    };
    Some(json!({
        "state": {
            "settings": state.settings,
            "tiles": tiles,
            "structures": state.structures,
            "resources": state.resources,
            "tribes": crate::tribes_json_with_max_health(state),
        },
        "legalMoves": legal_moves,
        "researchMatch": {
            "opponent": config.opponent,
            "mapType": research::map_type_name(state.settings.map_type),
            "mapLabel": research::map_type_label(state.settings.map_type),
            "seed": game.state.initial_seed.to_string(),
            "revision": game.state._history.len(),
            "result": result,
            "learnedAvailable": has_network,
            "botTurn": bot_turn,
        },
    }))
}

fn snapshot(game: &Game, has_network: bool, replaying: bool) -> Value {
    let cfg = game.state.settings.research;
    let active = game.current_player_id();
    let result = research::result(game);
    let (observed, bot_turn) = board_view(game, replaying);
    let state = &observed.state;
    let pov = observed.current_player_id();
    let mut tiles: Vec<_> = state.tiles.values().collect();
    tiles.sort_unstable_by_key(|tile| tile.coords.idx);
    let tiles: Vec<_> = tiles.into_iter().map(|tile| {
        if !tile.explorers.contains(&pov) && state.settings._fow {
            return json!({"index": tile.coords.idx, "visible": false});
        }
        let index = tile.coords.idx;
        let unit = polyfish::functions::get_unit_at(state, index);
        let city = polyfish::functions::get_city_at(state, index);
        json!({
            "index": index,
            "visible": true,
            "terrain": format!("{:?}", tile.terrain_type),
            "owner": tile.owner,
            "capital": tile.capital_of > 0,
            "road": tile.has_road,
            "city": city.map(|city| json!({"level": city.level, "name": city.name, "population": city.population})),
            "unit": unit.map(|unit| json!({"name": format!("{:?}", unit.unit_type), "owner": unit.owner, "health": unit.health})),
            "structure": state.structures.get(&index).and_then(|s| s.as_ref()).map(|s| format!("{:?}", s.structure_type)),
            "resource": state.resources.get(&index).and_then(|r| r.as_ref()).filter(|resource| {
                polyfish::functions::is_resource_visible_to_tribe(state, resource.resource_type, pov, Some(index))
            }).map(|resource| format!("{:?}", resource.resource_type)),
        })
    }).collect();
    let actions: Vec<_> = if !bot_turn && !replaying && result == MatchResult::InProgress {
        research::legal_actions(game, &observed)
            .into_iter()
            .map(|action| {
                json!({
                    "key": action.serialize(),
                    "label": action.describe(state),
                    "kind": format!("{:?}", action.move_type()),
                    "source": action.source_idx().ok(),
                    "target": action.target_idx().ok(),
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    json!({
        "match": cfg,
        "size": game.map_size(),
        "mapType": research::map_type_name(state.settings.map_type),
        "mapLabel": research::map_type_label(state.settings.map_type),
        "seed": game.state.initial_seed.to_string(),
        "turn": game.turn(),
        "active": active,
        "pov": pov,
        "stars": state.tribes.get(&pov).map(|tribe| tribe.stars),
        "production": state.tribes.get(&pov).map(|tribe| polyfish::functions::get_total_production(state, &tribe.cities)),
        "revision": game.state._history.len(),
        "result": result,
        "learnedAvailable": has_network,
        "botTurn": bot_turn,
        "actions": actions,
        "tiles": tiles,
    })
}

async fn current(State(app): State<Arc<AppState>>) -> Json<Value> {
    let game = app.game.lock().unwrap();
    if game.state.settings.research.is_none() {
        return Json(json!({"match": null, "learnedAvailable": app.network.is_some()}));
    }
    Json(snapshot(&game, app.network.is_some(), false))
}

#[derive(Deserialize)]
struct ActionRequest {
    revision: usize,
    action: Value,
}

async fn play(State(app): State<Arc<AppState>>, Json(req): Json<ActionRequest>) -> WebResult {
    let mut game = app.game.lock().unwrap();
    let cfg = config(&game)?;
    if research::result(&game) != MatchResult::InProgress
        || (cfg.opponent != Opponent::Human && cfg.bot_seat == game.current_player_id())
        || req.revision != game.state._history.len()
    {
        return Err((
            StatusCode::CONFLICT,
            "The match advanced. Refresh the board.".into(),
        ));
    }
    let view = research::observation(&game, game.current_player_id());
    if !view
        .legal_moves()
        .iter()
        .any(|candidate| candidate.serialize() == req.action)
    {
        return Err(bad_request("That action is no longer available"));
    }
    let excavating = req.action["moveType"].as_i64() == Some(MoveType::Capture as i64)
        && req.action["src"]
            .as_i64()
            .and_then(|idx| i32::try_from(idx).ok())
            .is_some_and(|idx| {
                polyfish::functions::get_structure_type_at(&game.state, idx)
                    == Some(StructureType::Ruin)
            });
    let sending_explorer = req.action["moveType"].as_i64() == Some(MoveType::Reward as i64)
        && req.action["type"].as_i64() == Some(CityRewardType::Explorer as i64);
    let verbose = std::mem::replace(
        &mut game.state.settings._verbose,
        excavating || sending_explorer,
    );
    let previous_messages = game.state._messages.len();
    let decision = game.decision();
    let index = decision
        .moves()
        .iter()
        .position(|candidate| candidate.serialize() == req.action);
    let applied = match index {
        Some(index) => decision.play_index(index).map_err(bad_request),
        None => {
            drop(decision);
            Err(bad_request("That action is no longer available"))
        }
    };
    game.state.settings._verbose = verbose;
    let _undo = applied?;
    let messages = game.state._messages.split_off(previous_messages);
    game.state._messages.clear();
    let mut response = snapshot(&game, app.network.is_some(), false);
    if !messages.is_empty() {
        response["messages"] = json!(messages);
    }
    Ok(Json(response))
}

async fn bot(State(app): State<Arc<AppState>>) -> WebResult {
    tokio::task::spawn_blocking(move || {
        let mut game = app.game.lock().unwrap();
        let cfg = config(&game)?;
        if research::result(&game) == MatchResult::InProgress
            && cfg.opponent != Opponent::Human
            && cfg.bot_seat == game.current_player_id()
        {
            let decision = game.decision();
            let game = decision.game();
            let action = if let Some(preset) = cfg.opponent.preset() {
                research::choose_from_decision(&decision, preset)
            } else if cfg.opponent == Opponent::Learned {
                use polyfish::ai::{
                    brain::{Brain, SearchBackend},
                    eval_server::{Evaluator, InlineEvalHandle},
                };
                let net = app
                    .network
                    .as_ref()
                    .filter(|_| game.map_size() == 11 && game.state.settings.map_type == MapType::Drylands)
                    .ok_or_else(|| {
                        bad_request("The learned opponent is unavailable for this match")
                    })?;
                let evaluator = Evaluator::Inline(InlineEvalHandle::new(net.clone()));
                let mut agent =
                    Brain::with_backend(&evaluator, 128, SearchBackend::Gumbel { k: 16 });
                agent.think_with_stats_from_decision(&decision).0
            } else {
                research::choose_from_decision(&decision, research::OpponentPreset::Normal)
            };
            let action =
                action.ok_or_else(|| bad_request("The bot could not find a legal action"))?;
            let action = Action::from_move(action.as_ref()).map_err(bad_request)?;
            let _undo = decision.play(&action).map_err(bad_request)?;
        }
        Ok(Json(snapshot(&game, app.network.is_some(), false)))
    })
    .await
    .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?
}

async fn save(State(app): State<Arc<AppState>>) -> WebResult {
    let game = app.game.lock().unwrap();
    config(&game)?;
    Ok(Json(
        serde_json::to_value(&game.state).map_err(bad_request)?,
    ))
}

async fn load(State(app): State<Arc<AppState>>, Json(state): Json<GameState>) -> WebResult {
    let mut game = Game::new();
    game.state = state;
    let cfg = config(&game)?;
    if !research::BOARD_SIZES.iter().any(|size| size.get_size() == game.map_size())
        || game.state.tiles.len() != (game.map_size() * game.map_size()) as usize
        || research::map_type_name(game.state.settings.map_type).is_none()
        || game.state.tribes.len() != 2
        || !game.state.settings.mapgen_profile.supports(
            game.map_size(),
            game.state.settings.map_type,
            game.state.tribes.len(),
            false,
        )
        || (cfg.opponent == Opponent::Learned
            && (game.map_size() != 11
                || game.state.settings.map_type != MapType::Drylands
                || app.network.is_none()))
    {
        return Err(bad_request("This save is incompatible with the simulator"));
    }
    let settings = &game.state.settings;
    if settings._max_tribe_count != 2
        || ![1, 2].into_iter().all(|id| {
            game.state.tribes.get(&id).is_some_and(|tribe| tribe.id == id)
        })
        || !matches!(settings.current_player_turn_id, 1 | 2)
        || (cfg.opponent != Opponent::Human && !matches!(cfg.bot_seat, 1 | 2))
        || settings.turn < 0
        || settings.max_turns < 1
    {
        return Err(bad_request("This save has invalid turn settings"));
    }
    game.post_load();
    let mut live = app.game.lock().unwrap();
    *live = game;
    *app.replay.lock().unwrap() = None;
    Ok(Json(snapshot(&live, app.network.is_some(), false)))
}

fn playback_snapshot(replay: &ReplayPlayback, learned: bool) -> Value {
    let mut view = snapshot(replay.game(), learned, true);
    view["replay"] = json!({"position": replay.cursor(), "total": replay.total_commands()});
    view
}

async fn open_replay(State(app): State<Arc<AppState>>, Json(replay): Json<Replay>) -> WebResult {
    let playback = ReplayPlayback::new(replay).map_err(bad_request)?;
    let view = playback_snapshot(&playback, app.network.is_some());
    *app.replay.lock().unwrap() = Some(playback);
    Ok(Json(view))
}

#[derive(Deserialize)]
struct ReplaySeek {
    position: usize,
}

async fn seek_replay(State(app): State<Arc<AppState>>, Json(req): Json<ReplaySeek>) -> WebResult {
    let mut replay = app.replay.lock().unwrap();
    let playback = replay
        .as_mut()
        .ok_or_else(|| bad_request("Open a replay first"))?;
    playback.seek(req.position).map_err(bad_request)?;
    Ok(Json(playback_snapshot(playback, app.network.is_some())))
}
