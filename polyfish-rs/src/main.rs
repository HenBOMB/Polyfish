use axum::{
    Json, Router,
    extract::State,
    handler::HandlerWithoutStateExt,
    http::{HeaderValue, header},
    routing::{get, post},
};
use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::replay::{Replay, ReplayExecutor, ReplayPlayback, load_replay};
use polyfish::types::{MapSize, TribeType};
use polyfish::{Action, Game, MapType, MoveType};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use tower_http::set_header::SetResponseHeaderLayer;

use polyfish::ai::brain::{Brain, SearchBackend};
use polyfish::ai::eval_server::{Evaluator, InlineEvalHandle};
use polyfish::ai::macro_agent::MacroParams;
use polyfish::recorder::GameRecorder;

mod research_web;

struct AppState {
    game: Mutex<Game>,
    replay: Mutex<Option<ReplayPlayback>>,
    training_status: Mutex<Option<u32>>, // Store PID of running training
    network: Option<Arc<polyfish::ai::network::PolyZeroNet>>, // Trained neural network
    recorder: Arc<GameRecorder>,
    /// EXP_ELO_028 goal-script state, per acting seat. Persists across plies:
    /// the stance is a standing commitment with hysteresis, not a per-ply
    /// recompute.
    goal_script: Mutex<std::collections::HashMap<i32, GoalSeat>>,
    /// Leaked once at startup so the search agents below can be `'static` and
    /// outlive a single request.
    evaluator: &'static Evaluator,
    backend: SearchBackend,
    /// The playing agent per seat, kept across plies (see `new_play_brain`).
    agents: Mutex<std::collections::HashMap<i32, Brain<'static>>>,
}

/// Per-seat carry-over for the goal script. Without it `/autostep` runs the net
/// with its 7 goal planes zeroed and no in-tree goal pricing — the exact
/// configuration that voided a 512-game tip-vs-tip match (ledger EXP_ELO_028),
/// since `Brain` defaults both off and training runs `--goal-channels
/// --goal-w-tree 1`.
#[derive(Default)]
struct GoalSeat {
    stance_commit: polyfish::ai::oracle_macro::StanceCommit,
    lane_state: polyfish::ai::oracle_macro::LaneState,
    techs_bought: u32,
    tier3_bought: u32,
}

/// Matches `run_training_loop.sh`'s `--goal-w-tree 1`.
const GOAL_W_TREE: f32 = 1.0;

/// Stage-3 macro-mcts settings, matching `run_training_loop.sh`'s MACRO_GEN
/// argv (`--macro-sims 64 --macro-k 6`). Net-driven leaf as of the
/// net-driven-search-everywhere push: `net-asym` measures 51.5-52.0% vs the
/// heuristic leaf on the standard eval_seeds harness (EXP_ELO_123/124) — a
/// bet on future self-improvement at today's parity, not a proven-now win.
/// `root_prior_w`/`rollout_nn_w`/`rollout_nn_min_depth` match `self_play`'s
/// own CLI defaults as of EXP_ELO_125's 2026-09-05 validation: the
/// goal-blind fix is confirmed active and the root prior is mechanically
/// safe (flat win-rate, 49.0% vs 51.0%); the rollout estimator is a clean
/// win (50.0%/50.0%, ~3.0x speedup). Micro-mcts rides along on its own
/// default (EXP_ELO_119, sims=8), tunable only via `POLYFISH_MICRO_MCTS_*`
/// at launch.
fn play_macro_params() -> MacroParams {
    MacroParams {
        sims: 64,
        k: 6,
        leaf: polyfish::ai::macro_agent::MacroLeaf::NetAsym,
        root_prior_w: 0.05,
        rollout_nn_w: 1.0,
        rollout_nn_min_depth: 1,
        ..MacroParams::default()
    }
}

/// `POLYFISH_SERVER_BACKEND=gumbel` falls back to the old per-ply net search.
/// Anything else (or unset) plays the macro tree.
fn backend_from_env() -> SearchBackend {
    match std::env::var("POLYFISH_SERVER_BACKEND").as_deref() {
        Ok("gumbel") => SearchBackend::Gumbel { k: 16 },
        _ => SearchBackend::MacroMcts,
    }
}

/// The per-ply net search, as the server has always run it. Still used for
/// hints, and for the whole game under `POLYFISH_SERVER_BACKEND=gumbel`.
fn new_gumbel_brain(evaluator: &'static Evaluator, iterations: usize) -> Brain<'static> {
    Brain::with_backend(evaluator, iterations, SearchBackend::Gumbel { k: 16 })
        .with_prior_heuristic_weight(0.1)
        .with_policy_target_q_weight(1.0)
        .with_tree_q_weight(1.0)
        .with_goal_shape_w(GOAL_W_TREE)
}

/// The opponent that actually plays. Held per seat across plies: the macro
/// agent replans only when `(turn, player)` changes, so a fresh agent per ply
/// would re-run the whole turn-level search every ply and reset the lane,
/// unit-goal and micro-mcts continuity it is built around.
fn new_play_brain(evaluator: &'static Evaluator, iterations: usize) -> Brain<'static> {
    match backend_from_env() {
        SearchBackend::Gumbel { .. } => new_gumbel_brain(evaluator, iterations),
        backend => Brain::with_backend(evaluator, iterations, backend)
            .with_macro_params(play_macro_params()),
    }
}

/// Paint the scripted goal for `pov` onto a Gumbel brain (EXP_ELO_028 Stage 1).
fn apply_goal_script(state: &AppState, game: &Game, pov: i32, brain: &mut Brain<'static>) {
    use polyfish::ai::oracle_macro;
    let mut seats = state.goal_script.lock().unwrap();
    let seat = seats.entry(pov).or_default();
    let goal = oracle_macro::commit_macro_goal(
        &game.state,
        pov,
        &mut seat.stance_commit,
        seat.tier3_bought,
    );
    let gate = oracle_macro::tech_discipline_active(&game.state, pov, &goal);
    oracle_macro::update_lane_state(&game.state, pov, &mut seat.lane_state);
    let aux = oracle_macro::compute_goal_aux(
        &game.state,
        pov,
        &goal,
        seat.techs_bought,
        seat.tier3_bought,
        Some(&seat.lane_state),
    );
    brain.set_macro_goal(Some(goal), gate);
    brain.set_goal_aux(Some(aux));
}

const DEFAULT_TRIBES: &[TribeType] = &[TribeType::Imperius, TribeType::Imperius];
const DEFAULT_SIZE: MapSize = MapSize::Tiny;

#[tokio::main]
async fn main() {
    let _ = dotenvy::dotenv();

    // Initialize game
    let mut game = Game::new();
    let mut loaded = false;

    // 0. Try to rip live state from running Polytopia process via C++ reader
    // println!("🔍 Searching for Polytopia process...");
    // let pids = std::process::Command::new("pgrep")
    //     .arg("-x")
    //     .arg("Polytopia")
    //     .output()
    //     .ok()
    //     .map(|o| String::from_utf8_lossy(&o.stdout).to_string());

    // 1. Try to load live_game.json or saved_state.json (direct mod save)
    let candidates = ["live_game.json", "saved_state.json"];
    for &filename in &candidates {
        if let Ok(json) = std::fs::read_to_string(filename) {
            if let Ok(state) = serde_json::from_str::<polyfish::states::GameState>(&json) {
                println!("✅ Loading live game from {}", filename);
                game.state = state;
                loaded = true;
                break;
            }
        }
    }

    // 2. Try to load the latest canonical replay from replays/.
    if !loaded {
        if let Ok(entries) = std::fs::read_dir("replays") {
            let mut canonical_replays: Vec<_> = entries
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".replay.json"))
                .collect();

            canonical_replays.sort_by_key(|e| e.metadata().and_then(|m| m.modified()).ok());
            if let Some(latest) = canonical_replays.last() {
                if let Ok(replay) = load_replay(latest.path()) {
                    if let Ok(replayed) = ReplayExecutor::execute(&replay) {
                        println!(
                            "✅ Loading final state from canonical replay: {:?}",
                            latest.file_name()
                        );
                        game = replayed;
                        loaded = true;
                    }
                }
            }
        }
    }

    if !loaded {
        println!("🎲 No live game found, generating new map...");
        game.state = generate(MapGenSettings {
            size: MapSize::Tiny,
            seed: 12345,
            map_type: MapType::Drylands,
            tribes: vec![TribeType::Imperius, TribeType::Oumaji],
            version: 115,
            ..Default::default()
        });
    }

    game.state.settings._verbose = true;
    game.state.settings.max_turns = 30;
    game.post_load();

    // Load trained neural network
    use candle_core::Device;
    let device = Device::Cpu;

    let model_path = "model.safetensors";
    let network = if std::path::Path::new(model_path).exists() {
        println!("✅ Loading trained AI model from {}", model_path);
        let vb = unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                &[model_path],
                candle_core::DType::F32,
                &device,
            )
        };
        match vb.and_then(polyfish::ai::network::PolyZeroNet::new) {
            Ok(network) => Some(Arc::new(network)),
            Err(error) => {
                eprintln!("Learned opponent unavailable: {error}");
                None
            }
        }
    } else {
        None
    };

    let recorder = Arc::new(GameRecorder::new());

    let network = Arc::new(network);
    let evaluator: &'static Evaluator = Box::leak(Box::new(Evaluator::Inline(
        InlineEvalHandle::new(network.clone()),
    )));
    let backend = backend_from_env();
    println!("🧠 AI Play backend: {:?}", backend);

    let shared_state = Arc::new(AppState {
        game: Mutex::new(game),
        replay: Mutex::new(None),
        training_status: Mutex::new(None),
        network: Some(network),
        recorder,
        goal_script: Mutex::new(std::collections::HashMap::new()),
        evaluator,
        backend,
        agents: Mutex::new(std::collections::HashMap::new()),
    });

    // Build our application with routes
    let app = Router::new()
        .route("/", get(|| async { axum::response::Redirect::temporary("/simulator/") }))
        .merge(research_web::routes())
        .route("/current", get(get_current_state))
        .route("/autostep", post(auto_step))
        .route("/step", post(manual_step))
        .route("/rngstep", post(rng_step))
        .route("/reset", post(reset_game))
        .route("/train", post(trigger_training))
        .route("/train/status", get(get_training_status))
        .route("/train/halt", post(halt_training))
        .route("/metrics", get(get_metrics))
        .route("/config", post(set_config).get(get_config))
        .route("/save_training_data", post(save_training_data))
        .route("/analyze", get(analyze_game))
        .route("/save", post(save_game))
        .route("/load", post(load_game))
        .route("/simulate/explorer", post(simulate_explorer))
        .route("/simulate/attack", post(simulate_attack))
        .route("/replay/check", post(check_replay_exists))
        .route("/replay/save", post(save_replay_endpoint))
        .route("/replay/save-local", post(save_replay_local_endpoint))
        .route("/replay/load", post(load_replay_endpoint))
        .route("/replay/open", post(open_replay_endpoint))
        .route("/replay/state", post(replay_state_endpoint))
        .route("/replay/load_initial", post(load_initial_endpoint))
        .route("/replay/list_initial", get(list_initial_endpoint))
        .route("/trainer/hint", post(get_trainer_hint))
        .route("/system/cpu", get(get_cpu_usage))
        .route("/api/runs", get(polyfish::training_api::api_runs))
        .route("/api/training-metrics", get(api_training_metrics))
        .route(
            "/api/moves-by-turn",
            get(polyfish::training_api::api_moves_by_turn),
        )
        .route(
            "/api/tempo-by-turn",
            get(polyfish::training_api::api_tempo_by_turn),
        )
        .route(
            "/api/value-distribution",
            get(polyfish::training_api::api_value_distribution),
        )
        .route(
            "/api/elo-ladder",
            get(polyfish::training_api::api_elo_ladder),
        )
        .nest_service("/assets", ServeDir::new("../polyfish-ui/dist/assets"))
        .nest_service(
            "/simulator",
            ServeDir::new("../src/public").fallback(
                ServeDir::new("../polyfish-ui/public/research")
                    .fallback(ServeDir::new("../polyfish-ui/dist/simulator")),
            ),
        )
        .nest_service("/simulator/plain", ServeDir::new("../polyfish-ui/public/research"))
        .nest_service("/static", ServeDir::new("../polyfish-ui/dist"))
        // Built SPA first, then the static UI in src/public (training.html, js/,
        // css/) that ships unbuilt; unmatched paths fall back to SPA routing.
        // `fallback` keeps the second dir's own status — `not_found_service`
        // would stamp 404 onto files it serves successfully.
        .fallback_service(ServeDir::new("../polyfish-ui/dist").fallback(
            ServeDir::new("../src/public").not_found_service(spa_fallback.into_service()),
        ))
        .layer(CorsLayer::permissive())
        .layer(axum::extract::DefaultBodyLimit::max(1024 * 1024 * 50))
        // ServeDir sends Last-Modified but no Cache-Control, so browsers fall
        // back to heuristic caching — a stale copy cached hours ago can outlive
        // a same-day edit without ever revalidating. Force revalidation on
        // every request; ServeDir still answers with 304 when nothing changed.
        .layer(SetResponseHeaderLayer::overriding(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        ))
        .with_state(shared_state);

    // Run our app
    let port = std::env::var("PORT").unwrap_or_else(|_| "3000".to_string());
    let addr = format!("0.0.0.0:{}", port);
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    println!("Listening on http://localhost:{}", port);
    axum::serve(listener, app).await.unwrap();
}

/// Serialize tribes for the UI, enriching them with values the client must not
/// recompute: unit max health, per-tech cost, visible resource types, and
/// per-city production. The client has no game rules of its own — everything
/// rule-derived is resolved here so the two can never drift.
fn tribes_json_with_max_health(state: &polyfish::states::GameState) -> Value {
    use polyfish::functions::get_unit_max_health;
    let mut tribes = serde_json::Map::new();
    for (pid, tribe) in &state.tribes {
        let mut tribe_val = serde_json::to_value(tribe).unwrap_or(Value::Null);
        if let Some(units) = tribe_val.get_mut("units").and_then(|v| v.as_array_mut()) {
            for (u_val, u_state) in units.iter_mut().zip(tribe.units.iter()) {
                u_val["maxHealth"] = serde_json::json!(get_unit_max_health(u_state));
            }
        }
        if let Some(cities) = tribe_val.get_mut("cities").and_then(|v| v.as_array_mut()) {
            for (c_val, c_state) in cities.iter_mut().zip(tribe.cities.iter()) {
                c_val["production"] =
                    serde_json::json!(polyfish::functions::get_city_production(state, c_state));
            }
        }
        tribe_val["techCosts"] = tech_costs_json(tribe);
        tribe_val["visibleResources"] = visible_resources_json(state, *pid);
        tribes.insert(pid.to_string(), tribe_val);
    }
    Value::Object(tribes)
}

/// Cost of every researchable tech for one tribe, keyed by the *vanilla* tech id
/// the UI draws its tree with (replacement techs resolve to their vanilla slot).
/// Priced for locked techs too — the tech tree shows costs the legal-move list
/// cannot supply.
fn tech_costs_json(tribe: &polyfish::states::TribeState) -> Value {
    use polyfish::settings::technology::resolve_tech_for_tribe;
    use polyfish::types::TechnologyType;
    use strum::IntoEnumIterator;

    let mut costs = serde_json::Map::new();
    for tech in TechnologyType::iter() {
        if matches!(
            tech,
            TechnologyType::Basic | TechnologyType::BeyondComprehension
        ) {
            continue;
        }
        let resolved = resolve_tech_for_tribe(tech, tribe.tribe_type);
        let cost = polyfish::functions::get_tech_cost(tribe, resolved);
        costs.insert((tech as i32).to_string(), serde_json::json!(cost));
    }
    Value::Object(costs)
}

/// Resource types this tribe's techs reveal. Tile-level FOW is applied by the
/// client; this is purely the tech gate.
fn visible_resources_json(
    state: &polyfish::states::GameState,
    pid: polyfish::states::PlayerId,
) -> Value {
    use polyfish::types::ResourceType;
    use strum::IntoEnumIterator;

    let visible: Vec<i32> = ResourceType::iter()
        .filter(|&rt| rt != ResourceType::None)
        .filter(|&rt| polyfish::functions::is_resource_visible_to_tribe(state, rt, pid, None))
        .map(|rt| rt as i32)
        .collect();
    serde_json::json!(visible)
}

/// Structure type ids whose `.level` means something (hub adjacency count or
/// temple age-growth) — the client's hover tooltip uses this to decide
/// whether to print "(lvl N)"; everything else stays flat at 1 forever.
fn leveled_structure_types_json() -> Value {
    use polyfish::settings::structures::has_meaningful_level;
    use polyfish::types::StructureType;
    use strum::IntoEnumIterator;

    static IDS: std::sync::LazyLock<Vec<i32>> = std::sync::LazyLock::new(|| {
        StructureType::iter()
            .filter(|&t| has_meaningful_level(t))
            .map(|t| t as i32)
            .collect()
    });
    serde_json::json!(*IDS)
}

/// Attach the star cost to a move's UI payload. `serialize()` itself must stay
/// byte-identical — it is the identity key replay compares against history.
fn serialize_move_for_ui(state: &polyfish::states::GameState, m: &dyn polyfish::moves::Move) -> Value {
    let mut json = m.serialize();
    if let Some(cost) = m.cost(state) {
        json["cost"] = cost.into();
    }
    json
}

fn build_evaluation_json(state: &polyfish::states::GameState) -> Value {
    use polyfish::ai::evaluator::player::evaluate_player;
    let mut players = serde_json::Map::new();
    for &pid in state.tribes.keys() {
        let score = evaluate_player(state, pid);
        players.insert(pid.to_string(), serde_json::json!(score));
    }
    // Advantage from P1's perspective (player 1 minus best opponent)
    let p1_score = players.get("1").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let p2_score = players.get("2").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let advantage = p1_score - p2_score;
    serde_json::json!({
        "players": players,
        "advantage": advantage
    })
}

async fn analyze_game(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut game = state.game.lock().unwrap();

    // Recalculate predictions on demand
    polyfish::prediction::update_predictions(&mut game.state);

    let current_player = game.state.settings.current_player_turn_id;
    let expansion_analysis = polyfish::functions::analyze_expansion(&game.state, current_player);

    Json(serde_json::json!({
        "tileValues": expansion_analysis.tile_values,
        "threats": expansion_analysis.threats,
        "prediction": game.state._prediction
    }))
}

/// Optional overrides for `/reset`. All absent (the UI's `{}`) keeps the old
/// behaviour: a random seed and `DEFAULT_TRIBES`. Set them to reproduce a
/// specific matchup — an `eval_seeds.json` entry, say.
#[derive(serde::Deserialize, Default)]
struct ResetParams {
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    tribe1: Option<String>,
    #[serde(default)]
    tribe2: Option<String>,
}

#[derive(serde::Deserialize)]
struct StepParams {
    #[serde(default = "default_iterations")]
    iterations: usize,
    #[serde(default)]
    dry_run: bool,
}

fn default_iterations() -> usize {
    800
}

async fn get_current_state(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut game = state.game.lock().unwrap();
    if let Some(board) = research_web::graphical_snapshot(&game, state.network.is_some()) {
        return Json(board);
    }
    polyfish::prediction::update_predictions(&mut game.state);

    let mut tiles: Vec<_> = game.state.tiles.values().collect();
    tiles.sort_by_key(|t| t.coords.idx);

    let legal_moves: Vec<_> = game
        .legal_moves()
        .iter()
        .map(|m| serialize_move_for_ui(&game.state, m.as_ref()))
        .collect();

    let evaluation = build_evaluation_json(&game.state);

    Json(serde_json::json!({
        "state": {
            "settings": game.state.settings,
            "tiles": tiles,
            "structures": game.state.structures,
            "resources": game.state.resources,
            "tribes": tribes_json_with_max_health(&game.state),
            "leveledStructureTypes": leveled_structure_types_json(),
            "_prediction": game.state._prediction,
            "_messages": game.state._messages,
        },
        "legalMoves": legal_moves,
        "evaluation": evaluation
    }))
}

type StepError = (StatusCode, Json<Value>);
type StepResponse = Result<Json<Value>, StepError>;

fn step_error(error: impl ToString) -> StepError {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({ "error": error.to_string() })),
    )
}

async fn auto_step(
    State(state): State<Arc<AppState>>,
    Json(params): Json<StepParams>,
) -> StepResponse {
    let mut game = state.game.lock().unwrap();
    // dont spam the front end lol
    game.state.settings._verbose = false;

    let mut move_name = "none".to_string();
    let mut best_move_json = None;
    let mut policy = serde_json::json!({});
    let mut committed_goal = None;

    let mut gumbel_trace_json = None;

    // 1. Try to get AI move from trained model if available
    if state.network.is_some() {
        let pov = game.state.settings.current_player_turn_id;
        game.state._messages.clear();

        let (chosen_move, brain_policy) = if params.dry_run {
            // Hints and the analysis panel run on a throwaway agent. The
            // persistent one below mutates on every `select_move` — booking
            // techs, advancing the micro-mcts carry — so letting a hint touch
            // it would drift state for a move that never gets played.
            let mut brain = new_gumbel_brain(state.evaluator, params.iterations);
            apply_goal_script(&state, &game, pov, &mut brain);
            brain.think_with_stats(&game)
        } else {
            let mut agents = state.agents.lock().unwrap();
            let brain = agents
                .entry(pov)
                .or_insert_with(|| new_play_brain(state.evaluator, params.iterations));
            // The macro backend is its own goal-setter: it commits a directive
            // per turn inside the tree and carries the counters itself. Only
            // the Gumbel path needs the scripted goal painted from outside.
            if matches!(state.backend, SearchBackend::Gumbel { .. }) {
                apply_goal_script(&state, &game, pov, brain);
            }
            let out = brain.think_with_stats(&game);
            // The directive the macro tree actually committed this turn --
            // `None` on every other backend, which makes it the honest
            // tell-tale for which brain is playing.
            committed_goal = brain.macro_committed_goal();
            out
        };

        policy = brain_policy.into();
        best_move_json = chosen_move.as_ref().map(|m| m.serialize());
        if let Some(trace) = brain.take_trace() {
            gumbel_trace_json =
                Some(serde_json::to_value(&trace).unwrap_or(serde_json::Value::Null));
        }

        if !params.dry_run {
            if let Some(m) = chosen_move {
                move_name = format!("{:?}", m.move_type());
                // The goal script's tech caps are whole-game counters, so the
                // purchase has to be booked before the move is applied. Under
                // macro the agent keeps its own `TurnCounters` instead.
                if matches!(state.backend, SearchBackend::Gumbel { .. })
                    && m.move_type() == polyfish::types::MoveType::Research
                {
                    let mut seats = state.goal_script.lock().unwrap();
                    let seat = seats.entry(pov).or_default();
                    seat.techs_bought += 1;
                    if let Ok(tech) = m.tech_type() {
                        if polyfish::settings::technology::get_technology_setting(tech).tier
                            == Some(3)
                        {
                            seat.tier3_bought += 1;
                        }
                    }
                }
                game.play_move(m.as_ref());
            }
        }
    }

    // 2. Fallback to heuristic analysis if no network is available
    let (h_best_move, mcts_analysis_json) = if network.is_some() {
        let mut trace_val = gumbel_trace_json.unwrap_or(serde_json::Value::Null);
        if let serde_json::Value::Object(ref mut map) = trace_val {
            map.insert("type".to_string(), serde_json::json!("gumbel"));
        }
        (None, trace_val)
    } else {
        use polyfish::ai::heuristic_mcts::HeuristicMctsAgent;
        let analysis_agent = HeuristicMctsAgent::with_exploration(params.iterations, 0.1);
        let (bm, h_analysis) = analysis_agent.select_move_with_analysis(&mut game);
        let mut val = serde_json::to_value(&h_analysis).unwrap_or(serde_json::Value::Null);
        if let serde_json::Value::Object(ref mut map) = val {
            map.insert("type".to_string(), serde_json::json!("heuristic"));
        }
        (bm, val)
    };

    // If we don't have a network but we ARE supposed to move, use the heuristic best move
    if network.is_none() && !params.dry_run {
        if let Some(m) = h_best_move.as_ref() {
            move_name = format!("{:?}", m.move_type());
            best_move_json = Some(m.serialize());
            let action = Action::from_move(m.as_ref()).map_err(step_error)?;
            let _undo = game.play(&action).map_err(step_error)?;
        }
    } else if network.is_none() {
        // Just for dry_run analysis when network is missing
        best_move_json = h_best_move.as_ref().map(|m| m.serialize());
    }

    let mut tiles: Vec<_> = game.state.tiles.values().collect();
    tiles.sort_by_key(|t| t.coords.idx);

    let legal_moves: Vec<_> = game
        .legal_moves()
        .iter()
        .map(|m| serialize_move_for_ui(&game.state, m.as_ref()))
        .collect();
    let evaluation = build_evaluation_json(&game.state);

    Ok(Json(serde_json::json!({
        "state": {
            "settings": game.state.settings,
            "tiles": tiles,
            "structures": game.state.structures,
            "resources": game.state.resources,
            "tribes": tribes_json_with_max_health(&game.state),
            "leveledStructureTypes": leveled_structure_types_json(),
            "_prediction": game.state._prediction,
            "_messages": game.state._messages,
        },
        "movePlayed": move_name,
        "bestMove": best_move_json,
        "legalMoves": legal_moves,
        "policyDistribution": policy,
        "evaluation": evaluation,
        "mctsAnalysis": mcts_analysis,
        "backend": format!("{:?}", state.backend),
        "macroGoal": committed_goal.map(|g| serde_json::json!({
            "stance": format!("{:?}", g.stance),
            "orders": g.orders.iter()
                .map(|(k, i)| serde_json::json!([format!("{k:?}"), i]))
                .collect::<Vec<_>>(),
        })),
        "microMcts": {
            "calls": polyfish::ai::search::micro_mcts::MICRO_MCTS_CALLS
                .load(std::sync::atomic::Ordering::Relaxed),
            "overrides": polyfish::ai::search::micro_mcts::MICRO_MCTS_OVERRIDES
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }))
}

async fn rng_step(State(state): State<Arc<AppState>>) -> StepResponse {
    let mut game = state.game.lock().unwrap();
    let original_player = game.current_player_id();
    let mut move_name = "none".to_string();

    game.state._messages.clear();
    if let Some(played) = play_random_action(&mut game)? {
        move_name = format!("{played:?}");
        for _ in 0..100 {
            if game.current_player_id() == original_player
                || play_random_action(&mut game)?.is_none()
            {
                break;
            }
        }
    }

    let mut tiles: Vec<_> = game.state.tiles.values().collect();
    tiles.sort_by_key(|t| t.coords.idx);

    let legal_moves: Vec<_> = game
        .legal_moves()
        .iter()
        .map(|m| serialize_move_for_ui(&game.state, m.as_ref()))
        .collect();

    let evaluation = build_evaluation_json(&game.state);

    Ok(Json(serde_json::json!({
        "state": {
            "settings": game.state.settings,
            "tiles": tiles,
            "structures": game.state.structures,
            "resources": game.state.resources,
            "tribes": tribes_json_with_max_health(&game.state),
            "leveledStructureTypes": leveled_structure_types_json(),
            "_prediction": game.state._prediction,
            "_messages": game.state._messages,
        },
        "movePlayed": move_name,
        "legalMoves": legal_moves,
        "evaluation": evaluation
    })))
}

fn play_random_action(game: &mut Game) -> Result<Option<MoveType>, StepError> {
    use rand::seq::IteratorRandom;
    let decision = game.decision();
    let Some((index, move_)) = decision
        .moves()
        .iter()
        .enumerate()
        .filter(|(_, move_)| move_.move_type() != MoveType::Resign)
        .choose(&mut rand::rng())
    else {
        return Ok(None);
    };
    let move_type = move_.move_type();
    let _undo = decision.play_index(index).map_err(step_error)?;
    Ok(Some(move_type))
}

async fn manual_step(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<Value>,
) -> StepResponse {
    use polyfish::ai::evaluator::{army, economy};

    let mut game = state.game.lock().unwrap();
    let decision = game.decision();
    let index = decision
        .moves()
        .iter()
        .position(|m| m.serialize() == payload)
        .ok_or_else(|| step_error("That action is not legal"))?;
    let move_obj = dyn_clone::clone_box(decision.moves()[index].as_ref());
    let before = decision.game().state.clone();
    let pid = before.settings.current_player_turn_id;
    let eco = economy::evaluate_economy(&before, pid);
    let mil = army::evaluate_army(&before, pid);

    let move_name = format!("{:?}", move_obj.move_type());
    let _undo = decision.play_index(index).map_err(step_error)?;
    game.state._messages.drain(..before._messages.len());
    state
        .recorder
        .record_step(&before, move_obj.as_ref(), eco, mil);

    let eco1 = economy::evaluate_economy(&game.state, pid);
    let mil1 = army::evaluate_army(&game.state, pid);

    println!(
        "Manual step: player={}, move={:?}, eco={:.4} ({}{:.4}), mil={:.4} ({}{:.4})",
        pid,
        move_obj.move_type(),
        eco,
        if eco1 - eco > 0.0 { "+" } else { "" },
        eco1 - eco,
        mil,
        if mil1 - mil > 0.0 { "+" } else { "" },
        mil1 - mil,
    );

    let mut tiles: Vec<_> = game.state.tiles.values().collect();
    tiles.sort_by_key(|t| t.coords.idx);

    let legal_moves: Vec<_> = game
        .legal_moves()
        .iter()
        .map(|m| serialize_move_for_ui(&game.state, m.as_ref()))
        .collect();

    let evaluation = build_evaluation_json(&game.state);

    Ok(Json(serde_json::json!({
        "state": {
            "settings": game.state.settings,
            "tiles": tiles,
            "structures": game.state.structures,
            "resources": game.state.resources,
            "tribes": tribes_json_with_max_health(&game.state),
            "leveledStructureTypes": leveled_structure_types_json(),
            "_prediction": game.state._prediction,
            "_messages": game.state._messages,
        },
        "movePlayed": move_name,
        "legalMoves": legal_moves,
        "evaluation": evaluation
    })))
}

async fn save_training_data(State(state): State<Arc<AppState>>) -> Json<Value> {
    match state.recorder.save() {
        Ok(msg) => Json(serde_json::json!({ "status": "success", "message": msg })),
        Err(e) => Json(serde_json::json!({ "status": "error", "message": e.to_string() })),
    }
}

async fn reset_game(
    State(state): State<Arc<AppState>>,
    params: Option<Json<ResetParams>>,
) -> Json<Value> {
    let params = params.map(|Json(p)| p).unwrap_or_default();
    let mut game = state.game.lock().unwrap();

    let mut settings = MapGenSettings::default();
    settings.size = DEFAULT_SIZE;
    // Seat 1 is the human, so tribe1 is the seat the caller plays.
    settings.tribes = vec![
        params
            .tribe1
            .as_deref()
            .map_or(DEFAULT_TRIBES[0], |s| {
                polyfish::eval_seeds::parse_tribe(s, DEFAULT_TRIBES[0])
            }),
        params
            .tribe2
            .as_deref()
            .map_or(DEFAULT_TRIBES[1], |s| {
                polyfish::eval_seeds::parse_tribe(s, DEFAULT_TRIBES[1])
            }),
    ];
    settings.seed = params.seed.unwrap_or_else(rand::random);
    settings.map_type = MapType::Drylands;

    let initial_state = generate(settings);
    game.state = initial_state;
    state.goal_script.lock().unwrap().clear();
    state.agents.lock().unwrap().clear();
    game.state.settings._verbose = true;
    // GameSettings::default_max_turns() is 10 -- fine as the network-feature
    // normalization baseline (features.rs), wrong as a game length for an
    // interactive session. self_play.rs already overrides this the same way
    // for training games; this path never did.
    game.state.settings.max_turns = 50;
    game.post_load();

    let mut tiles: Vec<_> = game.state.tiles.values().collect();
    tiles.sort_by_key(|t| t.coords.idx);

    let legal_moves: Vec<_> = game
        .legal_moves()
        .iter()
        .map(|m| serialize_move_for_ui(&game.state, m.as_ref()))
        .collect();

    let evaluation = build_evaluation_json(&game.state);

    Ok(Json(serde_json::json!({
        "state": {
            "settings": game.state.settings,
            "tiles": tiles,
            "structures": game.state.structures,
            "resources": game.state.resources,
            "tribes": tribes_json_with_max_health(&game.state),
            "leveledStructureTypes": leveled_structure_types_json(),
            "_prediction": game.state._prediction,
            "_messages": game.state._messages,
        },
        "legalMoves": legal_moves,
        "evaluation": evaluation
    })))
}

async fn trigger_training(State(state): State<Arc<AppState>>) -> Json<Value> {
    use std::fs::File;
    use std::process::{Command, Stdio};

    // Redirect to training.poly.log
    let log_file = match File::create("training.poly.log") {
        Ok(f) => f,
        Err(e) => return Json(serde_json::json!({ "status": "error", "message": e.to_string() })),
    };

    let child = Command::new("bash")
        .args(["run_training_loop.sh", "--no-server"])
        .current_dir(".")
        .stdout(Stdio::from(log_file.try_clone().unwrap()))
        .stderr(Stdio::from(log_file))
        .spawn();

    match child {
        Ok(c) => {
            let pid = c.id();
            let mut status = state.training_status.lock().unwrap();
            *status = Some(pid);

            Json(serde_json::json!({
                "status": "success",
                "message": format!("Training started (PID: {})", pid)
            }))
        }
        Err(e) => Json(serde_json::json!({
            "status": "error",
            "message": format!("Failed to start training: {}", e)
        })),
    }
}

/// Last `max_lines` lines of a log, reading at most 64 KiB from the end.
fn tail_log(path: &str, max_lines: usize) -> Option<(String, std::time::SystemTime)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let meta = f.metadata().ok()?;
    let start = meta.len().saturating_sub(64 * 1024);
    f.seek(SeekFrom::Start(start)).ok()?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let skip = lines.len().saturating_sub(max_lines);
    Some((lines[skip..].join("\n"), meta.modified().ok()?))
}

/// Extract N from a `-i N` (or `-iN`) flag in a command line.
fn parse_iterations_flag(cmd: &str) -> Option<u32> {
    let mut toks = cmd.split_whitespace();
    while let Some(tok) = toks.next() {
        if tok == "-i" {
            return toks.next()?.parse().ok();
        }
        if let Some(rest) = tok.strip_prefix("-i") {
            if let Ok(n) = rest.parse() {
                return Some(n);
            }
        }
    }
    None
}

async fn get_training_status(State(state): State<Arc<AppState>>) -> Json<Value> {
    use std::fs;
    use std::process::Command;

    let mut pid_opt = *state.training_status.lock().unwrap();
    let mut is_running = false;

    if let Some(pid) = pid_opt {
        // Check if process still exists
        let output = Command::new("ps").arg("-p").arg(pid.to_string()).output();

        if let Ok(out) = output {
            is_running = out.status.success();
        }
    }

    // If not running via internal state, check PID file written by run_training_loop.sh
    if !is_running {
        if let Ok(pid_str) = fs::read_to_string(".training.pid") {
            if let Ok(parsed_pid) = pid_str.trim().parse::<u32>() {
                // Verify the PID is actually alive
                let alive = Command::new("ps")
                    .arg("-p")
                    .arg(parsed_pid.to_string())
                    .output()
                    .map(|out| out.status.success())
                    .unwrap_or(false);
                if alive {
                    is_running = true;
                    pid_opt = Some(parsed_pid);
                    *state.training_status.lock().unwrap() = Some(parsed_pid);
                } else {
                    // Stale PID file — process died, clean up
                    let _ = fs::remove_file(".training.pid");
                }
            }
        }
    }

    // The loop always tees to session.log; training.poly.log only exists for
    // UI-launched runs. Show whichever was written to most recently.
    let last_lines = ["session.log", "training.poly.log"]
        .iter()
        .filter_map(|p| tail_log(p, 100))
        .max_by_key(|(_, mtime)| *mtime)
        .map(|(text, _)| text)
        .unwrap_or_default();

    // Planned iteration count comes from the live loop's own `-i` flag
    // (run_training_loop.sh defaults to 500 when the flag is absent).
    let mut total_iterations: Option<u32> = None;
    if is_running {
        if let Some(pid) = pid_opt {
            if let Ok(out) = Command::new("ps")
                .args(["-p", &pid.to_string(), "-o", "command="])
                .output()
            {
                if out.status.success() {
                    let cmd = String::from_utf8_lossy(&out.stdout);
                    total_iterations = Some(parse_iterations_flag(&cmd).unwrap_or(500));
                }
            }
        }
    }

    Json(serde_json::json!({
        "isRunning": is_running,
        "pid": pid_opt,
        "log": last_lines,
        "totalIterations": total_iterations
    }))
}

async fn halt_training(State(state): State<Arc<AppState>>) -> Json<Value> {
    use std::process::Command;

    let pid_opt = *state.training_status.lock().unwrap();
    if let Some(pid) = pid_opt {
        // Kill child processes first to avoid orphans (like python train.py)
        let _ = Command::new("pkill")
            .arg("-P")
            .arg(pid.to_string())
            .output();
        // Kill the parent bash script
        let _ = Command::new("kill").arg("-9").arg(pid.to_string()).output();

        let mut status = state.training_status.lock().unwrap();
        *status = None;

        return Json(
            serde_json::json!({ "status": "success", "message": format!("Halted PID {}", pid) }),
        );
    }
    Json(serde_json::json!({ "status": "error", "message": "No training process active" }))
}

async fn set_config(Json(payload): Json<Value>) -> Json<Value> {
    if std::fs::write(
        "config.json",
        serde_json::to_string_pretty(&payload).unwrap_or_default(),
    )
    .is_ok()
    {
        return Json(serde_json::json!({ "status": "success", "config": payload }));
    }
    Json(serde_json::json!({ "status": "error", "message": "Failed to set config" }))
}

async fn get_config() -> Json<Value> {
    if let Ok(content) = std::fs::read_to_string("config.json") {
        if let Ok(json) = serde_json::from_str::<Value>(&content) {
            return Json(json);
        }
    }
    Json(serde_json::json!({ "cores": 12, "tribes": ["Imperius", "Imperius"] }))
}

async fn get_metrics() -> Json<Value> {
    use std::fs::File;
    use std::io::{BufRead, BufReader};

    let mut metrics = Vec::new();
    if let Ok(file) = File::open("training_log.csv") {
        let reader = BufReader::new(file);
        let mut lines = reader.lines().flatten();

        let header_line = lines.next().unwrap_or_default();
        let headers: Vec<&str> = header_line.split(',').collect();

        for line in lines {
            let parts: Vec<&str> = line.split(',').collect();
            
            let get_idx = |name: &str| -> Option<usize> {
                headers.iter().position(|&h| h == name)
            };
            
            // null, not 0.0, for a blank or absent cell: rows predating a
            // column must render as a gap rather than a real zero reading.
            let parse_f32 = |name: &str| -> Option<f32> {
                get_idx(name).and_then(|i| parts.get(i)).and_then(|s| s.parse().ok())
            };
            // Same, but maps self_play's -1.0 "no data" sentinel to a gap. Only
            // for columns where 0.0 is itself a legal reading.
            let parse_ratio = |name: &str| -> Option<f32> { parse_f32(name).filter(|v| *v >= 0.0) };

            let mut obj = serde_json::json!({
                "run_id": get_idx("run_id").and_then(|i| parts.get(i)).copied().unwrap_or(""),
                "iteration": get_idx("iteration").and_then(|i| parts.get(i)).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0),
                "timestamp": get_idx("iter_started_at").and_then(|i| parts.get(i)).unwrap_or(&""),
                "avg_score": parse_f32("avg_score"),
                "max_score": parse_f32("max_score"),
                "p1_avg": parse_f32("p1_avg"),
                "p2_avg": parse_f32("p2_avg"),
                "loss": parse_f32("loss"),
                "policy_loss": parse_f32("policy_loss"),
                "value_loss": parse_f32("value_loss"),
                "value_r2": parse_f32("value_r2"),
                "avg_captures": parse_f32("avg_captures"),
                "avg_cap_ruins": parse_f32("avg_cap_ruins"),
                "avg_cap_villages": parse_f32("avg_cap_villages"),
                "avg_cap_cities": parse_f32("avg_cap_cities"),
                "avg_cap_capitals": parse_f32("avg_cap_capitals"),
                "avg_harvests": parse_f32("avg_harvests"),
                "avg_builds": parse_f32("avg_builds"),
                "avg_research": parse_f32("avg_research"),
                "avg_attacks": parse_f32("avg_attacks"),
                "avg_ability": parse_f32("avg_abilities"),
                "avg_kills": parse_f32("avg_kills"),
                "avg_steps": parse_f32("avg_moves"),
                "avg_spt_t10": parse_f32("avg_spt_t10"),
                "avg_spt_t15": parse_f32("avg_spt_t15"),
                "avg_spt_t20": parse_f32("avg_spt_t20"),
                "avg_spt_t25": parse_f32("avg_spt_t25"),
                "avg_spt_t30": parse_f32("avg_spt_t30"),
                "villages_t2c_first": parse_f32("villages_t2c_first"),
                "villages_t2c_first_cond": parse_f32("villages_t2c_first_cond"),
                "villages_first_rate": parse_f32("villages_first_rate"),
                "ruins_t2c_p50": parse_f32("ruins_t2c_p50"),
                "avg_units_spawned": parse_f32("avg_units_spawned"),
                "avg_units_granted": parse_f32("avg_units_granted"),
                "avg_units_lost": parse_f32("avg_units_lost"),
                "avg_giants_made": parse_f32("avg_giants_made"),
                "t2c_2nd_rate": parse_f32("t2c_2nd_rate"),
                "t2c_2nd_turn": parse_f32("t2c_2nd_turn"),
                "t2c_3rd_rate": parse_f32("t2c_3rd_rate"),
                "t2c_3rd_turn": parse_f32("t2c_3rd_turn"),
                "t2c_4th_rate": parse_f32("t2c_4th_rate"),
                "t2c_4th_turn": parse_f32("t2c_4th_turn"),
            });
            // Added outside the macro: `json!` above is at serde's recursion
            // limit, so further keys must go here. Absolute army-composition
            // ratios — no opponent term, so unlike contested counts they can
            // move in mirror self-play.
            if let Some(map) = obj.as_object_mut() {
                for name in [
                    "unit_worth_t15",
                    "unit_worth_t25",
                    "army_stars_per_city_t15",
                    "army_stars_per_city_t25",
                ] {
                    map.insert(name.to_string(), serde_json::json!(parse_ratio(name)));
                }
            }
            metrics.push(obj);
        }
    }

    let len = metrics.len();
    if len > 100 {
        metrics = metrics.into_iter().skip(len - 100).collect();
    }

    Json(serde_json::json!({ "metrics": metrics }))
}

async fn simulate_explorer(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let game = state.game.lock().unwrap();
    let idx = payload
        .get("idx")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(0);

    let (path, revealed) = polyfish::actions::discovery::predict_explorer(&game.state, idx);

    Json(serde_json::json!({
        "path": path,
        "revealed": revealed
    }))
}

async fn simulate_attack(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<Value>,
) -> Json<Value> {
    let game = state.game.lock().unwrap();
    let src = payload
        .get("src")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(0);
    let target = payload
        .get("target")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(0);

    let preview = polyfish::functions::calculate_combat_preview(&game.state, src, target);

    match preview {
        Some(p) => Json(serde_json::to_value(p).unwrap()),
        None => Json(serde_json::json!({ "error": "No valid attack target found" })),
    }
}

async fn save_game(State(state): State<Arc<AppState>>, body: Option<Json<Value>>) -> Json<Value> {
    let mut game = state.game.lock().unwrap();

    // If we received a state in the body, try to ingest it
    if let Some(Json(_val)) = body {
        match serde_json::from_value::<polyfish::states::GameState>(_val) {
            Ok(new_state) => {
                game.state = new_state;
                game.post_load();
                println!("✅ Ingested GameState from request body");
            }
            Err(e) => {
                return Json(serde_json::json!({
                    "status": "error",
                    "message": format!("Failed to parse GameState: {}", e)
                }));
            }
        }
    }

    let json = serde_json::to_string_pretty(&game.state).unwrap();
    std::fs::write("saved_state.json", json).expect("Failed to write saved_state.json");

    Json(serde_json::json!({
        "status": "success",
        "message": "Game state saved to saved_state.json"
    }))
}

async fn load_game(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut game = state.game.lock().unwrap();
    let json =
        std::fs::read_to_string("saved_state.json").expect("Failed to read saved_state.json");
    let loaded_state: polyfish::states::GameState =
        serde_json::from_str(&json).expect("Failed to deserialize game state");

    game.state = loaded_state;
    state.goal_script.lock().unwrap().clear();
    state.agents.lock().unwrap().clear();
    game.post_load();

    if let Some(board) = research_web::graphical_snapshot(&game, state.network.is_some()) {
        return Json(board);
    }

    let mut tiles: Vec<_> = game.state.tiles.values().collect();
    tiles.sort_by_key(|t| t.coords.idx);

    let legal_moves: Vec<_> = game
        .legal_moves()
        .iter()
        .map(|m| serialize_move_for_ui(&game.state, m.as_ref()))
        .collect();

    let evaluation = build_evaluation_json(&game.state);

    Json(serde_json::json!({
        "state": {
            "settings": game.state.settings,
            "tiles": tiles,
            "structures": game.state.structures,
            "resources": game.state.resources,
            "tribes": tribes_json_with_max_health(&game.state),
            "leveledStructureTypes": leveled_structure_types_json(),
            "_prediction": game.state._prediction,
            "_messages": game.state._messages,
        },
        "legalMoves": legal_moves,
        "evaluation": evaluation
    }))
}

async fn get_trainer_hint(
    State(state): State<Arc<AppState>>,
    Json(params): Json<StepParams>,
) -> Json<Value> {
    let mut game = state.game.lock().unwrap();

    let network = state.network.as_ref().filter(|_| game.map_size() == 11);
    let (best_move, mcts_analysis_json) = if let Some(net) = network {
        // 1. Use Neural Network (Gumbel MCTS) if available
        use polyfish::ai::brain::Brain;
        use polyfish::ai::eval_server::{Evaluator, InlineEvalHandle};
        let evaluator = Evaluator::Inline(InlineEvalHandle::new(net.clone()));
        let mut brain = Brain::with_backend(
            &evaluator,
            params.iterations,
            polyfish::ai::brain::SearchBackend::Gumbel { k: 16 },
        )
        .with_prior_heuristic_weight(0.1)
        .with_policy_target_q_weight(1.0)
        .with_tree_q_weight(1.0);
        brain.request_trace();
        let (bm, _stats) = brain.think_with_stats(&mut game);
        let mut trace_val = brain
            .take_trace()
            .map(|t| serde_json::to_value(&t).unwrap_or(serde_json::Value::Null))
            .unwrap_or(serde_json::Value::Null);
        if let serde_json::Value::Object(ref mut map) = trace_val {
            map.insert("type".to_string(), serde_json::json!("gumbel"));
        }
        (bm, trace_val)
    } else {
        // 2. Fallback to Heuristic MCTS
        use polyfish::ai::heuristic_mcts::HeuristicMctsAgent;
        let agent = HeuristicMctsAgent::with_exploration(params.iterations, 0.4);
        let (bm, h_analysis) = agent.select_move_with_analysis(&mut game);
        let mut val = serde_json::to_value(&h_analysis).unwrap_or(serde_json::Value::Null);
        if let serde_json::Value::Object(ref mut map) = val {
            map.insert("type".to_string(), serde_json::json!("heuristic"));
        }
        (bm, val)
    };

    // If we used the brain, let's still run a tiny heuristic analysis for the PV/Tree if requested?
    // Actually, let's keep it simple: if Brain is used, we get the move.
    // If the user wants full analysis panels, they use the passive toggle.

    let move_json = best_move.as_ref().map(|m| m.serialize());
    let move_name = best_move
        .as_ref()
        .map(|m| format!("{:?}", m.move_type()))
        .unwrap_or("None".to_string());
    let move_description = best_move
        .as_ref()
        .map(|m| m.describe(&game.state))
        .unwrap_or("No suggestion".to_string());

    Json(serde_json::json!({
        "proposedMove": move_json,
        "moveName": move_name,
        "moveDescription": move_description,
        "mctsAnalysis": mcts_analysis_json,
    }))
}

// === Replay System ===

#[derive(serde::Deserialize)]
struct CheckReplayParams {
    seed: Option<u64>,
    game_name: Option<String>,
    uuid: Option<String>,
}

async fn check_replay_exists(Json(params): Json<CheckReplayParams>) -> Json<Value> {
    let supabase_key = std::env::var("SUPABASE_SERVICE_ROLE_KEY")
        .or_else(|_| std::env::var("SUPABASE_PUBLIC_ANON_KEY"))
        .unwrap_or_default();
    let supabase_url = std::env::var("SUPABASE_URL").unwrap_or_default();

    if supabase_url.is_empty() || supabase_key.is_empty() {
        return Json(serde_json::json!({
            "exists": false,
            "proceed": true,
            "message": "Supabase not configured, proceeding by default"
        }));
    }

    let db_url = if let Some(uuid) = &params.uuid {
        format!(
            "{}/rest/v1/games?uuid=eq.{}&select=id",
            supabase_url.trim_end_matches('/'),
            uuid
        )
    } else if let (Some(seed), Some(name)) = (params.seed, &params.game_name) {
        let safe_game_name = name.replace(" ", "%20");
        format!(
            "{}/rest/v1/games?seed=eq.{}&game_name=eq.{}&select=id",
            supabase_url.trim_end_matches('/'),
            seed,
            safe_game_name
        )
    } else {
        return Json(serde_json::json!({
            "exists": false,
            "proceed": true,
            "message": "Neither uuid nor seed/game_name provided"
        }));
    };

    let client = reqwest::Client::new();
    let req = client
        .get(&db_url)
        .header("apikey", &supabase_key)
        .header("Authorization", format!("Bearer {}", supabase_key));

    match req.send().await {
        Ok(res) => match res.json::<serde_json::Value>().await {
            Ok(json_val) => {
                let exists = json_val
                    .as_array()
                    .map(|arr| !arr.is_empty())
                    .unwrap_or(false);
                let check_id = if let Some(u) = &params.uuid {
                    format!("uuid='{}'", u)
                } else {
                    format!("seed={:?}, name={:?}", params.seed, params.game_name)
                };
                println!("🔍 Replay check {}: exists={}", check_id, exists);
                Json(serde_json::json!({
                    "exists": exists,
                    "proceed": !exists
                }))
            }
            Err(e) => {
                println!("❌ Supabase check parse error: {}", e);
                Json(serde_json::json!({
                    "exists": false,
                    "proceed": true,
                    "message": format!("Parse error: {}", e)
                }))
            }
        },
        Err(e) => {
            println!("❌ Supabase check network error: {}", e);
            Json(serde_json::json!({
                "exists": false,
                "proceed": true,
                "message": format!("Network error: {}", e)
            }))
        }
    }
}

fn sanitize_storage_key(name: &str) -> String {
    let mut result = String::new();
    let mut last_was_dash = false;
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            result.push(c.to_ascii_lowercase());
            last_was_dash = false;
        } else {
            if !last_was_dash && !result.is_empty() {
                result.push('-');
                last_was_dash = true;
            }
        }
    }
    result.trim_matches('-').to_string()
}

async fn save_replay_endpoint(
    State(_state): State<Arc<AppState>>,
    body: Json<Value>,
) -> Json<Value> {
    let replay: Replay = match serde_json::from_value(body.0.clone()) {
        Ok(replay) => replay,
        Err(error) => {
            return replay_error_json(format!("Replay must use canonical schema v1: {error}"));
        }
    };
    if let Err(error) = ReplayExecutor::execute(&replay) {
        return replay_error_json(error);
    }
    // Create replays directory if not exists
    let _ = std::fs::create_dir_all("replays");

    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    let (filename, content) = {
        let game_name = replay
            .metadata
            .game_id
            .as_deref()
            .filter(|name| !name.is_empty())
            .unwrap_or(&replay.initial_state.settings.game_name);
        let seed = replay.initial_state.initial_seed;

        let supabase_key = std::env::var("SUPABASE_SERVICE_ROLE_KEY")
            .or_else(|_| std::env::var("SUPABASE_PUBLIC_ANON_KEY"))
            .unwrap_or_default();
        let supabase_url = std::env::var("SUPABASE_URL").unwrap_or_default();

        if !supabase_url.is_empty() && !supabase_key.is_empty() {
            let client = reqwest::Client::new();

            let db_url = if let Some(uuid) = replay
                .metadata
                .game_id
                .as_deref()
                .filter(|uuid| !uuid.is_empty())
            {
                format!(
                    "{}/rest/v1/games?uuid=eq.{}&select=id",
                    supabase_url.trim_end_matches('/'),
                    uuid
                )
            } else {
                let safe_game_name = game_name.replace(" ", "%20");
                format!(
                    "{}/rest/v1/games?seed=eq.{}&game_name=eq.{}&select=id",
                    supabase_url.trim_end_matches('/'),
                    seed,
                    safe_game_name
                )
            };

            let req = client
                .get(&db_url)
                .header("apikey", &supabase_key)
                .header("Authorization", format!("Bearer {}", supabase_key));

            if let Ok(res) = req.send().await {
                if let Ok(json) = res.json::<serde_json::Value>().await {
                    if let Some(arr) = json.as_array() {
                        if !arr.is_empty() {
                            println!(
                                "⚠️ Rejected duplicate game (UUID or Seed/Name): {}",
                                game_name
                            );
                            return Json(serde_json::json!({
                                "status": "error",
                                "message": "Duplicate game found"
                            }));
                        }
                    }
                }
            }

            // Record does not exist, upload to Supabase Storage directly!
            let bucket_name =
                std::env::var("SUPABASE_STORAGE_BUCKET").unwrap_or_else(|_| "games".to_string());
            let file_name = format!(
                "{}_{}.replay.json",
                sanitize_storage_key(game_name),
                timestamp
            );
            let storage_url = format!(
                "{}/storage/v1/object/{}/{}",
                supabase_url.trim_end_matches('/'),
                bucket_name,
                file_name
            );

            let upload_req = client
                .post(&storage_url)
                .header("apikey", &supabase_key)
                .header("Authorization", format!("Bearer {}", supabase_key))
                .header("Content-Type", "application/json")
                .body(serde_json::to_string(&replay).unwrap_or_default());

            match upload_req.send().await {
                Ok(res) => {
                    if !res.status().is_success() {
                        let err_text = res.text().await.unwrap_or_default();
                        println!("❌ Supabase Storage Upload Failed: {}", err_text);
                        return Json(serde_json::json!({
                            "status": "error",
                            "message": format!("Supabase Storage upload failed: {}", err_text)
                        }));
                    }
                }
                Err(e) => {
                    println!("❌ Supabase Storage Network Error: {}", e);
                    return Json(serde_json::json!({
                        "status": "error",
                        "message": format!("Supabase Storage network error: {}", e)
                    }));
                }
            }

            // Insert record into games table to prevent future duplicates
            let insert_url = format!("{}/rest/v1/games", supabase_url.trim_end_matches('/'));

            // Extract UUID if present (from the root of the serialized replay)
            let uuid_val = replay.metadata.game_id.clone().unwrap_or_default();
            let mut insert_payload = serde_json::json!({
                "seed": seed,
                "game_name": game_name,
                "storage_path": file_name,
                "verified": false
            });
            if !uuid_val.is_empty() {
                insert_payload
                    .as_object_mut()
                    .unwrap()
                    .insert("uuid".into(), serde_json::json!(uuid_val));
            }

            let insert_req = client
                .post(&insert_url)
                .header("apikey", &supabase_key)
                .header("Authorization", format!("Bearer {}", supabase_key))
                .header("Content-Type", "application/json")
                .header("Prefer", "return=minimal")
                .json(&insert_payload);

            match insert_req.send().await {
                Ok(res) => {
                    if !res.status().is_success() {
                        let err_text = res.text().await.unwrap_or_default();
                        println!("❌ Supabase DB Insert Failed: {}", err_text);
                        return Json(serde_json::json!({
                            "status": "error",
                            "message": format!("Supabase DB insert failed: {}", err_text)
                        }));
                    }
                }
                Err(e) => {
                    println!("❌ Supabase DB Network Error: {}", e);
                }
            }

            println!("✅ Successfully uploaded {} to Supabase Storage", game_name);
            return Json(serde_json::json!({
                "status": "success",
                "message": format!("Replay uploaded to Supabase Storage bucket '{}'", bucket_name),
                "filename": file_name
            }));
        }

        println!(
            "✅ Received {} Replay data from mod (Saved Locally)",
            game_name
        );
        (
            format!(
                "replays/{}_{}.json",
                sanitize_storage_key(game_name),
                timestamp
            ),
            serde_json::to_string_pretty(&replay).unwrap(),
        )
    };

    match std::fs::write(&filename, content) {
        Ok(_) => Json(serde_json::json!({
            "status": "success",
            "message": format!("Replay saved locally to {}", filename),
            "filename": filename
        })),
        Err(e) => Json(serde_json::json!({
            "status": "error",
            "message": format!("Failed to save replay locally: {}", e)
        })),
    }
}

// instead of saving to the db, save to /replays
async fn save_replay_local_endpoint(
    State(_state): State<Arc<AppState>>,
    body: Json<Value>,
) -> Json<Value> {
    let replay: Replay = match serde_json::from_value(body.0.clone()) {
        Ok(replay) => replay,
        Err(error) => {
            return replay_error_json(format!("Replay must use canonical schema v1: {error}"));
        }
    };
    if let Err(error) = ReplayExecutor::execute(&replay) {
        return replay_error_json(error);
    }
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    let game_name = replay
        .metadata
        .game_id
        .as_deref()
        .filter(|name| !name.is_empty())
        .unwrap_or(&replay.initial_state.settings.game_name);

    let filename = format!(
        "replays/{}_{}.replay.json",
                sanitize_storage_key(game_name),
                timestamp
    );
    let content = serde_json::to_string_pretty(&replay).unwrap();

    println!("✅ Successfully saved {} to Local Storage", game_name);

    match std::fs::write(&filename, content) {
        Ok(_) => Json(serde_json::json!({
            "status": "success",
            "message": format!("Replay saved locally to {}", filename),
            "filename": filename
        })),
        Err(e) => Json(serde_json::json!({
            "status": "error",
            "message": format!("Failed to save replay locally: {}", e)
        })),
    }
}

/// Flatten a `{turns: [{turn, players:[{playerId, commands:[...]}]}]}` recording
/// into a single play-ordered move list (turn order, then playerId order) —
/// mirrors flattenTurns() in the frontend and the historical play order.
fn flatten_turns(turns: &serde_json::Value) -> Vec<serde_json::Value> {
    let mut moves = Vec::new();
    if let Some(arr) = turns.as_array() {
        for turn in arr {
            let mut players: Vec<&serde_json::Value> = turn
                .get("players")
                .and_then(|p| p.as_array())
                .map(|a| a.iter().collect())
                .unwrap_or_default();
            players.sort_by_key(|p| p.get("playerId").and_then(|v| v.as_i64()).unwrap_or(0));
            for pl in players {
                if let Some(cmds) = pl.get("commands").and_then(|c| c.as_array()) {
                    moves.extend(cmds.iter().cloned());
                }
            }
        }
    }
    moves
}

/// Parse a replay file into (state, play-ordered move history). Accepts
/// `{gameState, turns}` self-play/mod recordings (gameState = the exact initial
/// map, moves live in `turns`) and bare GameState saves (moves in `history`).
fn parse_replay_playback(
    json: &str,
) -> Result<(polyfish::states::GameState, Vec<serde_json::Value>), String> {
    let val: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    if val.get("gameState").map(|g| g.is_object()).unwrap_or(false) {
        let state: polyfish::states::GameState =
            serde_json::from_value(val["gameState"].clone()).map_err(|e| e.to_string())?;
        let history = flatten_turns(&val["turns"]);
        Ok((state, history))
    } else {
        let state: polyfish::states::GameState =
            serde_json::from_value(val).map_err(|e| e.to_string())?;
        let history = state._history.clone();
        Ok((state, history))
    }
}

#[derive(serde::Deserialize)]
struct LoadReplayParams {
    filename: String,
}

async fn load_replay_endpoint(
    State(state): State<Arc<AppState>>,
    Json(params): Json<LoadReplayParams>,
) -> Json<Value> {
    let mut game = state.game.lock().unwrap();

    // Security check: block path traversal, including a `..` component
    // buried inside a nested subfolder path (e.g. "sub/../../etc/passwd").
    if params.filename.contains("..") {
        return Json(serde_json::json!({ "status": "error", "message": "Invalid filename" }));
    }
    let path = std::path::PathBuf::from("replays").join(requested);
    let replay = match load_replay(&path) {
        Ok(replay) => replay,
        Err(error) => return replay_error_json(error),
    };
    install_replay(&state, replay, path.display().to_string())
}

    match std::fs::read_to_string(&path) {
        Ok(json) => match parse_replay_playback(&json) {
            Ok((mut loaded_state, history)) => {
                loaded_state._history = history;
                // A bare-GameState save (parse_replay_playback's non-gameState branch)
                // can carry _messages from whatever move was last applied before it was
                // saved — stale here, since no move has been (re-)applied yet on load.
                // Without this the replay viewer's toast would fire on initial load.
                loaded_state._messages.clear();
                game.state = loaded_state;
                game.post_load();

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReplayStateParams {
    command_index: usize,
}

                let legal_moves: Vec<_> =
                    game
                        .legal_moves()
                        .iter()
                        .map(|m| serialize_move_for_ui(&game.state, m.as_ref()))
                        .collect();

                let evaluation = build_evaluation_json(&game.state);

                Json(serde_json::json!({
                    "status": "success",
                    "filename": path,
                    "state": {
                        "settings": game.state.settings,
                        "tiles": tiles,
                        "structures": game.state.structures,
                        "resources": game.state.resources,
                        "tribes": tribes_json_with_max_health(&game.state),
                        "leveledStructureTypes": leveled_structure_types_json(),
                        "_prediction": game.state._prediction,
                        "_messages": game.state._messages,
                        "history": game.state._history,
                    },
                    "legalMoves": legal_moves,
                    "evaluation": evaluation
                }))
            }
            Err(e) => Json(
                serde_json::json!({ "status": "error", "message": format!("Failed to parse replay: {}", e) }),
            ),
        },
        Err(e) => Json(
            serde_json::json!({ "status": "error", "message": format!("Failed to read replay file: {}", e) }),
        ),
    }
    Json(replay_playback_json(playback, None))
}

fn install_replay(state: &Arc<AppState>, replay: Replay, filename: String) -> Json<Value> {
    // Loading is deliberately strict: execute every command once so malformed
    // or desynchronised files fail before the UI enters replay mode.
    if let Err(error) = ReplayExecutor::execute(&replay) {
        return replay_error_json(error);
    }
    let playback = match ReplayPlayback::new(replay) {
        Ok(playback) => playback,
        Err(error) => return replay_error_json(error),
    };
    let response = replay_playback_json(&playback, Some(&filename));
    *state.replay.lock().unwrap() = Some(playback);
    Json(response)
}

fn replay_error_json(error: impl std::fmt::Display) -> Json<Value> {
    Json(serde_json::json!({ "status": "error", "message": error.to_string() }))
}

fn replay_playback_json(playback: &ReplayPlayback, filename: Option<&str>) -> Value {
    let game = playback.game();
    let mut tiles: Vec<_> = game.state.tiles.values().collect();
    tiles.sort_by_key(|tile| tile.coords.idx);
    serde_json::json!({
        "mapLabel": polyfish::research::map_type_label(game.state.settings.map_type),
        "status": "success",
        "filename": filename,
        "cursor": playback.cursor(),
        "totalCommands": playback.total_commands(),
        "context": playback.context(),
        "currentCommand": playback.current_command(),
        "metadata": playback.replay().metadata,
        "result": playback.replay().result,
        "state": {
            "settings": game.state.settings,
            "tiles": tiles,
            "structures": game.state.structures,
            "resources": game.state.resources,
            "tribes": tribes_json_with_max_health(&game.state),
            "_prediction": game.state._prediction,
            "_messages": game.state._messages,
        },
        "evaluation": build_evaluation_json(&game.state),
    })
}

#[derive(serde::Deserialize)]
struct LoadInitialParams {
    id: String,
}

async fn load_initial_endpoint(
    State(state): State<Arc<AppState>>,
    Json(params): Json<LoadInitialParams>,
) -> Json<Value> {
    let mut game = state.game.lock().unwrap();

    // Sanitize ID (simple alphanumeric check)
    if !params.id.chars().all(|c| c.is_alphanumeric() || c == '-') {
        return Json(serde_json::json!({ "status": "error", "message": "Invalid Game ID format" }));
    }

    // Construct path: ../src/scraper/data/training-data/{id}.initial.json
    // We are running from polyfish-rs/
    let path = format!(
        "../src/scraper/data/training-data/{}.initial.json",
        params.id
    );

    match std::fs::read_to_string(&path) {
        Ok(json) => {
            let mut root: Value = serde_json::from_str(&json).unwrap_or_default();

            // --- FIXUP LOGIC START ---
            let tile_count = root["tiles"].as_object().map(|o| o.len()).unwrap_or(0);
            let map_size = (tile_count as f64).sqrt() as i32;
            let tribe_count = root["tribes"].as_object().map(|o| o.len()).unwrap_or(2);

            // Missing fields
            if let Some(obj) = root.as_object_mut() {
                if !obj.contains_key("settings") {
                    obj.insert("settings".into(), serde_json::json!({}));
                }
                let settings = obj.get_mut("settings").unwrap().as_object_mut().unwrap();
                // Ensure critical settings exist
                if !settings.contains_key("version") {
                    settings.insert("version".into(), serde_json::json!(0));
                }
                if !settings.contains_key("size") {
                    settings.insert("size".into(), serde_json::json!(map_size));
                }
                if !settings.contains_key("turn") {
                    settings.insert("turn".into(), serde_json::json!(0));
                } else if settings["turn"].as_i64().unwrap_or(0) == 0 {
                    settings.insert("turn".into(), serde_json::json!(0));
                }
                //if !settings.contains_key("currentPlayerTurnId") {
                // override to make sure p1 always starts
                settings.insert("currentPlayerTurnId".into(), serde_json::json!(1));
                //}
                // Add fields stripped by scraper
                if !settings.contains_key("_areYouSure") {
                    settings.insert("_areYouSure".into(), serde_json::json!(false));
                }
                if !settings.contains_key("_gameOver") {
                    settings.insert("_gameOver".into(), serde_json::json!(false));
                }
                if !settings.contains_key("_fow") {
                    settings.insert("_fow".into(), serde_json::json!(true));
                }
                if !settings.contains_key("_lastPlayerTurnId") {
                    // Tribe ids start at 1
                    settings.insert("_lastPlayerTurnId".into(), serde_json::json!(1));
                }
                if !settings.contains_key("_recentMoves") {
                    settings.insert("_recentMoves".into(), serde_json::json!([]));
                }
                if !settings.contains_key("_maxTribeCount") {
                    settings.insert("_maxTribeCount".into(), serde_json::json!(tribe_count));
                }
            }

            // Fix cities: inject missing "id" field (equal to tileIndex)
            if let Some(tribes) = root["tribes"].as_object_mut() {
                for (_, tribe) in tribes.iter_mut() {
                    if let Some(cities) = tribe["cities"].as_array_mut() {
                        for city in cities {
                            if let Some(city_obj) = city.as_object_mut() {
                                if !city_obj.contains_key("id") {
                                    if let Some(tid) = city_obj.get("tileIndex") {
                                        city_obj.insert("id".into(), tid.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Recursive function to fix [x, y] coordinates into [x, y, idx]
            fn fix_coords(val: &mut Value, map_size: i32) {
                match val {
                    Value::Array(arr) => {
                        if arr.len() == 2 && arr[0].is_number() && arr[1].is_number() {
                            let x = arr[0].as_i64().unwrap_or(0) as i32;
                            let y = arr[1].as_i64().unwrap_or(0) as i32;
                            let idx = y * map_size + x;
                            arr.push(serde_json::json!(idx));
                        } else {
                            for item in arr {
                                fix_coords(item, map_size);
                            }
                        }
                    }
                    Value::Object(obj) => {
                        for (_, v) in obj.iter_mut() {
                            fix_coords(v, map_size);
                        }
                    }
                    _ => {}
                }
            }

            fix_coords(&mut root, map_size);

            match Game::from_json(&serde_json::to_string(&root).unwrap()) {
                Ok(new_game) => {
                    game.state = new_game.state;
                    game.post_load();

                    let mut tiles: Vec<_> = game.state.tiles.values().collect();
                    tiles.sort_by_key(|t| t.coords.idx);
                    let legal_moves: Vec<_> =
                        game
                        .legal_moves()
                        .iter()
                        .map(|m| serialize_move_for_ui(&game.state, m.as_ref()))
                        .collect();
                    let evaluation = build_evaluation_json(&game.state);

                    let moves_path =
                        format!("../src/scraper/data/training-data/{}.moves.json", params.id);
                    let recorded_moves = std::fs::read_to_string(&moves_path)
                        .ok()
                        .and_then(|m| serde_json::from_str::<Value>(&m).ok())
                        .unwrap_or(serde_json::json!([]));

                    Json(serde_json::json!({
                        "status": "success",
                        "recordedMoves": recorded_moves,
                        "state": {
                            "settings": game.state.settings,
                            "tiles": tiles,
                            "structures": game.state.structures,
                            "resources": game.state.resources,
                            "tribes": tribes_json_with_max_health(&game.state),
                            "leveledStructureTypes": leveled_structure_types_json(),
                            "_prediction": game.state._prediction,
                            "_messages": game.state._messages,
                        },
                        "legalMoves": legal_moves,
                        "evaluation": evaluation
                    }))
                }
                Err(e) => Json(serde_json::json!({
                   "status": "error",
                   "message": format!("Failed to parse initial state: {}", e)
                })),
            }
        }
        Err(e) => Json(serde_json::json!({
            "status": "error",
            "message": format!("Failed to read file {}: {}", path, e)
        })),
    }
}

#[derive(serde::Deserialize)]
struct AnalyzeReplayParams {
    filename: String,
    step_index: usize,
    iterations: usize,
}

async fn analyze_replay_step(
    State(state): State<Arc<AppState>>,
    Json(params): Json<AnalyzeReplayParams>,
) -> Json<Value> {
    if !state.network.is_some() {
        return Json(serde_json::json!({
            "status": "error",
            "message": "No trained network available"
        }));
    }

    // 1. Load the replay file to get initial seed and history
    let path = if params.filename.starts_with("replays/") {
        params.filename.clone()
    } else {
        format!("replays/{}", params.filename)
    };

    let (replay_state, history): (polyfish::states::GameState, Vec<serde_json::Value>) =
        match std::fs::read_to_string(&path) {
            Ok(json) => match parse_replay_playback(&json) {
                Ok(x) => x,
                Err(e) => {
                    eprintln!("❌ [replay] {}: failed to parse replay: {}", path, e);
                    return Json(
                        serde_json::json!({ "error": format!("Failed to parse replay: {}", e) }),
                    );
                }
            },
            Err(e) => {
                eprintln!("❌ [replay] {}: failed to load replay: {}", path, e);
                return Json(serde_json::json!({ "error": format!("Failed to load replay: {}", e) }));
            }
        };

    if history.len() <= params.step_index {
        eprintln!(
            "❌ [replay] {}: step index {} out of bounds (history len {})",
            path,
            params.step_index,
            history.len()
        );
        return Json(serde_json::json!({ "error": "Step index out of bounds" }));
    }

    // 2. Start from the recording's OWN initial map when it carries one (turn 0):
    //    self-play/mod recordings store the exact starting board, so replaying the
    //    moves onto it is byte-exact — no seed-regeneration resource mismatch. Only
    //    fall back to regenerating from the seed for legacy mid-game saves (turn > 0).
    let mut game = Game::new();
    if replay_state.settings.turn == 0 {
        game.state = replay_state.clone();
        game.post_load();
    } else {
        let mut map_settings = MapGenSettings::default();
        map_settings.size = match replay_state.settings.size {
            11 => polyfish::types::MapSize::Tiny,
            13 => polyfish::types::MapSize::Small,
            16 => polyfish::types::MapSize::Normal,
            24 => polyfish::types::MapSize::Large,
            32 => polyfish::types::MapSize::Huge,
            90 => polyfish::types::MapSize::Massive,
            _ => polyfish::types::MapSize::Normal,
        };
        map_settings.seed = replay_state.initial_seed;
        map_settings.map_type = replay_state.settings.map_type;
        let mut sorted_tribes: Vec<_> = replay_state.tribes.values().collect();
        sorted_tribes.sort_by_key(|t| t.id);
        map_settings.tribes = sorted_tribes.iter().map(|t| t.tribe_type).collect();
        let initial_state = generate(map_settings);
        game.state = initial_state;
        game.state.initial_seed = replay_state.initial_seed;
        game.post_load();
    }

    // Turn on reward/tech/ruin message logging so the replay viewer can show
    // a toast for the last-applied move; cleared per-iteration below so only
    // the final move's messages survive to the response.
    game.state.settings._verbose = true;
    game.state._messages.clear();

    // 3. Replay moves up to step_index (exclusive? or inclusive? let's say we want to analyze the state BEFORE turn step_index is played)
    // Wait, if we want to compare "User Move vs AI Move", we need the state *before* the user made the move at step_index.
    // So we replay moves 0 to step_index - 1.

    for i in 0..params.step_index {
        if i >= history.len() {
            break;
        }

        let move_json = &history[i];

        // Reset per-iteration so _messages ends up holding only the
        // last-applied move's output, not the whole replay's history.
        game.state._messages.clear();

        // We need to parse this JSON back into a Box<dyn Move>
        // Use a matching logic similar to manual_step... logic duplication is confusing.
        // Better way: Implement Game::deserialize_move?
        // For now, let's copy the deserialization logic or create a helper.
        // Actually, since we only need to play it, we can identify it from legal moves if it matches?
        // But some moves (like Build) have parameters that legal_moves might not fully capture if they are identical?
        // Actually, `legal_moves` generates all distinct moves. We can find the one that matches the JSON.

        // Find matching move in legal moves
        let legal = game.legal_moves();
        let mut found = false;

        // serialized form comparison
        for m in legal {
            if m.serialize() == *move_json {
                game.play_move(m.as_ref());
                found = true;
                break;
            }
        }

        if !found {
            let legal_serialized: Vec<String> = game
                .legal_moves()
                .iter()
                .map(|m| m.serialize().to_string())
                .collect();
            eprintln!(
                "❌ [replay] {}: move desync at step {} (turn {}, current player {}). \
                 Recorded move not in legal set.\n   recorded: {}\n   {} legal moves: {}",
                path,
                i,
                game.state.settings.turn,
                game.state.settings.current_player_turn_id,
                move_json,
                legal_serialized.len(),
                legal_serialized.join(", ")
            );
            return Json(serde_json::json!({
                "error": format!(
                    "Failed to replay move at step {} (turn {}, player {}): recorded move not in legal set. Recorded: {}",
                    i, game.state.settings.turn, game.state.settings.current_player_turn_id, move_json
                ),
                "stepIndex": i,
                "recordedMove": move_json,
                "legalMoves": legal_serialized,
            }));
        }
    }

    // Snapshot the replayed move's messages, then turn _verbose off before search:
    // MCTS simulates moves via execute()+undo, and the undo side of a message push
    // is a no-op (see reward.rs/structure.rs/research.rs), so a live _verbose flag
    // during tree search would leak every simulated tech/reward pick into
    // _messages, not just the one real move that was just replayed. auto_step()
    // guards its own search call the same way.
    let last_move_messages = game.state._messages.clone();
    game.state.settings._verbose = false;

    // 4. Now game is at the state just before the user played history[step_index]
    // Run MCTS analysis
    use polyfish::ai::eval_server::{Evaluator, InlineEvalHandle};
    use polyfish::ai::mcts_zero::ZeroMctsAgent;
    let evaluator = Evaluator::Inline(InlineEvalHandle::new(state.network.as_ref().unwrap().clone()));
    let agent = ZeroMctsAgent::new(&evaluator, params.iterations);
    let (best_move, mcts_analysis) = agent.select_move_with_stats(&mut game);

    let ai_move_json = best_move.as_ref().map(|m: &Box<dyn polyfish::moves::Move>| m.serialize());
    let ai_move_desc = best_move
        .as_ref()
        .map(|m: &Box<dyn polyfish::moves::Move>| m.describe(&game.state))
        .unwrap_or("None".to_string());

    // User's actual move
    let user_move_json = &history[params.step_index];
    // Find desc for user move
    let legal = game.legal_moves();
    let mut user_move_desc = "Unknown Move".to_string();
    for m in legal {
        if m.serialize() == *user_move_json {
            user_move_desc = m.describe(&game.state);
            break;
        }
    }

    // Build state for frontend
    let mut tiles: Vec<_> = game.state.tiles.values().collect();
    tiles.sort_by_key(|t| t.coords.idx);

    Json(serde_json::json!({
        "stepIndex": params.step_index,
        "state": {
            "settings": game.state.settings,
            "tiles": tiles,
            "structures": game.state.structures,
            "resources": game.state.resources,
            "tribes": tribes_json_with_max_health(&game.state),
            "leveledStructureTypes": leveled_structure_types_json(),
            "_prediction": game.state._prediction,
            "_messages": last_move_messages,
        },
        "userMove": {
            "json": user_move_json,
            "description": user_move_desc
        },
        "aiMove": {
            "json": ai_move_json,
            "description": ai_move_desc
        },
        "mctsAnalysis": mcts_analysis,
        "evaluation": build_evaluation_json(&game.state)
    }))
}

async fn list_initial_endpoint() -> Json<Value> {
    let path = "../src/scraper/data/training-data/";
    let mut files = Vec::new();

    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            if let Ok(name) = entry.file_name().into_string() {
                if name.ends_with(".initial.json") {
                    let id = name.replace(".initial.json", "");
                    files.push(id);
                }
            }
        }
    }

    files.sort();

    Json(serde_json::json!({
        "status": "success",
        "files": files
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sanitize_storage_key() {
        assert_eq!(
            sanitize_storage_key("The Winter of Love"),
            "the-winter-of-love"
        );
        assert_eq!(
            sanitize_storage_key("game-4-(yădakk-qualifiers-"),
            "game-4-y-dakk-qualifiers"
        );
        assert_eq!(sanitize_storage_key("Hello World!!!"), "hello-world");
        assert_eq!(
            sanitize_storage_key("---Multiple---Dashes---"),
            "multiple-dashes"
        );
        assert_eq!(sanitize_storage_key("UPPER_case_123"), "upper_case_123");
        assert_eq!(sanitize_storage_key(""), "");
        assert_eq!(sanitize_storage_key("!@#$%^&*()"), "");
    }
}

async fn get_cpu_usage() -> Json<Value> {
    fn read_cpu() -> Vec<(f64, f64)> {
        let mut cores = Vec::new();
        if let Ok(stat) = std::fs::read_to_string("/proc/stat") {
            for line in stat.lines().filter(|l| l.starts_with("cpu")) {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() > 7 {
                    let user: f64 = parts[1].parse().unwrap_or(0.0);
                    let nice: f64 = parts[2].parse().unwrap_or(0.0);
                    let system: f64 = parts[3].parse().unwrap_or(0.0);
                    let idle: f64 = parts[4].parse().unwrap_or(0.0);
                    let iowait: f64 = parts[5].parse().unwrap_or(0.0);
                    let irq: f64 = parts[6].parse().unwrap_or(0.0);
                    let softirq: f64 = parts[7].parse().unwrap_or(0.0);
                    let total = user + nice + system + idle + iowait + irq + softirq;
                    let active = total - idle - iowait;
                    cores.push((active, total));
                }
            }
        }
        cores
    }

    let mut usages = Vec::new();
    let stats1 = read_cpu();
    if !stats1.is_empty() {
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        let stats2 = read_cpu();
        if stats1.len() == stats2.len() {
            for i in 0..stats1.len() {
                let d_active = stats2[i].0 - stats1[i].0;
                let d_total = stats2[i].1 - stats1[i].1;
                let usage = if d_total > 0.0 {
                    (d_active / d_total) * 100.0
                } else {
                    0.0
                };
                usages.push(usage);
            }
        }
    }

    Json(serde_json::json!({ "cores": usages }))
}

/// Columns kept as strings even when they parse as numbers: `run_id` is a unix
/// timestamp the dashboard compares and formats as text.
const CSV_TEXT_COLUMNS: &[&str] = &[
    "run_id",
    "iter_started_at",
    "run_started_at",
    "games_file",
    "match_type",
];

/// Every column of `training_log.csv` verbatim — numbers where the cell parses,
/// null for blanks. Reading the header instead of a fixed struct means a column
/// added to the CSV reaches the dashboard without a change here.
fn training_csv_rows() -> Vec<Value> {
    let content = std::fs::read_to_string("training_log.csv").unwrap_or_default();
    let mut lines = content.lines().filter(|l| !l.trim().is_empty());
    let Some(header) = lines.next() else {
        return Vec::new();
    };
    let headers: Vec<&str> = header.split(',').collect();
    lines
        .filter(|line| line.split(',').count() >= 5)
        .map(|line| {
            let cells: Vec<&str> = line.split(',').collect();
            let row: serde_json::Map<String, Value> = headers
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let cell = cells.get(i).copied().unwrap_or("").trim();
                    let value = if CSV_TEXT_COLUMNS.contains(name) {
                        Value::from(cell)
                    } else if cell.is_empty() {
                        Value::Null
                    } else {
                        cell.parse::<f64>()
                            .map(Value::from)
                            .unwrap_or_else(|_| Value::from(cell))
                    };
                    ((*name).to_string(), value)
                })
                .collect();
            Value::Object(row)
        })
        .collect()
}

async fn api_training_metrics(
    axum::extract::Query(q): axum::extract::Query<polyfish::training_api::RunFilter>,
) -> Json<Value> {
    let rows: Vec<Value> = training_csv_rows()
        .into_iter()
        .filter(|r| {
            q.run
                .as_ref()
                .is_none_or(|id| r.get("run_id").and_then(Value::as_str) == Some(id.as_str()))
        })
        .collect();
    Json(Value::Array(rows))
}

async fn spa_fallback() -> impl axum::response::IntoResponse {
    use axum::response::IntoResponse;
    let index_path = std::path::Path::new("../polyfish-ui/dist/index.html");
    match std::fs::read_to_string(index_path) {
        Ok(html) => axum::response::Html(html).into_response(),
        Err(_) => (axum::http::StatusCode::NOT_FOUND, "index.html not found").into_response(),
    }
}
