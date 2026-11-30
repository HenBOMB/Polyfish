//! Main Game struct
//!
//! This is the primary interface for running the Polytopia simulation.
//! Translated from the TypeScript Game class.

use crate::actions::{
    self, UndoCallback, end_unit_turn, gain_stars, has_effect, start_unit_turn,
    try_discover_other_tribes, try_remove_effect, update_exploration,
};
use crate::coords::Coords;
use crate::functions::{
    get_chebyshev_distance, get_pov_tribe, get_total_production, is_game_over, sync_scores,
};
use crate::illegal_move_log::verbose_sim_failures;
use crate::moves::{Move, MoveExecution, generate_legal_moves};
use crate::settings::has_technology;
use crate::states::*;
use crate::types::*;
use std::fs;
use std::path::Path;

mod decision;
pub use decision::{Action, ActionError, Decision, TurnRotation};

/// Starting owner ID (first player)
pub const STARTING_OWNER_ID: PlayerId = 1;

/// Diagnostic: how many EndTurn edges MCTS actually simulates (i.e. how often
/// search crosses a turn boundary in-tree). Read/reset by self_play's summary.
pub static SIM_END_TURN_EDGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Diagnostic: how many simulated moves failed to execute during MCTS descent.
/// Nonzero means the tree held a move that is illegal in the replayed state —
/// expected fallout of cross-turn tree reuse (a cached child can go stale
/// when real dynamics diverge from the simulated ones it was built under).
/// The search detects and heals this itself (see tests/gumbel_reuse_integrity.rs
/// and `GumbelLeaf::stale_path`); each increment here is a caught-and-recovered
/// event, not a crash or corrupted game.
pub static SIM_MOVE_FAILURES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Tri-state (0 = not yet resolved, 1 = off, 2 = on) so the environment
/// default is read lazily and an explicit `set_adversarial_search` always wins.
static ADVERSARIAL_SEARCH: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether in-tree `EndTurn` hands control to the next player instead of
/// cycling straight back to the mover. Off by default; enable with
/// `POLYFISH_ADVERSARIAL_SEARCH=1` or `set_adversarial_search(true)`.
pub fn adversarial_search() -> bool {
    use std::sync::atomic::Ordering;
    match ADVERSARIAL_SEARCH.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = std::env::var("POLYFISH_ADVERSARIAL_SEARCH")
                .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
                .unwrap_or(false);
            ADVERSARIAL_SEARCH.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// Override the adversarial-search switch for this process. Set it before any
/// search starts; every backend reads it on each in-tree `EndTurn`.
pub fn set_adversarial_search(on: bool) {
    ADVERSARIAL_SEARCH.store(
        if on { 2 } else { 1 },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// The main game controller
///
/// Provides the interface for loading game states, playing moves, and managing turns.
#[derive(Debug)]
pub struct Game {
    pub state: GameState,
}

impl Game {
    /// Create a new game with default state
    pub fn new() -> Self {
        let mut state = GameState::default();
        state.initial_seed = state.settings.seed;
        Self { state }
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut value: serde_json::Value = serde_json::from_str(json)?;
        
        let mut extracted_units = Vec::new();

        // Handle JS map wrapper if it exists (e.g. from raw scraper JSON)
        if let Some(serde_json::Value::Object(mut map)) = value.as_object_mut().and_then(|obj| obj.remove("map")) {
            for key in ["tiles", "structures", "resources"] {
                if let Some(items) = map.remove(key) {
                    let converted = if let Some(arr) = items.as_array() {
                        let mut obj = serde_json::Map::new();
                        for item in arr {
                            let mut item = item.clone();
                            if let Some(item_obj) = item.as_object_mut() {
                                // Extract unit if present
                                if let Some(mut unit_val) = item_obj.remove("unit") {
                                    if let Some(unit_obj) = unit_val.as_object_mut() {
                                        if !unit_obj.contains_key("coords") {
                                            let x = unit_obj.get("x").cloned().unwrap_or(serde_json::json!(0));
                                            let y = unit_obj.get("y").cloned().unwrap_or(serde_json::json!(0));
                                            let idx = unit_obj.get("idx").cloned().unwrap_or(serde_json::json!(0));
                                            unit_obj.insert("coords".to_string(), serde_json::json!({
                                                "x": x,
                                                "y": y,
                                                "idx": idx
                                            }));
                                        }
                                        extracted_units.push(unit_val.clone());
                                    }
                                }

                                // Inject coords if missing
                                if !item_obj.contains_key("coords") {
                                    let x = item_obj.get("x").cloned().unwrap_or(serde_json::json!(0));
                                    let y = item_obj.get("y").cloned().unwrap_or(serde_json::json!(0));
                                    let idx = item_obj.get("idx").cloned().unwrap_or(serde_json::json!(0));
                                    item_obj.insert("coords".to_string(), serde_json::json!({
                                        "x": x,
                                        "y": y,
                                        "idx": idx
                                    }));
                                }
                                if let Some(idx_val) = item_obj.get("idx").and_then(|i| i.as_i64()) {
                                    obj.insert(idx_val.to_string(), item);
                                }
                            }
                        }
                        serde_json::Value::Object(obj)
                    } else {
                        items
                    };
                    if let Some(root_obj) = value.as_object_mut() {
                        root_obj.insert(key.to_string(), converted);
                    }
                }
            }
        }

        // Append extracted units to their respective tribes
        if !extracted_units.is_empty() {
            if let Some(root_obj) = value.as_object_mut() {
                let tribes_val = root_obj.entry("tribes").or_insert_with(|| serde_json::json!({}));
                if let Some(tribes_obj) = tribes_val.as_object_mut() {
                    for unit in extracted_units {
                        if let Some(owner) = unit.get("owner").and_then(|o| o.as_i64()) {
                            let tribe_val = tribes_obj.entry(owner.to_string()).or_insert_with(|| {
                                serde_json::json!({
                                    "id": owner,
                                    "type": 0
                                })
                            });
                            if let Some(tribe_obj) = tribe_val.as_object_mut() {
                                let units_arr = tribe_obj.entry("units").or_insert_with(|| serde_json::json!([]));
                                if let Some(arr) = units_arr.as_array_mut() {
                                    arr.push(unit);
                                }
                            }
                        }
                    }
                }
            }
        }

        let state: GameState = serde_json::from_value(value)?;
        let mut game = Self { state };
        game.post_load();
        Ok(game)
    }

    /// Load game state from a JSON file
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let json = fs::read_to_string(path)?;
        let game = Self::from_json(&json)?;
        Ok(game)
    }

    /// Post-load initialization (visibility, coord indices, etc.)
    pub fn post_load(&mut self) {
        let map_size = self.state.settings.size;

        // 0. Enforce the dense-tiles invariant `TileMap`'s array-index fast
        // path relies on. Mapgen always produces a full size*size grid; a
        // sparse live/replay load or hand-built fixture gets the gaps
        // backfilled with default (unowned, unexplored) tiles instead of
        // leaving them absent.
        let target_len = (map_size * map_size).max(0) as usize;
        let populated_before = self.state.tiles.len();
        if populated_before > 0 && populated_before < target_len {
            eprintln!(
                "post_load: tiles map was sparse ({populated_before}/{target_len} populated) -- filling gaps with default tiles"
            );
        }
        for i in 0..target_len {
            let idx = i as i32;
            self.state.tiles.entry(idx).or_insert_with(|| TileState {
                coords: Coords::from_index(idx, map_size),
                ..Default::default()
            });
        }

        // 1. Compute coord indexes for all tiles
        for (_idx, tile) in self.state.tiles.iter_mut() {
            tile.coords.compute_idx(map_size);
            // if *idx == 147 && tile.owner != 0 {
            //     println!("🐛 Tile 147 is already owned by {}!", tile.owner);
            // }
            if let Some(ref mut rc) = tile.ruling_city_coords {
                rc.compute_idx(map_size);
            }
        }

        // 2. Compute coord indices and scale health for units
        for tribe in self.state.tribes.values_mut() {
            for unit in &mut tribe.units {
                unit.coords.compute_idx(map_size);
                unit.prev_coords.compute_idx(map_size);
                if let Some(ref mut hc) = unit.home_coords {
                    hc.compute_idx(map_size);
                }

                // Set tile unit owner correctly
                if let Some(tile) = self.state.tiles.get_mut(&unit.coords.idx) {
                    tile._unit_owner_id = Some(unit.owner);
                }
            }
            tribe.starting_tile_coords.compute_idx(map_size);
        }

        // 2.5. Backfill stable unit IDs. Idempotent: raises `_next_unit_id`
        // to cover any IDs already present first (so re-running post_load on
        // an already-stamped state never collides), then mints fresh IDs
        // only for units still at the `0` sentinel — mapgen output, loaded
        // JSON, and hand-built test fixtures never route through
        // `spawn_unit`, so this is their only path to a real ID.
        {
            let mut next_id = self.state._next_unit_id;
            for tribe in self.state.tribes.values() {
                for unit in &tribe.units {
                    next_id = next_id.max(unit.id);
                }
            }
            for tribe in self.state.tribes.values_mut() {
                for unit in &mut tribe.units {
                    if unit.id == 0 {
                        next_id += 1;
                        unit.id = next_id;
                    }
                }
            }
            self.state._next_unit_id = next_id;
        }

        // 3. Calculate _territory for cities
        let mut territory_updates = Vec::new();
        for tribe in self.state.tribes.values() {
            for city in &tribe.cities {
                // Radius is the city's own border_size, and the city tile is a
                // member — a fresh city rules its 3x3, nine tiles. This used to
                // hardcode radius 2 and drop the centre, so loading a save
                // silently reshaped every city's territory.
                let territory = crate::functions::get_square_indices(
                    city.idx,
                    city.border_size,
                    map_size,
                )
                    .into_iter()
                    .filter(|&idx| {
                        let Some(tile) = self.state.tiles.get(&idx) else {
                            return false;
                        };
                        if tile.owner != city.owner {
                            return false;
                        }
                        if let Some(ruling_city) = tile.ruling_city_coords {
                            return ruling_city.idx == city.idx;
                        }
                        // Older snapshots may only record the tribe owner.
                        tribe
                            .cities
                            .iter()
                            .min_by_key(|candidate| {
                                (get_chebyshev_distance(idx, candidate.idx, map_size), candidate.idx)
                            })
                            .is_some_and(|nearest| nearest.idx == city.idx)
                    })
                    .collect::<Vec<i32>>();
                territory_updates.push((tribe.id, city.idx, territory));
            }
        }

        for (tribe_id, city_idx, territory) in territory_updates {
            if let Some(tribe) = self.state.tribes.get_mut(&tribe_id) {
                if let Some(city) = tribe.cities.iter_mut().find(|c| c.idx == city_idx) {
                    city._territory = territory;
                }
            }
        }

        // 4. Update initial vision for all tribes
        let old_sure = self.state.settings._are_you_sure;
        self.state.settings._are_you_sure = true;
        let ids: Vec<PlayerId> = self.state.tribes.keys().cloned().collect();
        for id in ids {
            let _ = update_exploration(&mut self.state, id);
        }
        self.state.settings._are_you_sure = old_sure;

        // 5. Update scores (first time)
        sync_scores(&mut self.state);
    }

    /// Serialize game state to JSON
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.state)
    }

    /// Clone the entire game
    pub fn clone_game(&self) -> Self {
        // Deep clone via serialization
        let json = self.to_json().unwrap_or_default();
        Self::from_json(&json).unwrap_or_else(|_| Self::new())
    }

    /// Clone the entire game and obscure hidden information for MCTS simulations.
    /// Under `adversarial_search()` the opponent takes its turns inside this
    /// obscured state, so it plays a belief-state army: only the units, cities
    /// and tiles `pov_id` can currently see.
    pub fn clone_for_mcts(&self, pov_id: PlayerId) -> Self {
        let mut cloned = self.clone(); // Fast direct clone
        cloned.state.obscure_fog(pov_id);

        // `obscure_fog` blanks tiles but leaves every tribe's `explorers` intact,
        // so an in-tree opponent would generate moves against terrain, owners and
        // resources this state has already erased (e.g. a road on its own city,
        // now reading as neutral). Confine its vision to ours.
        if adversarial_search() && cloned.state.settings._fow {
            for tile in cloned.state.tiles.values_mut() {
                if !tile.explorers.contains(&pov_id) {
                    tile.explorers.clear();
                }
            }
        }
        cloned
    }

    /// Clone just the game state
    pub fn clone_state(&self) -> GameState {
        // Deep clone via serialization
        let json = serde_json::to_string(&self.state).unwrap_or_default();
        serde_json::from_str(&json).unwrap_or_default()
    }

    /// Get all legal moves for the current player
    pub fn legal_moves(&self) -> Vec<Box<dyn Move>> {
        generate_legal_moves(&self.state)
    }

    /// Play a sequence of moves by their indices in the legal moves list
    pub fn play_sequence(&mut self, move_indices: &[usize]) -> Vec<UndoCallback> {
        let mut undos = Vec::new();

        for &idx in move_indices {
            let legal = self.legal_moves();
            if idx < legal.len() {
                if let Some(undo) = self.play_generated(legal[idx].as_ref()) {
                    undos.push(undo);
                }
            }
        }

        undos
    }

    pub fn play_move(&mut self, game_move: &dyn Move) -> Option<UndoCallback> {
        self.play(&Action::from_move(game_move).ok()?).ok()
    }

    pub fn simulate_move(&mut self, game_move: &dyn Move) -> Option<UndoCallback> {
        let rotation = if adversarial_search() {
            TurnRotation::NextPlayer
        } else {
            TurnRotation::SamePlayer
        };
        self.simulate(&Action::from_move(game_move).ok()?, rotation).ok()
    }

    pub(crate) fn play_generated(&mut self, game_move: &dyn Move) -> Option<UndoCallback> {
        if self.state.settings._game_over {
            return None;
        }

        self.state.settings._are_you_sure = true;

        let undo = if game_move.move_type() == MoveType::EndTurn {
            let end_undo = self.end_turn();
            let old_recent_moves = std::mem::take(&mut self.state.settings._recent_moves);
            self.state._history.push(game_move.serialize());
            Box::new(move |s: &mut GameState| {
                s._history.pop();
                end_undo(s);
                s.settings._recent_moves = old_recent_moves;
            }) as UndoCallback
        } else if game_move.move_type() == MoveType::Resign {
            let res = game_move
                .execute(&mut self.state, MoveExecution::INTERNAL)
                .unwrap();
            let move_undo = res.undo;
            let end_undo = self.end_turn();
            let old_recent_moves = std::mem::take(&mut self.state.settings._recent_moves);
            self.state._history.push(game_move.serialize());

            Box::new(move |s: &mut GameState| {
                s._history.pop();
                end_undo(s);
                move_undo(s);
                s.settings._recent_moves = old_recent_moves;
            }) as UndoCallback
        } else {
            let result = game_move.execute(&mut self.state, MoveExecution::INTERNAL);
            if let Err(e) = result {
                crate::illegal_move_log::log_illegal_move("play_move", &self.state, game_move, &e);
                eprintln!(
                    "[real game move rejected, NOT applied] [{}]: {}",
                    game_move.describe(&self.state),
                    e
                );
                self.state.settings._are_you_sure = false;
                return None;
            }
            let res = result.unwrap();

            // Try discovering new tribes after the move
            let mut discover_undo: UndoCallback = actions::noop_undo();

            // If FOW is disabled, then preload discoveries
            if self.state.settings._fow {
                discover_undo = try_discover_other_tribes(&mut self.state);
            }

            // Track the move type in recent moves
            self.state
                .settings
                ._recent_moves
                .push(game_move.move_type());

            // Add to history
            self.state._history.push(game_move.serialize());

            // Collect undos
            let move_undo = res.undo;

            Box::new(move |s: &mut GameState| {
                s.settings._recent_moves.pop();
                s._history.pop();
                discover_undo(s);
                move_undo(s);
            }) as UndoCallback
        };

        // Fog memory: record post-move observations (real moves only).
        let mem_undo = crate::memory::observe_all(&mut self.state);

        self.state.settings._are_you_sure = false;

        Some(Box::new(move |s: &mut GameState| {
            mem_undo(s);
            undo(s);
        }))
    }

    /// Simulate a move for MCTS (does NOT set _are_you_sure, preventing exploration)
    ///
    /// This is specifically for MCTS simulations where we don't want to
    /// permanently reveal tiles on the map. `EndTurn` hands control to the next
    /// player under `adversarial_search()`, and skips back to the mover otherwise.
    pub(crate) fn simulate_generated(&mut self, game_move: &dyn Move) -> Option<UndoCallback> {
        self.simulate_generated_with_rotation(game_move, None)
    }

    fn simulate_generated_with_rotation(
        &mut self,
        game_move: &dyn Move,
        rotation: Option<TurnRotation>,
    ) -> Option<UndoCallback> {
        if self.state.settings._game_over {
            return None;
        }

        // NOTE: We deliberately do NOT set _are_you_sure = true here
        // This prevents exploration during MCTS simulations

        let undo = if game_move.move_type() == MoveType::EndTurn {
            SIM_END_TURN_EDGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let original_player = self.state.settings.current_player_turn_id;
            let mut undos = Vec::new();

            // End our turn
            undos.push(self.end_turn());
            let old_recent_moves = std::mem::take(&mut self.state.settings._recent_moves);

            // Legacy single-player search: keep ending turns until control is
            // back with the mover, i.e. delete every opponent turn in between.
            let skip_opponents = match rotation {
                Some(mode) => mode == TurnRotation::SamePlayer,
                None => !adversarial_search(),
            };
            if skip_opponents {
                let max_players = 16; // Safety limit to prevent infinite loop
                let mut iterations = 0;
                while self.state.settings.current_player_turn_id != original_player
                    && iterations < max_players
                    && !self.state.settings._game_over
                {
                    undos.push(self.end_turn());
                    iterations += 1;
                }
            }

            // Combine all undos
            Box::new(move |s: &mut GameState| {
                while let Some(undo) = undos.pop() {
                    undo(s);
                }
                s.settings._recent_moves = old_recent_moves;
            }) as UndoCallback
        } else if game_move.move_type() == MoveType::Resign {
            let res = game_move
                .execute(&mut self.state, MoveExecution::INTERNAL)
                .unwrap();
            let move_undo = res.undo;
            let end_undo = self.end_turn();
            let old_recent_moves = std::mem::take(&mut self.state.settings._recent_moves);

            Box::new(move |s: &mut GameState| {
                end_undo(s);
                move_undo(s);
                s.settings._recent_moves = old_recent_moves;
            }) as UndoCallback
        } else {
            let result = game_move.execute(&mut self.state, MoveExecution::INTERNAL);
            if let Err(e) = result {
                SIM_MOVE_FAILURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if verbose_sim_failures() {
                    crate::illegal_move_log::log_illegal_move(
                        "simulate_move",
                        &self.state,
                        game_move,
                        &e,
                    );
                    eprintln!(
                        "[MCTS stale-tree reuse, expected & self-healed — see SIM_MOVE_FAILURES] \
                         cached move no longer legal in replayed state: {}",
                        e
                    );
                }
                return None;
            }
            let res = result.unwrap();

            // Try discovering new tribes after the move (won't actually reveal in simulation)
            let discover_undo = try_discover_other_tribes(&mut self.state);

            // Track the move type in recent moves
            self.state
                .settings
                ._recent_moves
                .push(game_move.move_type());

            // Collect undos
            let move_undo = res.undo;

            Box::new(move |s: &mut GameState| {
                s.settings._recent_moves.pop();
                discover_undo(s);
                move_undo(s);
            }) as UndoCallback
        };

        Some(undo)
    }

    /// End exactly the CURRENT player's turn, once — unlike
    /// `simulate_move(EndTurnMove)`, this does NOT auto-skip past
    /// subsequent players. That auto-skip assumes "I am ending MY OWN turn
    /// and want to fast-forward past every opponent back to me" (the
    /// single-player MCTS default). This primitive instead lets a caller
    /// end one specific player's turn and decide for itself what happens
    /// next — used by the unfreeze-opponent ghost rollout (EXP_ELO_017),
    /// which ends each player's turn individually as it plays a real ghost
    /// turn for them rather than skipping them outright.
    pub fn simulate_single_end_turn(&mut self) -> UndoCallback {
        SIM_END_TURN_EDGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let old_recent_moves = std::mem::take(&mut self.state.settings._recent_moves);
        let end_undo = self.end_turn();
        Box::new(move |s: &mut GameState| {
            end_undo(s);
            s.settings._recent_moves = old_recent_moves;
        }) as UndoCallback
    }

    /// End the current tribe's turn
    ///
    /// This handles:
    /// - Changing to the next alive tribe
    /// - Incrementing turn counter when wrapping around
    /// - Updating visibility for new tribe
    /// - Discovering tribes that moved into view
    /// - Rewarding production stars
    /// - Resetting/updating unit states (frozen, moved, attacked)
    fn end_turn(&mut self) -> UndoCallback {
        let state = &mut self.state;

        // Save old state for undo
        let old_pov = state.settings.current_player_turn_id;
        let old_turn = state.settings.turn;
        let old_last = state.settings._last_player_turn_id;
        let old_game_over = state.settings._game_over;

        // Track all undos in a chain
        let mut undos: Vec<UndoCallback> = Vec::new();

        // === CHANGE TURN === //
        let active_pov = state.settings.current_player_turn_id;

        // Update pacifist turns
        if let Some(tribe) = state.tribes.get_mut(&active_pov) {
            let old_pacifist_turns = tribe.pacifist_turns;
            let old_attacked_this_turn = tribe.attacked_this_turn;
            if tribe.attacked_this_turn {
                tribe.pacifist_turns = 0;
            }
            // Only track if required meditation tech has been unlocked
            else if has_technology(&tribe.tech_vanilla, TechnologyType::Meditation) {
                tribe.pacifist_turns += 1;
            }
            tribe.attacked_this_turn = false;

            undos.push(Box::new(move |s| {
                if let Some(t) = s.tribes.get_mut(&active_pov) {
                    t.pacifist_turns = old_pacifist_turns;
                    t.attacked_this_turn = old_attacked_this_turn;
                }
            }));
        }

        undos.push(actions::process_end_turn_effects(state, active_pov));

        state.settings._last_player_turn_id = active_pov;
        state.settings.current_player_turn_id += 1;

        // Wrap around to first player
        if state.settings.current_player_turn_id > state.settings._max_tribe_count {
            state.settings.current_player_turn_id = STARTING_OWNER_ID;
        }

        // Skip dead/resigned/missing tribes
        loop {
            // Unwrapping to `true` ensures that if a tribe ID doesn't exist in the map
            // (e.g. empty slots up to max_tribe_count), we correctly skip them.
            let should_skip = state
                .tribes
                .get(&state.settings.current_player_turn_id)
                .map(|t| t.killed_turn > 0 || t.resigned_turn > 0)
                .unwrap_or(true);

            if !should_skip {
                break;
            }

            state.settings.current_player_turn_id += 1;
            if state.settings.current_player_turn_id > state.settings._max_tribe_count {
                state.settings.current_player_turn_id = STARTING_OWNER_ID;
            }
        }

        // If we wrapped around to the start, increment turn
        if state.settings.current_player_turn_id == STARTING_OWNER_ID {
            state.settings.turn += 1;
        }

        // Check for game over
        if is_game_over(state) {
            state.settings._game_over = true;
            return Box::new(move |s| {
                for undo in undos.into_iter().rev() {
                    undo(s);
                }
                s.settings._game_over = old_game_over;
                s.settings.current_player_turn_id = old_pov;
                s.settings.turn = old_turn;
                s.settings._last_player_turn_id = old_last;
            });
        }

        // === NEW TRIBE TURN === //

        let new_pov = state.settings.current_player_turn_id;

        // Update exploration for new tribe
        undos.push(update_exploration(state, new_pov));

        // Process start turn effects
        undos.push(actions::process_start_turn_effects(state, new_pov));

        // Try discovering tribes that moved into view
        if state.settings._fow {
            undos.push(try_discover_other_tribes(state));
        }

        // Reward production if not the first turn
        if state.settings.turn > 0 {
            if let Some(tribe) = state.tribes.get(&new_pov) {
                let spt = get_total_production(state, &tribe.cities);
                if spt > 0 {
                    undos.push(gain_stars(state, spt));
                }
            }
        }

        // Update all unit states
        if let Some(tribe) = state.tribes.get(&new_pov) {
            let _unit_count = tribe.units.len();
            let frozen_units: Vec<(usize, bool)> = tribe
                .units
                .iter()
                .enumerate()
                .map(|(i, u)| (i, has_effect(u, UnitEffect::Frozen)))
                .collect();

            for (unit_idx, is_frozen) in frozen_units {
                if is_frozen {
                    // Frozen units get unfrozen but their turn ends
                    undos.push(try_remove_effect(
                        state,
                        new_pov,
                        unit_idx,
                        UnitEffect::Frozen,
                    ));
                    undos.push(end_unit_turn(state, new_pov, unit_idx));
                } else {
                    // Normal units get their turn reset
                    undos.push(start_unit_turn(state, new_pov, unit_idx));

                    // // add debug log
                    // println!(
                    //     "Unit {} started turn",
                    //     state.tribes.get(&new_pov).unwrap().units[unit_idx]
                    //         .coords
                    //         .idx
                    // );

                    // // print attacked and moved
                    // println!(
                    //     "Unit {} attacked: {}, moved: {}",
                    //     state.tribes.get(&new_pov).unwrap().units[unit_idx]
                    //         .coords
                    //         .idx,
                    //     state.tribes.get(&new_pov).unwrap().units[unit_idx].attacked,
                    //     state.tribes.get(&new_pov).unwrap().units[unit_idx].moved
                    // );
                }
            }
        }

        // Create the combined undo callback
        Box::new(move |s| {
            // Undo all collected operations in reverse
            for undo in undos.into_iter().rev() {
                undo(s);
            }

            // Restore turn state
            s.settings._game_over = old_game_over;
            s.settings.current_player_turn_id = old_pov;
            s.settings.turn = old_turn;
            s.settings._last_player_turn_id = old_last;
        })
    }

    // === Convenience accessors === //

    /// Get the current player's tribe
    pub fn current_tribe(&self) -> Option<&TribeState> {
        get_pov_tribe(&self.state)
    }

    /// Check if the game is over
    pub fn is_game_over(&self) -> bool {
        is_game_over(&self.state)
    }

    /// Get the current turn number
    pub fn turn(&self) -> i32 {
        self.state.settings.turn
    }

    /// Get the map size
    pub fn map_size(&self) -> i32 {
        self.state.settings.size
    }

    /// Get current player ID
    pub fn current_player_id(&self) -> PlayerId {
        self.state.settings.current_player_turn_id
    }

    /// Get total tile count
    pub fn tile_count(&self) -> i32 {
        self.state.settings.size * self.state.settings.size
    }
}

impl Default for Game {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Game {
    fn clone(&self) -> Self {
        // Direct clone without JSON serialization
        // This preserves exact state without re-running post_load()

        let cloned = Self {
            state: self.state.clone(),
        };

        cloned
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coords;

    #[test]
    fn test_new_game() {
        let game = Game::new();
        assert_eq!(game.state.settings.turn, 0);
        assert_eq!(game.state.settings.mode, ModeType::Domination);
    }

    #[test]
    fn test_legal_moves_includes_end_turn() {
        let game = Game::new();
        let moves = game.legal_moves();
        assert!(moves.iter().any(|m| m.move_type() == MoveType::EndTurn));
    }

    #[test]
    fn test_clone_game() {
        let game = Game::new();
        let cloned = game.clone_game();
        assert_eq!(game.map_size(), cloned.map_size());
        assert_eq!(game.turn(), cloned.turn());
    }

    #[test]
    fn spawn_unit_mints_distinct_ids() {
        let mut game = Game::new();
        game.state.tribes.insert(1, TribeState::default());
        let _ = crate::actions::units::spawn_unit(&mut game.state, 1, UnitType::Warrior, 10, false);
        let _ = crate::actions::units::spawn_unit(&mut game.state, 1, UnitType::Warrior, 20, false);
        let _ = crate::actions::units::spawn_unit(&mut game.state, 1, UnitType::Warrior, 30, false);
        let ids: Vec<u32> = game.state.tribes[&1].units.iter().map(|u| u.id).collect();
        assert_eq!(ids.len(), 3);
        assert!(ids.iter().all(|&id| id != 0), "no unit should keep the unassigned sentinel: {ids:?}");
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 3, "ids must be pairwise distinct: {ids:?}");
    }

    #[test]
    fn post_load_backfills_zero_ids_without_collision() {
        let mut game = Game::new();
        game.state.settings.size = 11;
        let mut tribe = TribeState::default();
        // One unit already has a real (non-spawn_unit) id, simulating a
        // loaded save; two more sit at the unassigned sentinel, simulating
        // mapgen output / hand-built fixtures.
        let mut existing = UnitState { coords: Coords::from_index(5, 11), ..Default::default() };
        existing.id = 7;
        let mut zero_a = UnitState { coords: Coords::from_index(6, 11), ..Default::default() };
        zero_a.id = 0;
        let mut zero_b = UnitState { coords: Coords::from_index(7, 11), ..Default::default() };
        zero_b.id = 0;
        tribe.units.push(existing);
        tribe.units.push(zero_a);
        tribe.units.push(zero_b);
        game.state.tribes.insert(1, tribe);

        game.post_load();

        let ids: Vec<u32> = game.state.tribes[&1].units.iter().map(|u| u.id).collect();
        assert_eq!(ids[0], 7, "an already-stamped id must survive backfill unchanged");
        assert!(ids[1] != 0 && ids[2] != 0, "sentinel ids must be backfilled: {ids:?}");
        assert!(ids[1] > 7 && ids[2] > 7, "backfilled ids must not collide with the existing 7: {ids:?}");
        assert_ne!(ids[1], ids[2], "backfilled ids must be pairwise distinct: {ids:?}");
    }

    #[test]
    fn post_load_is_idempotent_on_unit_ids() {
        let mut game = Game::new();
        game.state.settings.size = 11;
        let mut tribe = TribeState::default();
        let mut zero = UnitState { coords: Coords::from_index(6, 11), ..Default::default() };
        zero.id = 0;
        tribe.units.push(zero);
        game.state.tribes.insert(1, tribe);

        game.post_load();
        let ids_first: Vec<u32> = game.state.tribes[&1].units.iter().map(|u| u.id).collect();
        game.post_load();
        let ids_second: Vec<u32> = game.state.tribes[&1].units.iter().map(|u| u.id).collect();

        assert_eq!(ids_first, ids_second, "calling post_load twice must not re-stamp or collide");
    }

    #[test]
    fn test_initial_vision() {
        use crate::mapgen::{MapGenSettings, generate};
        let settings = MapGenSettings {
            size: MapSize::Tiny,
            tribes: vec![TribeType::Imperius, TribeType::Bardur],
            ..Default::default()
        };
        let mut game = Game::new();
        game.state = generate(settings);
        game.post_load();

        let p1_explored = game
            .state
            .tiles
            .values()
            .filter(|t| t.explorers.contains(&1))
            .count();
        let p2_explored = game
            .state
            .tiles
            .values()
            .filter(|t| t.explorers.contains(&2))
            .count();

        // Each player should have ~25 tiles explored (radius 2 around capital)
        assert!(
            p1_explored >= 9,
            "P1 should have at least city radius 1 explored"
        );
        assert!(
            p2_explored >= 9,
            "P2 should have at least city radius 1 explored"
        );
    }
}
