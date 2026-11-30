//! Move generation and move types
//!
//! This module contains the Move trait and all move type implementations.

pub mod abilities;
pub mod attack;
pub mod build;
pub mod capture;
pub mod disband;
pub mod harvest;
pub mod recover;
pub mod research;
pub mod reward;
pub mod step;
pub mod summon;
pub mod upgrade;

pub use abilities::*;
pub use attack::AttackMove;
pub use build::BuildMove;
pub use capture::CaptureMove;
pub use disband::DisbandMove;
pub use harvest::HarvestMove;
pub use recover::RecoverMove;
pub use research::ResearchMove;
pub use reward::RewardMove;
pub use step::StepMove;
pub use summon::SummonMove;
pub use upgrade::UpgradeMove;

use crate::actions::UndoCallback;
use crate::functions::{
    adjacent_indices, get_adjacent_indices, get_enemy_at, get_structure_at, get_structure_type_at, get_unit_at,
    UnitIndex,
};
use crate::settings::resources::get_resource_setting;
use crate::settings::{get_unit_setting, has_skill};
use crate::states::*;
use crate::types::*;

/// Result of executing a move
pub struct MoveResult {
    /// Undo callback to reverse the move
    pub undo: UndoCallback,
    /// Optional reward moves generated
    pub rewards: Option<Vec<Box<dyn Move>>>,
}

#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct MoveExecution(());

impl MoveExecution {
    pub(crate) const INTERNAL: Self = Self(());
}

/// A generated game move and its descriptive metadata.
pub trait Move: std::fmt::Debug + Send + Sync + dyn_clone::DynClone {
    /// Get the move type
    fn move_type(&self) -> MoveType;

    #[doc(hidden)]
    fn execute(
        &self,
        state: &mut GameState,
        _: crate::moves::MoveExecution,
    ) -> Result<MoveResult, String>;

    /// Human-readable description
    fn describe(&self, state: &GameState) -> String;

    /// Serialize to JSON for network/storage
    fn serialize(&self) -> serde_json::Value;

    /// Star cost of playing this move, or `None` when it is free.
    /// State-dependent (tech cost scales with city count, ability costs with
    /// game version), which is why it is not part of `serialize()` — that output
    /// is the move-identity key compared against recorded history.
    #[inline]
    fn cost(&self, _state: &GameState) -> Option<i32> {
        None
    }

    // === Policy Composition Helpers ===
    // These methods extract components needed for decomposed policy heads

    /// Get source tile index (for moves with 'from'concept)
    #[inline]
    fn source_idx(&self) -> Result<usize, String> {
        Err(format!("Move {:?} requires source index", self.move_type()))
    }

    /// Get target tile index (for moves with 'to' concept)
    #[inline]
    fn target_idx(&self) -> Result<usize, String> {
        Err(format!("Move {:?} requires target index", self.move_type()))
    }

    /// Get structure type (for Build moves)
    #[inline]
    fn structure_type(&self) -> Result<StructureType, String> {
        Err(format!(
            "Move {:?} requires structure type",
            self.move_type()
        ))
    }

    /// Get unit type (for Summon moves)
    #[inline]
    fn unit_type(&self) -> Result<UnitType, String> {
        Err(format!("Move {:?} requires unit type", self.move_type()))
    }

    fn is_upgrade(&self) -> bool {
        false
    }

    /// Get tech type (for Research moves)
    #[inline]
    fn tech_type(&self) -> Result<TechnologyType, String> {
        Err(format!("Move {:?} requires tech type", self.move_type()))
    }

    /// Get ability type (for Ability moves)
    #[inline]
    fn ability_type(&self) -> Result<AbilityType, String> {
        Err(format!("Move {:?} requires ability type", self.move_type()))
    }

    /// Get reward type (for Reward moves)
    #[inline]
    fn reward_type(&self) -> Result<CityRewardType, String> {
        Err(format!("Move {:?} requires reward type", self.move_type()))
    }
}

/// End turn move
#[derive(Debug, Clone)]
pub struct EndTurnMove;

impl Move for EndTurnMove {
    fn move_type(&self) -> MoveType {
        MoveType::EndTurn
    }

    fn execute(
        &self,
        _state: &mut GameState,
        _: crate::moves::MoveExecution,
    ) -> Result<MoveResult, String> {
        // EndTurn is handled specially in Game::play_move
        Ok(MoveResult {
            undo: Box::new(|_| {}),
            rewards: None,
        })
    }

    fn describe(&self, _state: &GameState) -> String {
        "End Turn".to_string()
    }

    fn serialize(&self) -> serde_json::Value {
        serde_json::json!({ "moveType": MoveType::EndTurn })
    }
}

/// Resign move
#[derive(Debug, Clone)]
pub struct ResignMove;

impl Move for ResignMove {
    fn move_type(&self) -> MoveType {
        MoveType::Resign
    }

    fn execute(
        &self,
        state: &mut GameState,
        _: crate::moves::MoveExecution,
    ) -> Result<MoveResult, String> {
        let pov_id = state.settings.current_player_turn_id;
        let turn = state.settings.turn;
        let mut undos = Vec::new();

        let old_resigned = state
            .tribes
            .get(&pov_id)
            .map(|t| t.resigned_turn)
            .unwrap_or(0);

        if let Some(tribe) = state.tribes.get_mut(&pov_id) {
            tribe.resigned_turn = turn;
        }

        // Remove all units - done after dropping the mutable tribe borrow to avoid conflict
        let unit_count = state
            .tribes
            .get(&pov_id)
            .map(|t| t.units.len())
            .unwrap_or(0);
        for i in (0..unit_count).rev() {
            undos.push(crate::actions::units::remove_unit(
                state, pov_id, i, None, None,
            ));
        }

        undos.push(Box::new(move |s| {
            if let Some(t) = s.tribes.get_mut(&pov_id) {
                t.resigned_turn = old_resigned;
            }
        }));

        Ok(MoveResult {
            undo: crate::actions::chain_undos(undos),
            rewards: None,
        })
    }

    fn describe(&self, _state: &GameState) -> String {
        "Resign".to_string()
    }

    fn serialize(&self) -> serde_json::Value {
        serde_json::json!({ "moveType": MoveType::Resign })
    }
}

/// Generate all legal moves for the current player
pub fn generate_legal_moves(state: &GameState) -> Vec<Box<dyn Move>> {
    let mut moves: Vec<Box<dyn Move>> = Vec::new();
    if state.settings.might_winner.is_some() {
        return moves;
    }

    // let pov_id = state.settings.current_player_turn_id;
    // if let Some(tribe) = state.tribes.get(&pov_id) {
    //     println!("🐛 Player {} has {} stars", pov_id, tribe.stars);
    // }
    crate::moves::reward::generate_reward_moves(state, &mut moves);
    if !moves.is_empty() {
        return moves;
    }

    // EndTurn is always available
    moves.push(Box::new(EndTurnMove));

    let occupied = OccupiedTiles::new(state);
    // 2. Army Moves (Units, Summons, Upgrades)
    generate_unit_moves(state, &occupied, &mut moves);
    generate_non_army_with_occupancy(state, &occupied, &mut moves);

    moves
}

/// Everything `generate_legal_moves` generates OTHER than the per-unit army
/// moves (capture/action/attack/step) -- split out so a caller that
/// generates the per-unit pass itself can still produce the exact rest of
/// the legal-move list through this one shared path, instead of a second
/// hand-maintained copy that could drift from this function.
pub(crate) fn generate_non_army_moves(state: &GameState, moves: &mut Vec<Box<dyn Move>>) {
    let occupied = OccupiedTiles::new(state);
    generate_non_army_with_occupancy(state, &occupied, moves);
}

fn generate_non_army_with_occupancy(
    state: &GameState,
    occupied: &OccupiedTiles,
    moves: &mut Vec<Box<dyn Move>>,
) {
    crate::moves::summon::generate_summon_moves(state, moves);
    crate::moves::upgrade::generate_upgrade_moves(state, moves);

    // 3. Econ Moves (Research, Build, Harvest, Econ Abilities)
    generate_econ_moves(state, occupied, moves);
    crate::moves::abilities::unit_actions::generate_economic_ability_moves(state, moves);
    crate::moves::abilities::diplomacy::generate_diplomacy_moves(state, moves);
}

// Built from the units once per legal enumeration. Custom indexes outside the
// inline range still use the existing lookup, including its owner ordering.
struct OccupiedTiles([u64; 16]);

impl OccupiedTiles {
    fn new(state: &GameState) -> Self {
        let mut occupied = Self([0; 16]);
        for unit in state.tribes.values().flat_map(|tribe| &tribe.units) {
            let index = unit.coords.idx as usize;
            if let Some(word) = occupied.0.get_mut(index / 64) {
                *word |= 1 << (index % 64);
            }
        }
        occupied
    }

    fn may_contain(&self, index: i32) -> bool {
        let index = index as usize;
        self.0.get(index / 64).is_none_or(|word| word & (1 << (index % 64)) != 0)
    }

    fn enemy_at<'a>(&self, state: &'a GameState, index: i32, pov: PlayerId) -> Option<&'a UnitState> {
        if self.may_contain(index) {
            get_enemy_at(state, index, pov)
        } else {
            None
        }
    }
}

fn generate_unit_moves(state: &GameState, occupied: &OccupiedTiles, moves: &mut Vec<Box<dyn Move>>) {
    let pov_id = state.settings.current_player_turn_id;

    // Get current player's tribe
    let tribe = match state.tribes.get(&pov_id) {
        Some(t) => t,
        None => return,
    };

    for unit in &tribe.units {
        generate_army_with_occupancy(state, tribe, unit, occupied, moves);
    }
}

/// One unit's own army moves (capture/actions/attack/step), in the same
/// fixed order `generate_unit_moves` always used. Split out so a caller can
/// regenerate a single unit's candidates in isolation instead of
/// re-deriving every unit's moves to get at one of them.
pub(crate) fn generate_army_moves_for_unit(
    state: &GameState,
    tribe: &crate::states::TribeState,
    unit: &UnitState,
    moves: &mut Vec<Box<dyn Move>>,
) {
    let occupied = OccupiedTiles::new(state);
    generate_army_with_occupancy(state, tribe, unit, &occupied, moves);
}

fn generate_army_with_occupancy(
    state: &GameState,
    tribe: &TribeState,
    unit: &UnitState,
    occupied: &OccupiedTiles,
    moves: &mut Vec<Box<dyn Move>>,
) {
    // PER UNIT ORDER: captures, actions, attacks, steps

    // 1. Capture
    if !unit.moved && !unit.attacked {
        generate_capture_moves(state, unit, moves);
    }

    // 2. Actions (Promote, Disband, Recover, Ability skills)
    crate::moves::abilities::unit_actions::generate_unit_action_moves_for_unit(
        state, tribe, unit, moves,
    );

    // 3. Attack (Requires positive health)
    if !unit.attacked && unit.health > 0.0 {
        generate_attack_moves(state, unit, unit.coords.idx, occupied, moves);
    }

    // 4. Steps (Escape units will have moved=false after attacking, so this covers them)
    if !unit.moved {
        generate_step_moves(state, unit, occupied, moves);
    }
}

/// Generate capture moves
fn generate_capture_moves(state: &GameState, unit: &UnitState, moves: &mut Vec<Box<dyn Move>>) {
    let idx = unit.coords.idx;
    if let Some(structure) = get_structure_at(state, idx) {
        match structure.structure_type {
            StructureType::Village => {
                let tile = state.tiles.get(&idx);
                let tile_owner = tile.map(|t| t.owner);
                // Village is capturable if it has no owner or is owned by an enemy
                if tile_owner.is_none() || tile_owner != Some(unit.owner) {
                    moves.push(Box::new(CaptureMove::new(idx)));
                }
            }
            StructureType::Ruin => {
                moves.push(Box::new(CaptureMove::new(idx)));
            }
            _ => {}
        }
    }

    // Check Starfish (resource)
    if let Some(Some(resource)) = state.resources.get(&idx).as_ref() {
        if resource.resource_type == ResourceType::Starfish {
            let tribe = &state.tribes[&unit.owner];
            if crate::settings::technology::has_technology(
                &tribe.tech_vanilla,
                TechnologyType::Navigation,
            ) {
                moves.push(Box::new(CaptureMove::new(idx)));
            }
        }
    }
}

/// Generate economy moves
fn generate_econ_moves(state: &GameState, occupied: &OccupiedTiles, moves: &mut Vec<Box<dyn Move>>) {
    let pov_id = state.settings.current_player_turn_id;

    // Get current player's tribe
    let tribe = match state.tribes.get(&pov_id) {
        Some(t) => t,
        None => return,
    };

    // Iterate cities for territory-based econ moves
    for city in &tribe.cities {
        // Ruled tiles only — see the note in moves/build.rs.
        for tile_idx in crate::rules::economy::territory_tiles(state, city) {
            // Check for enemy unit
            if get_enemy_at(state, tile_idx, pov_id).is_some() {
                continue;
            }
            // Check for harvesting
            if let Some(Some(resource)) = state.resources.get(&tile_idx).as_ref() {
                // Must not have a structure
                if get_structure_at(state, tile_idx).is_some()
                    || occupied.enemy_at(state, tile_idx, pov_id).is_some()
                {
                    continue;
                }

                let settings = get_resource_setting(resource.resource_type);
                let tech_ok = match settings.tech_required {
                    TechnologyType::Basic => true,
                    tech => crate::settings::technology::has_technology(&tribe.tech_vanilla, tech),
                };

                // Cannot harvest if structure is required or if it requires capture
                if settings.struct_required.is_none()
                    && !settings.requires_capture
                    && tech_ok
                    && tribe.stars >= settings.cost.unwrap_or(0)
                {
                    moves.push(Box::new(HarvestMove::new(tile_idx)));
                }
            }
        }
    }

    // Generate research moves
    crate::moves::research::generate_research_moves(state, moves);

    // Generate build moves
    crate::moves::build::generate_build_moves_with_occupancy(state, occupied, moves);

    // Generate forest moves (Clear/Grow/Burn)
    crate::moves::abilities::forest::generate_forest_moves(state, moves);
}

#[derive(Clone, Copy, PartialEq)]
struct ReachableNode {
    index: i32,
    cost: f32,
    terminal: bool,
}

impl Eq for ReachableNode {}

impl std::cmp::Ord for ReachableNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

impl std::cmp::PartialOrd for ReachableNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Generate step moves for a unit using pathfinding
fn generate_step_moves(
    state: &GameState,
    unit: &UnitState,
    occupied: &OccupiedTiles,
    moves: &mut Vec<Box<dyn Move>>,
) {
    if unit.moved {
        return;
    }

    let reachable = compute_reachable_tiles(state, unit);
    // EXP_ELO_091: `reachable` is a std HashMap (random per-process seed),
    // so iterating it directly makes candidate order -- and therefore
    // which tied-score Step wins `rank_plies`' stable sort -- vary run to
    // run on the IDENTICAL map with IDENTICAL code. Sort by tile index so
    // this candidate order is deterministic.
    let mut tiles: Vec<i32> = reachable.keys().copied().collect();
    tiles.sort_unstable();

    for tile_index in tiles {
        if unit.coords.idx == tile_index {
            continue;
        }

        // Cannot end turn on a tile occupied by another unit (own or enemy)
        // Friendly units can be passed through but not occupied.
        if occupied.may_contain(tile_index)
            && crate::functions::get_true_unit_at(state, tile_index).is_some()
        {
            continue;
        }

        moves.push(Box::new(StepMove::new(unit.coords.idx, tile_index)));
    }
}

pub(crate) fn compute_reachable_tiles(
    state: &GameState,
    unit: &UnitState,
) -> std::collections::HashMap<i32, f32> {
    reach_search(state, unit, None, None).0
}

/// EXP_ELO_040 (defense hot path): same search with an early exit — returns
/// as soon as a newly reached tile satisfies `stop`. The start tile is
/// tested too (cost 0). Avoids materializing the full map per probe.
/// EXP_ELO_130: `unit_index`, see `is_adjacent_to_enemy`'s doc.
pub(crate) fn reach_search(
    state: &GameState,
    unit: &UnitState,
    stop: Option<&dyn Fn(i32) -> bool>,
    unit_index: Option<&UnitIndex>,
) -> (std::collections::HashMap<i32, f32>, bool) {
    reach_search_turns(state, unit, 1, stop, unit_index)
}

/// EXP_ELO_051: the same search over a `turns`-turn movement budget, so a
/// threat model can ask "how many turns until this unit could stand here"
/// instead of only "could it get here now". Costs are the engine's own
/// (roads, terrain), so a road network shortens the answer exactly as it
/// does in play. `turns == 1` is `reach_search`.
/// EXP_ELO_130: `unit_index`, see `is_adjacent_to_enemy`'s doc -- threaded
/// into each neighbor's `is_steppable`/`is_terminal` check below.
pub(crate) fn reach_search_turns(
    state: &GameState,
    unit: &UnitState,
    turns: i32,
    stop: Option<&dyn Fn(i32) -> bool>,
    unit_index: Option<&UnitIndex>,
) -> (std::collections::HashMap<i32, f32>, bool) {
    let mut effective_movement =
        crate::functions::get_unit_movement(state, unit) as f32 * turns.max(1) as f32;
    // Cap movement at 1 if unit has segments attached
    if unit.child_unit_idx.is_some() {
        effective_movement = 1.0;
    }
    if let Some(f) = stop {
        if f(unit.coords.idx) {
            return (std::collections::HashMap::new(), true);
        }
    }
    let mut reachable = std::collections::HashMap::new();
    let mut open_list = std::collections::BinaryHeap::new();

    open_list.push(ReachableNode {
        index: unit.coords.idx,
        cost: 0.0,
        terminal: false,
    });
    reachable.insert(unit.coords.idx, 0.0);

    while let Some(current) = open_list.pop() {
        // If current path already exists and is better, skip
        if let Some(&best_cost) = reachable.get(&current.index) {
            if current.cost > best_cost {
                continue;
            }
        }

        if current.terminal {
            continue;
        }

        // If we have exhausted movement, we cannot expand further.
        // But we allow the node itself to be reachable (moved into).
        // The "Round Up" rule allows moving INTO a tile as long as we had > 0 movement remaining.
        // So checking >= effective_movement means we have 0 remaining capacity to START a move.
        // Exception: if cost is exactly 0.0 (unlikely for steps), infinite loop?
        // Game costs are > 0.
        if current.cost >= effective_movement {
            continue;
        }

        for n_idx in adjacent_indices(state.settings.size, current.index, 1) {
            if n_idx == unit.coords.idx {
                continue;
            }

            if !is_steppable(state, unit, n_idx, false, unit_index) {
                continue;
            }

            let move_cost = compute_movement_cost(state, unit, current.index, n_idx);
            if move_cost < 0.0 {
                continue;
            }

            let new_cost = current.cost + move_cost;

            // "Rounding up" rule: We allow the move even if new_cost > effective_movement,
            // provided current.cost < effective_movement (checked above).

            let terminal = is_terminal(state, unit, n_idx, unit_index);

            let existing_cost = reachable.get(&n_idx);
            if existing_cost.is_none() || new_cost < *existing_cost.unwrap() {
                if let Some(f) = stop {
                    if f(n_idx) {
                        return (reachable, true);
                    }
                }
                reachable.insert(n_idx, new_cost);
                // Keep endpoints in the result without queuing tiles from
                // which the unit cannot start another step.
                if new_cost < effective_movement && !terminal {
                    open_list.push(ReachableNode {
                        index: n_idx,
                        cost: new_cost,
                        terminal: false,
                    });
                }
            }
        }
    }

    (reachable, false)
}

pub fn compute_shortest_path(
    state: &GameState,
    unit: &UnitState,
    target_idx: i32,
) -> Option<Vec<i32>> {
    let mut effective_movement = crate::functions::get_unit_movement(state, unit) as f32;
    // Cap movement at 1 if unit has segments attached
    if unit.child_unit_idx.is_some() {
        effective_movement = 1.0;
    }
    // Each edge costs at least half a move. A legal adjacent step costing at
    // most one cannot be improved, and the search keeps the direct path on ties.
    if effective_movement > 0.0
        && crate::functions::get_chebyshev_distance(unit.coords.idx, target_idx, state.settings.size) == 1
        && is_steppable(state, unit, target_idx, true, None)
        && (0.0..=1.0).contains(&compute_movement_cost(state, unit, unit.coords.idx, target_idx))
    {
        return Some(vec![target_idx]);
    }
    let mut reachable = std::collections::HashMap::new();
    let mut parent = std::collections::HashMap::new();
    let mut open_list = std::collections::BinaryHeap::new();

    open_list.push(ReachableNode {
        index: unit.coords.idx,
        cost: 0.0,
        terminal: false,
    });
    reachable.insert(unit.coords.idx, 0.0);

    while let Some(current) = open_list.pop() {
        if current.index == target_idx {
            let mut path = Vec::new();
            let mut curr = target_idx;
            while curr != unit.coords.idx {
                path.push(curr);
                // In case parent is missing due to disconnected components (shouldn't happen here)
                if let Some(&p) = parent.get(&curr) {
                    curr = p;
                } else {
                    break;
                }
            }
            path.reverse();
            return Some(path);
        }

        // If current path already exists and is better, skip
        if let Some(&best_cost) = reachable.get(&current.index) {
            if current.cost > best_cost {
                continue;
            }
        }

        if current.terminal {
            continue;
        }

        if current.cost >= effective_movement {
            continue;
        }

        for n_idx in adjacent_indices(state.settings.size, current.index, 1) {
            if n_idx == unit.coords.idx {
                continue;
            }

            if !is_steppable(state, unit, n_idx, true, None) {
                continue;
            }

            let move_cost = compute_movement_cost(state, unit, current.index, n_idx);
            if move_cost < 0.0 {
                continue;
            }

            let new_cost = current.cost + move_cost;

            let terminal = is_terminal(state, unit, n_idx, None);

            let existing_cost = reachable.get(&n_idx);
            if existing_cost.is_none() || new_cost < *existing_cost.unwrap() {
                reachable.insert(n_idx, new_cost);
                parent.insert(n_idx, current.index);
                open_list.push(ReachableNode {
                    index: n_idx,
                    cost: new_cost,
                    terminal,
                });
            }
        }
    }

    None
}

fn compute_movement_cost(state: &GameState, unit: &UnitState, from_idx: i32, to_idx: i32) -> f32 {
    let cost: f32 = 1.0;

    let settings = get_unit_setting(unit.unit_type);

    // Flying and creeping disable road bonuses
    if settings.skills.contains(&SkillType::Fly) || settings.skills.contains(&SkillType::Creep) {
        return cost;
    }

    // Road bonus
    if is_roadpath_and_usable(state, unit, from_idx) && is_roadpath_and_usable(state, unit, to_idx)
    {
        return 0.5;
    }

    // Terrain specific costs
    if let Some(tile) = state.tiles.get(&to_idx) {
        // Glide/Skate doubles movement on frozen tiles (halves cost)
        if tile.is_frozen() {
            if settings.skills.contains(&SkillType::Skate) {
                // Skate uses standard cost (1.0), but gets +1 movement range (handled in get_unit_movement)
            }

            // Polarism bonus: "gain an extra move when entering ice for the first time"
            // We implement this as reduced cost (0.5) for the first step onto ice if the unit doesn't have Skate.
            if unit.coords.idx == from_idx {
                if let Some(tribe) = state.tribes.get(&unit.owner) {
                    if crate::settings::technology::has_technology(
                        &tribe.tech_vanilla,
                        TechnologyType::Polarism,
                    ) {
                        return 0.5;
                    }
                }
            }
        }

        // Amphibious units moving on land are slowed (Cost = 2.0)
        // "slows movement on land". Land is any non-water, non-flooded tile.
        if crate::functions::is_amphibious(unit) {
            if !tile.is_water_terrain() {
                return 2.0;
            }
        }
    }

    cost
}

/// EXP_ELO_130: see `is_adjacent_to_enemy`'s doc -- `unit_index` speeds up
/// the ZOC check below when given, `None` preserves the original behavior.
fn is_terminal(state: &GameState, unit: &UnitState, tile_idx: i32, unit_index: Option<&UnitIndex>) -> bool {
    let settings = get_unit_setting(unit.unit_type);
    if settings.skills.contains(&SkillType::Fly) {
        return false;
    }

    let tile = state.tiles.get(&tile_idx).unwrap();

    // Skate units are restricted to 1 movement on land (non-ice tiles)
    if settings.skills.contains(&SkillType::Skate) && !tile.is_frozen() {
        return true;
    }

    // Embark (Land unit to Port)
    let is_port = get_structure_type_at(state, tile_idx) == Some(StructureType::Port)
        && tile.owner == unit.owner;

    // "Most land units moving into a Port... unable to perform actions... applied to land units"
    // Exceptions: Water, Amphibious, Flying.
    let is_aquatic = settings.skills.contains(&SkillType::Float);
    let is_amphibious = crate::functions::is_amphibious(unit);

    if is_port && !is_aquatic && !is_amphibious {
        return true;
    }

    // Zone of Control (ZOC)
    if is_adjacent_to_enemy(state, tile_idx, unit.owner, unit_index) {
        let ignores_zoc = settings.skills.contains(&SkillType::Infiltrate)
            || settings.skills.contains(&SkillType::Creep)
            || settings.skills.contains(&SkillType::Sneak)
            || unit.effects.contains(&UnitEffect::Invisible);
        if !ignores_zoc {
            return true;
        }
    }

    if tile.is_water_terrain() {
        // Navigate on to village
        if settings.skills.contains(&SkillType::Navigate)
            && get_structure_type_at(state, tile_idx) == Some(StructureType::Village)
        {
            return true;
        }
    } else {
        // Disembark (Water unit to Land)
        // If Amphibious, land is not terminal (just slow, handled in cost).
        if is_naval_unit(unit.unit_type) && !is_amphibious {
            return true;
        }
    }

    // blocking terrain (Rough Terrain)
    // "Units cannot move through them (they can move onto them, but no further in the same turn)"
    // Flooded rough terrain usually acts like water (not terminal for aquatic)
    // Algae is Rough Terrain (stops movement)
    if tile.is_algae()
        && !settings.skills.contains(&SkillType::Creep)
        && !settings.skills.contains(&SkillType::Fly)
    // Respect "stops the movement of units without the creep or fly unit skills"
    {
        return true;
    }

    if !tile.is_flooded() {
        match tile.terrain_type {
            TerrainType::Forest => {
                let has_creep = settings.skills.contains(&SkillType::Creep);
                let has_usable_road = is_roadpath_and_usable(state, unit, tile_idx);
                // Forest blocks unless Creep or Road
                if !has_creep && !has_usable_road {
                    return true;
                }
            }
            TerrainType::Mountain => {
                // Mountain blocks movement (Creep no longer overcomes this penalty)
                return true;
            }
            _ => {}
        }
    }

    false
}

fn is_roadpath_and_usable(state: &GameState, unit: &UnitState, idx: i32) -> bool {
    let tile = match state.tiles.get(&idx) {
        Some(t) => t,
        None => return false,
    };

    // Bridges also act as roads!
    let structure = get_structure_at(state, idx);
    let has_road = tile.has_road
        || crate::functions::get_city_at(state, idx).is_some()
        || (structure.is_some() && structure.unwrap().structure_type == StructureType::Bridge)
        // Also acts like a city
        || (structure.is_some() && structure.unwrap().structure_type == StructureType::Village);
    if !has_road {
        return false;
    }

    // Usable if friendly, neutral or at peace. Infiltrate is purely an attack-targeting
    // skill (only adjacent enemy cities); the road/terrain exemptions its carriers enjoy
    // come from Creep (Cloak) or Fly (Moth), handled in compute_movement_cost/is_terminal.
    tile.owner == unit.owner
        || tile.owner == 0
        || crate::functions::is_at_peace(state, unit.owner, tile.owner)
}

fn is_naval_unit(unit_type: UnitType) -> bool {
    crate::settings::units::get_unit_setting(unit_type)
        .skills
        .contains(&SkillType::Carry)
}

/// EXP_ELO_130: `unit_index`, when given, replaces the O(units) linear scan
/// inside `get_enemy_at` with an O(1) lookup -- see `UnitIndex`'s doc. `None`
/// (every caller outside `city_risks_with_threats`'s chain) is byte-for-byte
/// the original linear-scan behavior.
fn is_adjacent_to_enemy(
    state: &GameState,
    idx: i32,
    owner: PlayerId,
    unit_index: Option<&UnitIndex>,
) -> bool {
    for n_idx in get_adjacent_indices(state, idx, 1) {
        let enemy = match unit_index {
            Some(index) => index.enemy_at(state, n_idx, owner),
            None => get_enemy_at(state, n_idx, owner),
        };
        if let Some(enemy) = enemy {
            if !enemy.effects.contains(&UnitEffect::Invisible) {
                return true;
            }
        }
    }
    false
}

/// Generate attack moves for a unit
fn generate_attack_moves(
    state: &GameState,
    unit: &UnitState,
    from_idx: i32,
    occupied: &OccupiedTiles,
    moves: &mut Vec<Box<dyn Move>>,
) {
    // If unit has moved, it needs Dash to attack
    // Skate units on land cannot use Dash
    let on_ice = crate::functions::is_tile_frozen(state, from_idx);
    let can_dash = crate::functions::has_skill(unit, SkillType::Dash)
        && (!crate::functions::has_skill(unit, SkillType::Skate) || on_ice);

    if unit.moved && !can_dash {
        return;
    }

    if crate::functions::has_skill(unit, SkillType::Infiltrate) {
        for target_idx in get_adjacent_indices(state, from_idx, 1) {
            if crate::functions::is_enemy_city(state, target_idx, unit.owner)
                && !crate::functions::is_under_siege(state, target_idx)
            {
                moves.push(Box::new(AttackMove::new(from_idx, target_idx)));
            }
        }
    } else {
        if crate::functions::get_unit_attack(state, unit) < 0.0 {
            return;
        }

        let range = get_unit_setting(unit.unit_type).range;

        // Check all tiles in range
        for target_idx in adjacent_indices(state.settings.size, from_idx, range) {
            if let Some(enemy) = occupied.enemy_at(state, target_idx, unit.owner) {
                if !crate::functions::is_at_peace(state, unit.owner, enemy.owner) {
                    moves.push(Box::new(AttackMove::new(from_idx, target_idx)));
                }
            }
        }
    }
}

/// Tiles within `range` of `idx` — delegates to the shared helper, which
/// computes exactly this square (centre excluded).
fn get_tiles_in_range(state: &GameState, idx: i32, range: i32) -> Vec<i32> {
    crate::functions::get_adjacent_indices(state, idx, range)
}

/// EXP_ELO_130: see `is_adjacent_to_enemy`'s doc -- `unit_index` speeds up
/// the occupancy check below when given, `None` preserves the original
/// behavior.
fn is_steppable(
    state: &GameState,
    unit: &UnitState,
    idx: i32,
    strict: bool,
    unit_index: Option<&UnitIndex>,
) -> bool {
    let Some(tile) = state.tiles.get(&idx) else {
        return false;
    };
    if !tile.explorers.contains(&unit.owner) {
        return false;
    }

    let settings = get_unit_setting(unit.unit_type);

    let tribe = state.tribes.get(&unit.owner).unwrap();
    // This tile is explored, so the fog-of-war accessor would read the same value.
    let terrain = tile.terrain_type;

    // tech check using FOW-safe terrain
    if !is_navigationable_terrain(state, tribe, unit.unit_type, terrain, tile) {
        return false;
    }

    // SkillType::Water units can only move on water/ocean/flooded tiles
    if settings.skills.contains(&SkillType::Water) {
        let is_water_like =
            matches!(terrain, TerrainType::Water | TerrainType::Ocean) || tile.is_flooded();
        if !is_water_like {
            return false;
        }
    }

    // cannot step if the tile is occupied by an enemy (or any unit if strict)
    let other = match unit_index {
        Some(index) => index.unit_at(idx),
        None => get_unit_at(state, idx),
    };
    if let Some(other) = other {
        if strict || other.owner != unit.owner {
            return false;
        }
    }

    let is_aquatic = settings.skills.contains(&SkillType::Float)
        || settings.skills.contains(&SkillType::Fly)
        || settings.skills.contains(&SkillType::Water);

    if !is_aquatic {
        // Algae and Bridges act like a bridge for land units
        let has_bridge = get_structure_type_at(state, idx) == Some(StructureType::Bridge);
        if tile.is_algae() || has_bridge {
            // Pass
        } else if let Some(structure) = get_structure_at(state, idx) {
            if structure.structure_type == StructureType::Port {
                return tile.owner == unit.owner;
            }
        }
    }

    if settings.skills.contains(&SkillType::Navigate) {
        let is_water = matches!(terrain, TerrainType::Water | TerrainType::Ocean);
        if !is_water {
            if let Some(structure) = get_structure_at(state, idx) {
                match structure.structure_type {
                    StructureType::Village | StructureType::Ruin => return true,
                    _ => return false,
                }
            } else {
                return false;
            }
        }
    } else if is_aquatic {
        // Aquatic units can step on any water/ocean
        let is_water = matches!(terrain, TerrainType::Water | TerrainType::Ocean);
        if is_water {
            return true;
        }
    } else {
        // Fallback to non-water units, unsteppable
        let is_water = matches!(terrain, TerrainType::Water | TerrainType::Ocean);
        if is_water {
            // algae and bridges are steppable water
            let has_bridge = get_structure_type_at(state, idx) == Some(StructureType::Bridge);
            return tile.is_algae() || has_bridge;
        }
    }

    true
}

/// FOW-safe version that takes terrain as a parameter (may be predicted during MCTS)
fn is_navigationable_terrain(
    state: &GameState,
    tribe: &TribeState,
    unit_type: UnitType,
    terrain: TerrainType,
    tile: &TileState,
) -> bool {
    if has_skill(unit_type, SkillType::Fly) || has_skill(unit_type, SkillType::Navigate) {
        return true;
    }

    if has_skill(unit_type, SkillType::Water) {
        // Restricted to water/ocean/algae/ice/flooded land
        let is_water_like = matches!(terrain, TerrainType::Water | TerrainType::Ocean)
            || tile.is_algae()
            || tile.is_frozen()
            || tile.is_flooded();
        return is_water_like;
    }

    let has_bridge = get_structure_type_at(state, tile.coords.idx) == Some(StructureType::Bridge);
    if tile.is_frozen() || tile.is_algae() || has_bridge {
        return true;
    }

    match terrain {
        TerrainType::Water => tribe.tech_vanilla.iter().any(|t| {
            let s = crate::settings::technology::get_technology_setting(t.tech_type);
            s.unlocks_terrain == Some(TerrainType::Water)
        }),
        TerrainType::Ocean => tribe.tech_vanilla.iter().any(|t| {
            let s = crate::settings::technology::get_technology_setting(t.tech_type);
            s.unlocks_terrain == Some(TerrainType::Ocean)
        }),
        TerrainType::Mountain => tribe.tech_vanilla.iter().any(|t| {
            let s = crate::settings::technology::get_technology_setting(t.tech_type);
            s.unlocks_terrain == Some(TerrainType::Mountain)
        }),
        _ => {
            // If not water/mountain, it's walkable land unless it's flooded.
            // Flooded land is treated like water.
            if tile.is_flooded() {
                return tribe.tech_vanilla.iter().any(|t| {
                    let s = crate::settings::technology::get_technology_setting(t.tech_type);
                    s.unlocks_terrain == Some(TerrainType::Water)
                });
            }
            true
        }
    }
}

#[cfg(test)]
mod execute_tests;
