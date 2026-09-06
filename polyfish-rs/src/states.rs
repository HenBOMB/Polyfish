//! Game state structures translated from TypeScript

use crate::coords::Coords;
use crate::types::*;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use rustc_hash::FxHashSet;

/// FxHash builder for the hot, index-keyed grid maps and per-tile/unit sets —
/// replaces std's SipHash (dense i32 / enum keys need no DoS resistance).
/// IndexMap/HashSet serialize identically regardless of hasher, so the JSON
/// wire format the mod/reader/replays use is unchanged.
type FxBuild = std::hash::BuildHasherDefault<rustc_hash::FxHasher>;

mod board_tiles;
mod tile_sets;
pub use board_tiles::BoardTiles;
pub use tile_sets::{TileEffects, TileExplorers};

/// Helper module for deserializing booleans that may come as integers (0/1)
mod flex_bool {
    use serde::{self, Deserialize, Deserializer};

    pub fn deserialize<'de, D>(deserializer: D) -> Result<bool, D::Error>
    where
        D: Deserializer<'de>,
    {
        // Try to deserialize as various types
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum BoolOrInt {
            Bool(bool),
            Int(i64),
        }

        match BoolOrInt::deserialize(deserializer)? {
            BoolOrInt::Bool(b) => Ok(b),
            BoolOrInt::Int(i) => Ok(i != 0),
        }
    }
}

/// Helper for deserializing a list of tiles into an IndexMap
// mod tiles_list_deserializer {
//     use super::TileState;
//     use indexmap::IndexMap;
//     use serde::{Deserialize, Deserializer};

//     pub fn deserialize<'de, D>(deserializer: D) -> Result<IndexMap<i32, TileState>, D::Error>
//     where
//         D: Deserializer<'de>,
//     {
//         let tiles: Vec<TileState> = Vec::deserialize(deserializer)?;
//         let mut map = IndexMap::new();
//         for (i, mut tile) in tiles.into_iter().enumerate() {
//             if tile.coords.idx == 0 && i > 0 {
//                 tile.coords.idx = i as i32;
//             }
//             map.insert(tile.coords.idx, tile);
//         }
//         Ok(map)
//     }
// }

mod tech_list_deserializer {
    use super::TechnologyState;
    use crate::types::TechnologyType;
    use serde::{Deserialize, Deserializer};

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<TechnologyState>, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum TechEntry {
            Id(i32),
            State(TechnologyState),
        }

        let entries: Vec<TechEntry> = Vec::deserialize(deserializer)?;
        Ok(entries
            .into_iter()
            .map(|entry| match entry {
                TechEntry::Id(id) => TechnologyState {
                    tech_type: TechnologyType::from(id),
                    discovered: true,
                    discovered_turn: 0,
                },
                TechEntry::State(s) => s,
            })
            .collect())
    }
}

/// Player ID type (positive integer)
pub type PlayerId = i32;

/// Diplomacy relation state between two players
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiplomacyRelationState {
    #[serde(default)]
    pub state: i32, // 0 = not at peace, 1 = at peace (serialized as int)
    #[serde(default)]
    pub last_attack_turn: i32,
    #[serde(default)]
    pub embassy_level: i32,
    #[serde(default)]
    pub last_peace_broken_turn: i32,
    #[serde(default)]
    pub first_meet: i32,
    #[serde(default)]
    pub embassy_build_turn: i32,
    #[serde(default)]
    pub previous_attack_turn: i32,
    #[serde(default)]
    pub has_offered_peace: bool,
}

/// State of a single tile on the map
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TileState {
    pub coords: Coords,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ruling_city_coords: Option<Coords>,
    #[serde(rename = "type")]
    pub terrain_type: TerrainType,
    #[serde(default)]
    pub explorers: FxHashSet<i32>,
    #[serde(alias = "hasRoad", default)]
    pub has_road: bool,
    #[serde(default)]
    pub has_route: bool,
    #[serde(default)]
    pub had_route: bool,
    #[serde(default)]
    pub capital_of: PlayerId,
    #[serde(default)]
    pub skin_type: i32,
    #[serde(default)]
    /// Classic climate/skin id (see `types::classic_climate_id`), NOT a
    /// `TribeType` — real data and the UI's textures use this numbering.
    pub climate: i32,
    #[serde(default)]
    pub owner: PlayerId,
    #[serde(default)]
    pub effects: FxHashSet<TileEffect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _unit_owner_id: Option<PlayerId>,
}

impl Default for TileState {
    fn default() -> Self {
        Self {
            coords: Coords::default(),
            ruling_city_coords: None,
            terrain_type: TerrainType::None,
            explorers: FxHashSet::default(),
            has_road: false,
            has_route: false,
            had_route: false,
            capital_of: 0,
            skin_type: 0,
            climate: 0,
            owner: 0,
            effects: FxHashSet::default(),
            _unit_owner_id: None,
        }
    }
}

impl TileState {
    pub fn has_effect(&self, effect: TileEffect) -> bool {
        self.effects.contains(&effect)
    }

    pub fn is_frozen(&self) -> bool {
        self.terrain_type == TerrainType::Ice
    }

    pub fn is_flooded(&self) -> bool {
        self.has_effect(TileEffect::Flooded)
    }

    pub fn is_algae(&self) -> bool {
        self.has_effect(TileEffect::Algae)
    }

    pub fn is_water_terrain(&self) -> bool {
        matches!(self.terrain_type, TerrainType::Water | TerrainType::Ocean)
            || self.is_flooded()
            || self.is_algae()
    }
}

/// Dense array-backed replacement for the former `IndexMap<i32, TileState>`.
/// Preserves IndexMap's `Option`-returning lookup API exactly (including
/// `None` for indices never inserted, which sparse test fixtures rely on)
/// while turning `get`/`get_mut` into a bounds-checked array index instead
/// of a hash + probe. Wire format (a JSON object keyed by tile index,
/// insertion order == index order for every real state) is unchanged.
#[derive(Debug, Clone, Default)]
pub struct TileMap(Vec<Option<TileState>>);

/// Mirrors `indexmap::map::Entry` closely enough that `.entry(idx).or_default()`
/// / `.or_insert_with(..)` call sites need no changes.
pub struct TileEntry<'a> {
    slot: &'a mut Option<TileState>,
}

impl<'a> TileEntry<'a> {
    pub fn or_default(self) -> &'a mut TileState {
        self.or_insert_with(TileState::default)
    }

    pub fn or_insert_with<F: FnOnce() -> TileState>(self, f: F) -> &'a mut TileState {
        if self.slot.is_none() {
            *self.slot = Some(f());
        }
        self.slot.as_mut().unwrap()
    }
}

impl TileMap {
    #[inline]
    pub fn get(&self, idx: &i32) -> Option<&TileState> {
        usize::try_from(*idx).ok().and_then(|i| self.0.get(i)).and_then(|t| t.as_ref())
    }

    #[inline]
    pub fn get_mut(&mut self, idx: &i32) -> Option<&mut TileState> {
        usize::try_from(*idx).ok().and_then(|i| self.0.get_mut(i)).and_then(|t| t.as_mut())
    }

    #[inline]
    pub fn contains_key(&self, idx: &i32) -> bool {
        self.get(idx).is_some()
    }

    pub fn insert(&mut self, idx: i32, tile: TileState) -> Option<TileState> {
        let i = idx as usize;
        if i >= self.0.len() {
            self.0.resize(i + 1, None);
        }
        std::mem::replace(&mut self.0[i], Some(tile))
    }

    pub fn entry(&mut self, idx: i32) -> TileEntry<'_> {
        let i = idx as usize;
        if i >= self.0.len() {
            self.0.resize(i + 1, None);
        }
        TileEntry { slot: &mut self.0[i] }
    }

    pub fn len(&self) -> usize {
        self.0.iter().filter(|t| t.is_some()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|t| t.is_none())
    }

    pub fn values(&self) -> impl Iterator<Item = &TileState> {
        self.0.iter().filter_map(|t| t.as_ref())
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut TileState> {
        self.0.iter_mut().filter_map(|t| t.as_mut())
    }

    pub fn keys(&self) -> impl Iterator<Item = i32> + '_ {
        self.0.iter().enumerate().filter_map(|(i, t)| t.as_ref().map(|_| i as i32))
    }

    pub fn iter(&self) -> impl Iterator<Item = (i32, &TileState)> {
        self.0.iter().enumerate().filter_map(|(i, t)| t.as_ref().map(|t| (i as i32, t)))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (i32, &mut TileState)> {
        self.0.iter_mut().enumerate().filter_map(|(i, t)| t.as_mut().map(|t| (i as i32, t)))
    }
}

impl<'a> IntoIterator for &'a TileMap {
    type Item = (i32, &'a TileState);
    type IntoIter = Box<dyn Iterator<Item = (i32, &'a TileState)> + 'a>;

    fn into_iter(self) -> Self::IntoIter {
        Box::new(self.iter())
    }
}

impl std::ops::Index<&i32> for TileMap {
    type Output = TileState;

    fn index(&self, idx: &i32) -> &TileState {
        self.get(idx).expect("tile index out of range")
    }
}

impl Serialize for TileMap {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.collect_map(self.iter())
    }
}

impl<'de> Deserialize<'de> for TileMap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let map: IndexMap<i32, TileState, FxBuild> = IndexMap::deserialize(deserializer)?;
        let mut tiles = TileMap::default();
        for (idx, tile) in map {
            tiles.insert(idx, tile);
        }
        Ok(tiles)
    }
}

/// State of a structure on the map
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StructureState {
    #[serde(rename = "type")]
    pub structure_type: StructureType,
    pub level: i32,
    pub founded: i32,
}

/// State of a resource on the map
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResourceState {
    #[serde(rename = "type")]
    pub resource_type: ResourceType,
}

/// State of a unit
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnitState {
    pub owner: PlayerId,
    #[serde(rename = "type")]
    pub unit_type: UnitType,
    #[serde(alias = "hp")]
    pub health: f32,
    #[serde(
        default,
        alias = "promoted",
        deserialize_with = "flex_bool::deserialize"
    )]
    pub veteran: bool,
    #[serde(default, alias = "xp")]
    pub kills: i32,
    #[serde(default = "Coords::invalid")]
    pub prev_coords: Coords,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub home_coords: Option<Coords>,
    #[serde(default)]
    pub direction: i32,
    #[serde(default, deserialize_with = "flex_bool::deserialize")]
    pub flipped: bool,
    #[serde(default)]
    pub created_turn: i32,
    #[serde(default, deserialize_with = "flex_bool::deserialize")]
    pub moved: bool,
    #[serde(default, deserialize_with = "flex_bool::deserialize")]
    pub attacked: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passenger_type: Option<UnitType>,
    #[serde(default)]
    pub effects: FxHashSet<UnitEffect>,
    #[serde(default, deserialize_with = "flex_bool::deserialize")]
    pub converted: bool,
    #[serde(default)]
    pub attacks_performed: i32,
    /// Index of parent unit in the tribe's unit vector (for segments following parent)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_unit_idx: Option<usize>,
    /// Index of child unit in the tribe's unit vector (for centipede head tracking first segment)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub child_unit_idx: Option<usize>,
    #[serde(default)]
    pub last_attack_coords: Option<Coords>,
    pub coords: Coords,
    /// Stable identity, minted once at creation (`spawn_unit`/`summon_unit`)
    /// and never reassigned — unlike `coords` (changes every move) or a Vec
    /// index (unstable across removals, explicitly re-patched elsewhere for
    /// `parent_unit_idx`/`child_unit_idx`). `0` = unassigned/backfill-pending;
    /// `Game::post_load` stamps any unit still at `0` (mapgen output, loaded
    /// JSON, hand-built test fixtures never route through `spawn_unit`).
    #[serde(default)]
    pub id: u32,
}

impl Default for UnitState {
    fn default() -> Self {
        Self {
            owner: 0,
            unit_type: UnitType::None,
            health: 10.0,
            veteran: false,
            kills: 0,
            coords: Coords::default(),
            prev_coords: Coords::invalid(),
            home_coords: None,
            direction: 0,
            flipped: false,
            created_turn: 0,
            moved: false,
            attacked: false,
            passenger_type: None,
            effects: FxHashSet::default(),
            converted: false,
            attacks_performed: 0,
            parent_unit_idx: None,
            child_unit_idx: None,
            last_attack_coords: None,
            id: 0,
        }
    }
}

/// State of a city
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CityState {
    pub owner: PlayerId,
    pub name: String,
    pub idx: i32,
    #[serde(default)]
    pub population: i32,
    #[serde(default)]
    pub progress: i32,
    /// Defaults to 1, not 0 — a 0 border collapses `_territory` to the city tile
    /// alone and silently zeroes structure income on states that omit the field.
    #[serde(default = "default_border_size")]
    pub border_size: i32,
    #[serde(default)]
    pub connected_to_capital: bool,
    #[serde(default)]
    pub level: i32,
    #[serde(default)]
    pub production: i32,
    #[serde(default)]
    pub rewards: Vec<CityRewardType>,
    #[serde(default)]
    pub _territory: Vec<i32>,
}

fn default_border_size() -> i32 {
    1
}

impl Default for CityState {
    fn default() -> Self {
        Self {
            name: String::new(),
            idx: 0,
            population: 0,
            progress: 0,
            border_size: 1,
            connected_to_capital: false,
            level: 1,
            production: 0,
            owner: 0,
            rewards: Vec::new(),
            _territory: Vec::new(),
        }
    }
}

impl CityState {
    fn has_reward(&self, reward: CityRewardType) -> bool {
        self.rewards.contains(&reward)
    }

    pub fn has_walls(&self) -> bool {
        self.has_reward(CityRewardType::CityWall)
    }

    pub fn has_workshop(&self) -> bool {
        self.has_reward(CityRewardType::Workshop)
    }

    pub fn has_park(&self) -> bool {
        self.has_reward(CityRewardType::Park)
    }
}

/// Technology state
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TechnologyState {
    #[serde(rename = "type")]
    pub tech_type: TechnologyType,
    pub discovered: bool,
    #[serde(default)]
    pub discovered_turn: i32,
}

/// Last-seen snapshot of a foreign unit, kept in a tribe's fog memory
/// (see `memory.rs` / notes-memory.md).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemUnit {
    #[serde(rename = "type")]
    pub unit_type: UnitType,
    pub hp_norm: f32,
    pub last_seen_turn: i32,
}

/// State of a tribe/player
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TribeState {
    #[serde(default)]
    pub _hash: u64,
    pub id: PlayerId,
    #[serde(default)]
    pub username: String,
    #[serde(default)]
    pub built_unique_improvements: HashSet<StructureType>,
    #[serde(default)]
    pub known_players: HashSet<PlayerId>,
    #[serde(default)]
    pub bot: bool,
    #[serde(default)]
    pub score: i32,
    #[serde(default)]
    pub stars: i32,
    #[serde(rename = "type", alias = "tribe")]
    pub tribe_type: TribeType,
    #[serde(default)]
    pub killer_id: PlayerId,
    #[serde(default)]
    pub kills: i32,
    #[serde(default)]
    pub casualties: i32,
    #[serde(
        default,
        alias = "tech",
        deserialize_with = "tech_list_deserializer::deserialize"
    )]
    #[serde(rename = "tech_vanilla")]
    pub tech_vanilla: Vec<TechnologyState>,
    #[serde(default)]
    pub cities: Vec<CityState>,
    #[serde(default)]
    pub units: Vec<UnitState>,
    #[serde(default)]
    pub relations: IndexMap<PlayerId, DiplomacyRelationState>,
    #[serde(default)]
    pub killed_turn: i32,
    #[serde(default)]
    pub resigned_turn: i32,
    #[serde(default)]
    pub starting_tile_coords: Coords,
    #[serde(default)]
    pub attacked_this_turn: bool,
    #[serde(default)]
    pub pacifist_turns: i32,
    #[serde(default)]
    pub conversions: i32,
    /// Fog memory: tile idx -> last foreign unit this tribe saw there.
    #[serde(default)]
    pub memory_units: IndexMap<i32, MemUnit>,
    /// Fog memory: tile idx -> last turn one of this tribe's units was hit there.
    #[serde(default)]
    pub memory_attacks: IndexMap<i32, i32>,
}

impl Default for TribeState {
    fn default() -> Self {
        Self {
            _hash: 0,
            id: 0,
            username: String::new(),
            built_unique_improvements: HashSet::new(),
            known_players: HashSet::new(),
            bot: false,
            score: 0,
            stars: 0,
            tribe_type: TribeType::None,
            killer_id: 0,
            kills: 0,
            casualties: 0,
            tech_vanilla: Vec::new(),
            cities: Vec::new(),
            units: Vec::new(),
            relations: IndexMap::new(),
            killed_turn: 0,
            resigned_turn: 0,
            starting_tile_coords: Coords::default(),
            attacked_this_turn: false,
            pacifist_turns: 0,
            conversions: 0,
            memory_units: IndexMap::new(),
            memory_attacks: IndexMap::new(),
        }
    }
}

/// Game settings
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameSettings {
    pub mode: ModeType,
    #[serde(default)]
    pub map_type: MapType,
    pub size: i32,
    #[serde(default)]
    pub tile_count: i32,
    #[serde(default = "default_turn")]
    pub turn: i32,
    #[serde(default = "default_max_turns")]
    pub max_turns: i32,
    #[serde(default)]
    pub current_player_turn_id: i32,
    #[serde(default)]
    pub version: i32,
    #[serde(default)]
    pub game_name: String,
    #[serde(default)]
    pub seed: i64,
    #[serde(default)]
    pub win_by_capital: bool,
    #[serde(default)]
    pub win_by_extermination: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub research: Option<crate::research::MatchConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub might_winner: Option<PlayerId>,
    // Custom fields
    #[serde(default)]
    #[serde(rename = "_lastPlayerTurnId")]
    pub _last_player_turn_id: i32,
    #[serde(rename = "_areYouSure", default)]
    pub _are_you_sure: bool,
    #[serde(rename = "_gameOver", default)]
    pub _game_over: bool,
    #[serde(rename = "_recentMoves", default)]
    pub _recent_moves: Vec<MoveType>,
    // Note: _pending_rewards handled separately as it contains Move objects
    #[serde(rename = "_fow", default = "default_fow")]
    pub _fow: bool,
    #[serde(rename = "_maxTribeCount", default)]
    pub _max_tribe_count: i32,
    #[serde(default)]
    pub _verbose: bool,
    /// Per-player tiles already credited with exploration score during the
    /// current MCTS simulation line (see `discover_tiles`). Never serialized;
    /// empty outside a simulation (every sim path unwinds its inserts).
    #[serde(skip)]
    pub _sim_explored: std::collections::HashMap<PlayerId, std::collections::HashSet<i32>>,
}

pub fn default_turn() -> i32 {
    0
}
pub fn default_max_turns() -> i32 {
    45
}
pub fn default_max_score() -> i32 {
    20000
}
pub fn default_max_stars() -> i32 {
    30
}
pub fn default_max_spt() -> i32 {
    40
}
pub fn default_max_units() -> i32 {
    30
}
pub fn default_fow() -> bool {
    true
}

impl Default for GameSettings {
    fn default() -> Self {
        Self {
            mode: ModeType::Domination,
            map_type: MapType::Drylands,
            size: 11,
            tile_count: 11 * 11,
            turn: default_turn(),
            max_turns: default_max_turns(),
            current_player_turn_id: 1,
            version: 1,
            game_name: String::new(),
            seed: 0,
            win_by_capital: false,
            win_by_extermination: false,
            research: None,
            might_winner: None,
            _last_player_turn_id: 0,
            _are_you_sure: false,
            _game_over: false,
            _recent_moves: Vec::new(),
            _fow: true,
            _max_tribe_count: 0,
            _verbose: false,
            _sim_explored: std::collections::HashMap::new(),
        }
    }
}

/// Prediction state for fog of war
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PredictionState {
    #[serde(default)]
    pub _villages: IndexMap<i32, (TribeType, bool)>,
    #[serde(default)]
    pub _terrain: IndexMap<i32, (TerrainType, i32)>,
    #[serde(default)]
    pub _enemy_capital_suspects: Vec<i32>,
    #[serde(default)]
    pub _city_rewards: Vec<CityRewardType>,
}

/// Combat result
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CombatResult {
    /// Damage dealt by the attacker
    pub attack_damage: f32,
    /// Damage dealt by the defender as retaliation (0 if defender dies)
    pub defense_damage: f32,
    /// Splash damage from attacker
    pub splash_damage: f32,
}

/// Actions to be performed at the end of a turn
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EndOfTurnAction {
    Decompose { tile_index: i32, owner_id: PlayerId },
}

/// Full game state
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameState {
    pub settings: GameSettings,
    #[serde(default)]
    pub tiles: TileMap,
    #[serde(default)]
    pub structures: IndexMap<i32, Option<StructureState>, FxBuild>,
    #[serde(default)]
    pub resources: IndexMap<i32, Option<ResourceState>, FxBuild>,
    pub tribes: IndexMap<PlayerId, TribeState, FxBuild>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub _prediction: Option<PredictionState>,
    #[serde(default)]
    pub _end_of_turn_queue: Vec<EndOfTurnAction>,
    #[serde(default)]
    pub _messages: Vec<String>,
    #[serde(default)]
    pub _history: Vec<serde_json::Value>,
    #[serde(default)]
    pub initial_seed: i64,
    /// Next value `UnitState::id` will be minted with — global across both
    /// tribes, not per-tribe, so a converted (Mind Bender) unit never needs
    /// cross-tribe ID remapping. `Game::post_load` raises this to cover any
    /// unit it backfills; not rewound on undo (a simulated-then-undone
    /// Summon permanently burns an id, same as an auto-increment key
    /// skipping values on a rolled-back transaction — costs compactness
    /// only, never uniqueness).
    #[serde(default)]
    pub _next_unit_id: u32,
}

impl Default for GameState {
    fn default() -> Self {
        Self {
            settings: GameSettings::default(),
            tiles: TileMap::default(),
            structures: IndexMap::default(),
            resources: IndexMap::default(),
            tribes: IndexMap::default(),
            _prediction: None,
            _end_of_turn_queue: Vec::new(),
            _messages: Vec::new(),
            _history: Vec::new(),
            initial_seed: 0,
            _next_unit_id: 0,
        }
    }
}

impl GameState {
    /// Get the map size
    pub fn map_size(&self) -> i32 {
        self.settings.size
    }

    /// Get tile count
    pub fn tile_count(&self) -> i32 {
        self.settings.size * self.settings.size
    }

    /// Get the current player's tribe
    pub fn current_tribe(&self) -> Option<&TribeState> {
        self.tribes.get(&self.settings.current_player_turn_id)
    }

    /// Get the current player's tribe mutably
    pub fn current_tribe_mut(&mut self) -> Option<&mut TribeState> {
        self.tribes.get_mut(&self.settings.current_player_turn_id)
    }

    /// Mint a fresh, never-reused `UnitState::id`. Callers: `spawn_unit`/
    /// `summon_unit` (real minting) and `Game::post_load` (backfill).
    pub fn next_unit_id(&mut self) -> u32 {
        self._next_unit_id += 1;
        self._next_unit_id
    }

    /// Obscure all information hidden by the Fog of War for a specific player.
    /// Used to create a determinized/restricted state for MCTS.
    pub fn obscure_fog(&mut self, pov_id: PlayerId) {
        if !self.settings._fow {
            return; // Fog of war is disabled
        }

        let mut visible_tiles = std::collections::HashSet::new();
        for (idx, tile) in self.tiles.iter() {
            if tile.explorers.contains(&pov_id) {
                visible_tiles.insert(idx);
            }
        }

        // 1. Obscure Tiles
        for (idx, tile) in self.tiles.iter_mut() {
            if !visible_tiles.contains(&idx) {
                let predicted_terrain = if let Some(pred) = &self._prediction {
                    pred._terrain.get(&idx).map(|(t, _)| *t).unwrap_or(TerrainType::Field)
                } else {
                    TerrainType::Field
                };

                tile.terrain_type = predicted_terrain;
                tile.owner = 0;
                tile.has_road = false;
                tile.has_route = false;
                tile.effects.clear();
                tile._unit_owner_id = None;
            }
        }

        // 2. Obscure Resources
        for (idx, resource_opt) in self.resources.iter_mut() {
            if !visible_tiles.contains(idx) {
                *resource_opt = None;
            }
        }

        // 3. Obscure Structures
        for (idx, structure_opt) in self.structures.iter_mut() {
            if !visible_tiles.contains(idx) {
                *structure_opt = None;
            }
        }

        // 4. Obscure Enemy Units and Cities
        for (id, tribe) in self.tribes.iter_mut() {
            if *id != pov_id {
                tribe
                    .units
                    .retain(|u| visible_tiles.contains(&u.coords.idx));
                // Cities outside vision are removed to avoid leaking their
                // coordinates; production for hidden cities is not simulated.
                tribe.cities.retain(|c| visible_tiles.contains(&c.idx));
                // Fog memory is private per tribe; never expose it to the POV state.
                tribe.memory_units.clear();
                tribe.memory_attacks.clear();
            }
        }
    }
}
