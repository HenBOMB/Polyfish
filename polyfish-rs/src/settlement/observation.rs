use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use serde::{Deserialize, Serialize};

use crate::actions::{UndoCallback, noop_undo};
use crate::functions::{get_structure_type_at, is_resource_visible_to_tribe, is_tile_explored};
use crate::mapgen::MapgenProfile;
use crate::{
    GameState, MapType, PlayerId, ResourceType, StructureType, TerrainType, TribeType,
    states::TileState,
};

pub const BORDER_DIRECTIONS: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Border {
    pub known: u8,
    pub edges: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Site {
    Empty,
    Village,
    City { capital: bool },
    Ruin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObservedTile {
    pub terrain: TerrainType,
    pub climate: i32,
    pub owner: PlayerId,
    pub site: Site,
    pub ruling_city: Option<i32>,
    pub ruling_city_hidden: bool,
    pub border: Border,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ObservationHistory {
    pub neutral: BTreeSet<i32>,
    pub ruins: BTreeSet<i32>,
    pub resources: BTreeMap<i32, ResourceType>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SettlementMemory {
    observers: BTreeMap<PlayerId, ObservationHistory>,
    original_resources: BTreeMap<i32, ResourceType>,
}

impl SettlementMemory {
    pub fn history(&self, observer: PlayerId) -> Option<&ObservationHistory> {
        self.observers.get(&observer)
    }

    pub fn restrict_to(&mut self, observer: PlayerId) {
        self.observers.retain(|&id, _| id == observer);
        self.original_resources.clear();
    }

    fn initialize(state: &GameState) -> Self {
        let opening = is_opening(state);
        let original_resources = state
            .resources
            .iter()
            .filter_map(|(&index, resource)| {
                let kind = resource.as_ref()?.resource_type;
                let known_origin = kind == ResourceType::Metal
                    || (kind == ResourceType::Fruit
                        && state.tiles.get(&index).is_some_and(|tile| {
                            matches!(tile.terrain_type, TerrainType::Field | TerrainType::Forest)
                                && !tile.is_water_terrain()
                        }));
                (opening || known_origin).then_some((index, kind))
            })
            .collect();
        Self {
            original_resources,
            ..Self::default()
        }
    }
}

fn is_opening(state: &GameState) -> bool {
    state.settings.turn == 0 && state._history.is_empty()
}

fn resource_origin_is_known(kind: ResourceType, tile: &TileState, opening: bool) -> bool {
    opening
        || match kind {
            ResourceType::Crop => tile.owner == 0,
            ResourceType::Spores => false,
            ResourceType::Fruit => !tile.is_water_terrain(),
            _ => true,
        }
}

/// Update evidence on a committed board only. Replays advance through the same hook.
pub(crate) fn record_observation(state: &mut GameState) -> UndoCallback {
    if !state.settings._fow
        || state.settings.map_type != MapType::Drylands
        || state._settlement_view.is_some()
    {
        return noop_undo();
    }

    let mut memory = state._settlement_memory.take();
    let before = memory.clone();
    let memory = memory.get_or_insert_with(|| SettlementMemory::initialize(state));
    memory.original_resources.retain(|index, kind| {
        state
            .resources
            .get(index)
            .and_then(Option::as_ref)
            .is_some_and(|resource| resource.resource_type == *kind)
    });

    let observer_memory = &mut memory.observers;
    for (&index, tile) in &state.tiles {
        let neutral = tile.owner == 0;
        let ruin = get_structure_type_at(state, index) == Some(StructureType::Ruin);
        if neutral || ruin {
            for observer in tile.explorers.iter() {
                let history = observer_memory.entry(observer).or_default();
                if neutral {
                    history.neutral.insert(index);
                }
                if ruin {
                    history.ruins.insert(index);
                }
            }
        }
    }
    let opening = is_opening(state);
    for (&index, &kind) in &memory.original_resources {
        if let Some(tile) = state.tiles.get(&index)
            && resource_origin_is_known(kind, tile, opening)
        {
            for observer in tile.explorers.iter() {
                let resources = &mut observer_memory.entry(observer).or_default().resources;
                if let std::collections::btree_map::Entry::Vacant(entry) = resources.entry(index)
                    && is_resource_visible_to_tribe(state, kind, observer, Some(index))
                {
                    entry.insert(kind);
                }
            }
        }
    }
    state._settlement_memory = Some(std::mem::take(memory));
    Box::new(move |state| state._settlement_memory = before)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Observation {
    pub observer: PlayerId,
    pub opponent: PlayerId,
    pub width: i32,
    pub map_type: MapType,
    pub symmetric: Option<bool>,
    pub profile: MapgenProfile,
    pub player_count: usize,
    pub own_tribe: TribeType,
    pub opponent_tribe: TribeType,
    pub own_capital: Option<i32>,
    pub opponent_capital: Option<i32>,
    pub tiles: Vec<Option<ObservedTile>>,
    pub history: ObservationHistory,
}

impl Observation {
    pub fn capture(state: &GameState, observer: PlayerId) -> Self {
        let width = state.settings.size;
        let opening = is_opening(state);
        let count = width.saturating_mul(width).max(0) as usize;
        let mut tiles = vec![None; count];
        let mut history = state
            ._settlement_memory
            .as_ref()
            .and_then(|memory| memory.history(observer))
            .cloned()
            .unwrap_or_default();
        let opponent = state
            .tribes
            .keys()
            .copied()
            .find(|&id| id != observer)
            .unwrap_or(observer);
        let visible = |index| is_tile_explored(state, index, observer);
        for (&index, tile) in &state.tiles {
            if !visible(index) {
                continue;
            }
            let Some(slot) = tiles.get_mut(index as usize) else {
                continue;
            };
            let site = match get_structure_type_at(state, index) {
                _ if tile.capital_of != 0 => Site::City { capital: true },
                Some(StructureType::Ruin) => Site::Ruin,
                Some(StructureType::Village) if tile.owner == 0 => Site::Village,
                _ => Site::Empty,
            };
            let ruling_city = tile
                .ruling_city_coords
                .filter(|city| visible(city.idx))
                .map(|city| city.idx);
            *slot = Some(ObservedTile {
                terrain: tile.terrain_type,
                climate: climate_id(tile.climate),
                owner: if tile.owner == 0 {
                    tile.capital_of
                } else {
                    tile.owner
                },
                site,
                ruling_city,
                ruling_city_hidden: ruling_city.is_none()
                    && (tile.ruling_city_coords.is_some() || tile._settlement_hidden_ruler),
                border: displayed_border(state, observer, index, tile.owner),
            });
            if tile.owner == 0 {
                history.neutral.insert(index);
            }
            if site == Site::Ruin {
                history.ruins.insert(index);
            }
            if (state.settings.map_type != MapType::Drylands || state._settlement_memory.is_none())
                && let Some(resource) = state.resources.get(&index).and_then(Option::as_ref)
                && resource_origin_is_known(resource.resource_type, tile, opening)
                && is_resource_visible_to_tribe(
                    state,
                    resource.resource_type,
                    observer,
                    Some(index),
                )
            {
                history
                    .resources
                    .entry(index)
                    .or_insert(resource.resource_type);
            }
        }
        for city in state.tribes.values().flat_map(|tribe| &tribe.cities) {
            if let Some(Some(tile)) = tiles.get_mut(city.idx as usize) {
                let capital = state.tiles[&city.idx].capital_of != 0;
                tile.site = Site::City { capital };
            }
        }
        let visible_original_capital = |player| {
            let index = state.tribes.get(&player)?.starting_tile_coords.idx;
            let tile = tiles.get(index as usize)?.as_ref()?;
            // Older saves can omit the start coordinate and default it to (0, 0).
            (matches!(tile.site, Site::City { capital: true })
                && (index != 0 || tile.owner == player))
                .then_some(index)
        };
        let visible_own_capital = visible_original_capital(observer);
        let own_capital = visible_own_capital.or_else(|| {
            let mut matching = tiles.iter().enumerate().filter_map(|(index, tile)| {
                let tile = tile.as_ref()?;
                (tile.owner == observer && matches!(tile.site, Site::City { capital: true }))
                    .then_some(index as i32)
            });
            let index = matching.next()?;
            matching.next().is_none().then_some(index)
        });
        let opponent_capital = visible_original_capital(opponent).or_else(|| {
            if state.tribes.len() != 2 {
                return None;
            }
            let own = visible_own_capital?;
            let mut other_crowns = tiles.iter().enumerate().filter_map(|(index, tile)| {
                let tile = tile.as_ref()?;
                (index as i32 != own && matches!(tile.site, Site::City { capital: true }))
                    .then_some((index as i32, tile.owner))
            });
            let (index, owner) = other_crowns.next()?;
            (owner == opponent && other_crowns.next().is_none()).then_some(index)
        });
        Self {
            observer,
            opponent,
            width,
            map_type: state.settings.map_type,
            symmetric: state.settings.symmetric.or_else(|| {
                (!state.settings.mapgen_profile.is_legacy()).then_some(false)
            }),
            profile: state.settings.mapgen_profile,
            player_count: state.tribes.len(),
            own_tribe: state
                .tribes
                .get(&observer)
                .map_or(TribeType::Imperius, |t| t.tribe_type),
            opponent_tribe: state
                .tribes
                .get(&opponent)
                .map_or(TribeType::Bardur, |t| t.tribe_type),
            own_capital,
            opponent_capital,
            tiles,
            history,
        }
    }

    pub(super) fn tile(&self, index: i32) -> Option<&ObservedTile> {
        self.tiles.get(index as usize).and_then(Option::as_ref)
    }

    pub(super) fn key(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.hash(&mut hasher);
        hasher.finish()
    }
}

fn displayed_border(state: &GameState, observer: PlayerId, index: i32, owner: PlayerId) -> Border {
    if owner <= 0 {
        return Border::default();
    }
    let mut border = Border::default();
    let width = state.settings.size;
    for (direction, (dx, dy)) in BORDER_DIRECTIONS.into_iter().enumerate() {
        let x = index % width + dx;
        let y = index / width + dy;
        let bit = 1 << direction;
        if !(0..width).contains(&x) || !(0..width).contains(&y) {
            border.known |= bit;
            border.edges |= bit;
        } else if let Some(neighbor) = state.tiles.get(&(y * width + x))
            && (!state.settings._fow || neighbor.explorers.contains(&observer))
        {
            border.known |= bit;
            if neighbor.owner != owner {
                border.edges |= bit;
            }
        }
    }
    border
}

pub(super) trait ClimateId {
    fn classic_id(self) -> i32;
}

impl ClimateId for i32 {
    fn classic_id(self) -> i32 {
        self
    }
}

impl ClimateId for TribeType {
    fn classic_id(self) -> i32 {
        match self {
            Self::XinXi => 1,
            Self::Imperius => 2,
            Self::Bardur => 3,
            Self::Oumaji => 4,
            Self::Kickoo => 5,
            Self::Hoodrick => 6,
            Self::Luxidoor => 7,
            Self::Vengir => 8,
            Self::Zebasi => 9,
            Self::AiMo => 10,
            Self::Aquarion => 11,
            Self::Quetzali => 12,
            Self::Elyrion => 13,
            Self::Yadakk => 14,
            Self::Polaris => 15,
            Self::Cymanti => 16,
            Self::Nature | Self::None => 0,
        }
    }
}

pub(super) fn climate_id(climate: impl ClimateId) -> i32 {
    climate.classic_id()
}
