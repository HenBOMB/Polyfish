use super::tribe_to_climate;
use crate::coords::Coords;
use crate::functions::get_square_indices;
use crate::states::{BoardTiles, PlayerId, TribeState};
use crate::types::{TerrainType, TribeType};
use indexmap::IndexMap;

pub(super) fn preserve<Structures>(
    structures: Structures,
    finish: &mut impl FnMut(),
) -> Structures {
    finish();
    structures
}

fn mark_capitals(tiles: &mut BoardTiles, capitals: &[i32]) {
    let mut seat = 0;
    while seat < capitals.len() {
        if let Some(tile) = tiles.get_mut(&capitals[seat]) {
            tile.capital_of = (seat + 1) as PlayerId;
        }
        seat += 1;
    }
}

fn claim_territory(
    tiles: &mut BoardTiles,
    territory: &[i32],
    pid: PlayerId,
    cap_coords: Coords,
    tribe: TribeType,
) {
    let mut i = 0;
    while i < territory.len() {
        if let Some(tile) = tiles.get_mut(&territory[i]) {
            tile.owner = pid;
            tile.ruling_city_coords = Some(cap_coords);
            if tile.terrain_type != TerrainType::Water && tile.terrain_type != TerrainType::Ocean {
                tile.climate = tribe_to_climate(tribe);
            }
        }
        i += 1;
    }
}

pub(super) fn populate_starting_board(
    tiles: &mut BoardTiles,
    tribes: &mut IndexMap<PlayerId, TribeState>,
    starting_tribes: &[TribeType],
    capital_cells: &[i32],
    size: i32,
) {
    mark_capitals(tiles, capital_cells);
    // Capital/City Setup
    for (i, &cap) in capital_cells.iter().enumerate() {
        let tribe = starting_tribes[i];
        let pid = (i + 1) as i32;
        use crate::states::CityState;
        let mut city = CityState::default();
        city.idx = cap;
        city.owner = pid;
        city.level = if tribe == TribeType::Luxidoor { 3 } else { 1 };
        city.population = if tribe == TribeType::Luxidoor { 5 } else { 0 };
        city.production = city.level;
        city.border_size = 1;

        let territory = get_square_indices(cap, city.border_size, size);
        city._territory = territory.clone();

        let cap_coords = tiles[&cap].coords;
        if let Some(t) = tribes.get_mut(&pid) {
            t.cities.push(city);
            t.starting_tile_coords = cap_coords;
        }
        claim_territory(tiles, &territory, pid, cap_coords, tribe);
    }

    // Starting units
    use crate::types::UnitType;
    for (i, &cap_idx) in capital_cells.iter().enumerate() {
        let tribe = starting_tribes[i];
        let pid = (i + 1) as i32;
        let unit_type = match tribe {
            TribeType::Hoodrick => UnitType::Archer,
            TribeType::Vengir => UnitType::Swordsman,
            TribeType::Oumaji => UnitType::Rider,
            TribeType::Quetzali => UnitType::Defender,
            TribeType::AiMo => UnitType::MindBender,
            TribeType::Aquarion => UnitType::Amphibian,
            TribeType::Polaris => UnitType::Mooni,
            TribeType::Cymanti => UnitType::Shaman,
            _ => UnitType::Warrior,
        };
        use crate::states::UnitState;
        let mut unit = UnitState::default();
        unit.owner = pid;
        unit.unit_type = unit_type;
        unit.coords = tiles[&cap_idx].coords;
        unit.prev_coords = unit.coords;
        unit.home_coords = Some(unit.coords);
        if let Some(t) = tribes.get_mut(&pid) {
            t.units.push(unit);
        }
        // Fix: Set tile unit owner
        if let Some(tile) = tiles.get_mut(&cap_idx) {
            tile._unit_owner_id = Some(pid);
        }
    }
}
