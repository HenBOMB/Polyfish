use super::{get_coords, tribe_to_climate};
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

pub(super) fn populate_starting_board(
    tiles: &mut BoardTiles,
    tribes: &mut IndexMap<PlayerId, TribeState>,
    starting_tribes: &[TribeType],
    capital_cells: &[i32],
    size: i32,
) {
    // Assign capital_of to tiles
    for (i, &cap) in capital_cells.iter().enumerate() {
        let pid = (i + 1) as i32;
        if let Some(tile) = tiles.get_mut(&cap) {
            tile.capital_of = pid;
        }
    }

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

        let mut territory = Vec::new();
        let (cx, cy) = get_coords(cap, size);
        for dy in -city.border_size..=city.border_size {
            for dx in -city.border_size..=city.border_size {
                let nx = cx + dx;
                let ny = cy + dy;
                if nx >= 0 && nx < size && ny >= 0 && ny < size {
                    territory.push(ny * size + nx);
                }
            }
        }
        city._territory = territory.clone();

        let cap_coords = tiles[&cap].coords;
        if let Some(t) = tribes.get_mut(&pid) {
            t.cities.push(city);
            t.starting_tile_coords = cap_coords;
        }
        for idx in territory {
            if let Some(tile) = tiles.get_mut(&idx) {
                tile.owner = pid;
                tile.ruling_city_coords = Some(cap_coords);
                // Allowing this would be cheating
                if tile.terrain_type != TerrainType::Water
                    && tile.terrain_type != TerrainType::Ocean
                {
                    tile.climate = tribe_to_climate(tribe);
                }
            }
        }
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
