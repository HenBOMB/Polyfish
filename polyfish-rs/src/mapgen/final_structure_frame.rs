use super::players::Seat;
use crate::coords::Coords;
use crate::states::{BoardTiles, PlayerId, UnitState};
use crate::types::{TribeType, UnitType};

pub(super) fn preserve<Structures>(
    structures: Structures,
    finish: &mut impl FnMut(),
) -> Structures {
    finish();
    structures
}

fn starting_unit(tribe: TribeType, owner: PlayerId, coords: Coords) -> UnitState {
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
    let mut unit = UnitState::default();
    unit.owner = owner;
    unit.unit_type = unit_type;
    unit.coords = coords;
    unit.prev_coords = coords;
    unit.home_coords = Some(coords);
    unit
}

pub(super) fn populate_starting_board(
    tiles: &mut BoardTiles,
    seats: &mut [Seat],
    starting_tribes: &[TribeType],
    capital_cells: &[i32],
) {
    // Capital/City Setup
    for (seat, &tribe) in seats.iter_mut().zip(starting_tribes) {
        let city = &mut seat.city;
        city.level = if tribe == TribeType::Luxidoor { 3 } else { 1 };
        city.population = if tribe == TribeType::Luxidoor { 5 } else { 0 };
        city.production = city.level;
        city.border_size = 1;
    }

    for (i, &cap_idx) in capital_cells.iter().enumerate() {
        let tribe = starting_tribes[i];
        let pid = (i + 1) as i32;
        let unit = starting_unit(tribe, pid, tiles[&cap_idx].coords);
        seats[i].player.units.push(unit);
        if let Some(tile) = tiles.get_mut(&cap_idx) {
            tile._unit_owner_id = Some(pid);
        }
    }
}
