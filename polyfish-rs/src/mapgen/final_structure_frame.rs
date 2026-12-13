use crate::coords::Coords;
use crate::states::{PlayerId, UnitState};
use crate::types::{TribeType, UnitType};

pub(super) fn preserve<Structures>(
    structures: Structures,
    finish: &mut impl FnMut(),
) -> Structures {
    finish();
    structures
}

pub(super) fn starting_unit(tribe: TribeType, owner: PlayerId, coords: Coords) -> UnitState {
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
