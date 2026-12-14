use super::super::capital_resources::reserved_start;
use crate::{ResourceType, TerrainType, TribeType};

pub(in crate::mapgen) struct Start {
    pub capital: i32,
    pub first: i32,
    pub second: i32,
    pub terrain: TerrainType,
    pub resource: ResourceType,
    pub count: i32,
}

fn sites(width: i32, seat: i32, duel: bool) -> (i32, i32, i32) {
    if duel && seat == 1 {
        // Diagonals leave the reflected horizontal pair free for the other tribe.
        let cap = (width - 3) * width + (width - 3);
        (cap, cap - width - 1, cap - width + 1)
    } else {
        reserved_start(width, seat)
    }
}

fn start(width: i32, seat: i32, duel: bool, tribe: TribeType) -> Start {
    let (capital, first, second) = sites(width, seat, duel);
    for_sites(capital, first, second, tribe)
}

pub(in crate::mapgen) fn for_sites(
    capital: i32,
    first: i32,
    second: i32,
    tribe: TribeType,
) -> Start {
    use ResourceType::{Crop, Fish, Fruit, Game, Spores};
    use TerrainType::{Field, Forest, Water};
    use TribeType::*;
    let (resource, terrain, count) = match tribe {
        Imperius => (Fruit, Field, 2),
        Bardur | Elyrion => (Game, Forest, 2),
        Zebasi => (Crop, Field, 1),
        Kickoo | Aquarion => (Fish, Water, 2),
        Cymanti => (Spores, Field, 2),
        _ => (ResourceType::None, Field, 0),
    };
    Start {
        capital,
        first,
        second,
        terrain,
        resource,
        count,
    }
}

pub(super) fn build(width: i32, tribes: &[TribeType]) -> Vec<Start> {
    let mut starts = Vec::with_capacity(tribes.len());
    while starts.len() < tribes.len() {
        let seat = starts.len();
        let entry = start(width, seat as i32, tribes.len() == 2, tribes[seat]);
        starts.push(entry);
    }
    starts
}
