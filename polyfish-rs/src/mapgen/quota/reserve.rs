use crate::{ResourceType, TerrainType, TribeType};

pub(in crate::mapgen) struct Start {
    pub capital: i32,
    pub first: i32,
    pub second: i32,
    pub terrain: TerrainType,
    pub resource: ResourceType,
    pub count: i32,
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
