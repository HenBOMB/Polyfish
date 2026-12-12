use polyfish::functions::get_adjacent_indices;
use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::{MapSize, MapType, ResourceType, TerrainType, TribeType};

fn assert_symmetric_drylands_minimum(
    tribe: TribeType,
    resource: ResourceType,
    terrain: TerrainType,
) {
    let state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes: vec![tribe, TribeType::Oumaji],
        seed: 0,
        version: 115,
        symmetric: true,
    });
    let capital = state.tribes[&1].starting_tile_coords.idx;
    let count = get_adjacent_indices(&state, capital, 1)
        .into_iter()
        .filter(|index| {
            state.tiles[index].owner == 1
                && state.tiles[index].terrain_type == terrain
                && state
                    .resources
                    .get(index)
                    .and_then(Option::as_ref)
                    .is_some_and(|item| item.resource_type == resource)
        })
        .count();
    assert!(
        count >= 2,
        "{tribe:?} needs two starting {resource:?}, found {count}"
    );
}

#[test]
fn symmetric_drylands_gives_bardur_two_game() {
    assert_symmetric_drylands_minimum(TribeType::Bardur, ResourceType::Game, TerrainType::Forest);
}

#[test]
fn symmetric_drylands_gives_kickoo_two_fish() {
    assert_symmetric_drylands_minimum(TribeType::Kickoo, ResourceType::Fish, TerrainType::Water);
}
