use polyfish::functions::get_adjacent_indices;
use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::{GameState, MapSize, MapType, ResourceType, TerrainType, TribeType};

const QUOTAS: [(TribeType, ResourceType, TerrainType, usize); 7] = [
    (
        TribeType::Imperius,
        ResourceType::Fruit,
        TerrainType::Field,
        2,
    ),
    (
        TribeType::Bardur,
        ResourceType::Game,
        TerrainType::Forest,
        2,
    ),
    (
        TribeType::Elyrion,
        ResourceType::Game,
        TerrainType::Forest,
        2,
    ),
    (TribeType::Zebasi, ResourceType::Crop, TerrainType::Field, 1),
    (TribeType::Kickoo, ResourceType::Fish, TerrainType::Water, 2),
    (
        TribeType::Aquarion,
        ResourceType::Fish,
        TerrainType::Water,
        2,
    ),
    (
        TribeType::Cymanti,
        ResourceType::Spores,
        TerrainType::Field,
        2,
    ),
];

fn count_owned(
    state: &GameState,
    player: i32,
    resource: ResourceType,
    terrain: TerrainType,
) -> usize {
    let capital = state.tribes[&player].starting_tile_coords.idx;
    get_adjacent_indices(state, capital, 1)
        .into_iter()
        .filter(|index| {
            state.tiles[index].owner == player
                && state.tiles[index].terrain_type == terrain
                && state
                    .resources
                    .get(index)
                    .and_then(Option::as_ref)
                    .is_some_and(|item| item.resource_type == resource)
        })
        .count()
}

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
    let count = count_owned(&state, 1, resource, terrain);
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

#[test]
fn tiny_continents_multiplayer_gives_inland_kickoo_two_fish() {
    let state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Continents,
        tribes: vec![
            TribeType::Oumaji,
            TribeType::Oumaji,
            TribeType::Oumaji,
            TribeType::Oumaji,
            TribeType::Kickoo,
        ],
        seed: 3,
        version: 115,
        symmetric: false,
    });
    assert_eq!(state.tribes[&5].cities.len(), 1);
    assert!(count_owned(&state, 5, ResourceType::Fish, TerrainType::Water) >= 2);
}

#[test]
fn tiny_continents_multiplayer_gives_last_imperius_a_capital_and_two_fruit() {
    for (seed, players) in [(2, 3), (0, 5), (80, 6)] {
        let mut tribes = vec![TribeType::Oumaji; players - 1];
        tribes.push(TribeType::Imperius);
        let state = generate(MapGenSettings {
            size: MapSize::Tiny,
            map_type: MapType::Continents,
            tribes,
            seed,
            version: 115,
            symmetric: false,
        });
        for player in 1..=players as i32 {
            let seat = &state.tribes[&player];
            assert_eq!(seat.cities.len(), 1, "seed {seed}, player {player}");
            let tile = &state.tiles[&seat.starting_tile_coords.idx];
            let interior = 2..state.settings.size - 2;
            assert!(
                interior.contains(&tile.coords.x) && interior.contains(&tile.coords.y),
                "seed {seed}, player {player}, capital {:?}",
                tile.coords
            );
            assert_eq!(tile.capital_of, player);
            assert_eq!(tile.owner, player);
        }
        assert!(
            count_owned(
                &state,
                players as i32,
                ResourceType::Fruit,
                TerrainType::Field
            ) >= 2,
            "seed {seed}"
        );
    }
}

#[test]
fn symmetric_strategist_starts_repair_the_old_shortfalls() {
    use TribeType::*;
    for (seed, tribes) in [
        (1_410_008, [Imperius, Bardur]),
        (1_617_002, [Bardur, Oumaji]),
    ] {
        let state = generate(MapGenSettings {
            size: MapSize::Tiny,
            map_type: MapType::Drylands,
            tribes: tribes.to_vec(),
            seed,
            symmetric: true,
            ..Default::default()
        });
        for (seat, tribe) in tribes.into_iter().enumerate() {
            if let Some(&(_, resource, terrain, minimum)) = QUOTAS.iter().find(|q| q.0 == tribe) {
                assert!(
                    count_owned(&state, seat as i32 + 1, resource, terrain) >= minimum,
                    "seed {seed}, {tribe:?}"
                );
            }
        }
    }
}

#[test]
fn duels_meet_all_seven_minimums() {
    for map_type in [
        MapType::Drylands,
        MapType::Lakes,
        MapType::Pangea,
        MapType::Continents,
        MapType::Archipelago,
        MapType::WaterWorld,
    ] {
        for size in [
            MapSize::Tiny,
            MapSize::Small,
            MapSize::Normal,
            MapSize::Large,
            MapSize::Huge,
            MapSize::Massive,
        ] {
            for symmetric in [false, true] {
                for (left, &(tribe, ..)) in QUOTAS.iter().enumerate() {
                    let opponent = QUOTAS[(left + 3) % QUOTAS.len()].0;
                    for seed in [0, 1, 2, 5, 32, 115] {
                        let state = generate(MapGenSettings {
                            size,
                            map_type,
                            tribes: vec![tribe, opponent],
                            seed,
                            version: 115,
                            symmetric,
                        });
                        for (player, kind) in [(1, tribe), (2, opponent)] {
                            let &(_, resource, terrain, minimum) =
                                QUOTAS.iter().find(|quota| quota.0 == kind).unwrap();
                            let player_state = &state.tribes[&player];
                            let case = format!(
                                "{map_type:?} {size:?}, {tribe:?}/{opponent:?}, seed {seed}, symmetric={symmetric}, player {player}"
                            );
                            assert_eq!(player_state.cities.len(), 1, "{case}");
                            let capital = player_state.starting_tile_coords.idx;
                            assert_eq!(state.tiles[&capital].capital_of, player, "{case}");
                            let count = count_owned(&state, player, resource, terrain);
                            assert!(
                                count >= minimum,
                                "{case}: expected {minimum} {resource:?}, found {count}"
                            );
                        }
                    }
                }
            }
        }
    }
}
