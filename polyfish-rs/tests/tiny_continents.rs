use polyfish::functions::{get_adjacent_indices, get_plus_sign_indices, get_structure_type_at};
use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::{GameState, MapSize, MapType, ResourceType, StructureType, TerrainType, TribeType};

const STARTING_REQUIREMENTS: [(TribeType, ResourceType, TerrainType, usize); 7] = [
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

#[test]
fn asymmetric_tiny_continents_duels_have_two_playable_starts() {
    for version in [113, 114, 115] {
        check_duels(false, version);
    }
}

#[test]
fn symmetric_tiny_continents_duels_have_two_mirrored_starts() {
    for version in [113, 114, 115] {
        check_duels(true, version);
    }
}

#[test]
fn continents_duel_capitals_are_on_separate_landmasses() {
    let sizes = [
        (MapSize::Tiny, 0, 0),
        (MapSize::Small, 1, 0),
        (MapSize::Normal, 2, 2),
        (MapSize::Large, 3, 2),
        (MapSize::Huge, 4, 4),
        (MapSize::Massive, 9, 8),
    ];
    let pairings = [
        [TribeType::Imperius, TribeType::Bardur],
        [TribeType::Kickoo, TribeType::Aquarion],
        [TribeType::Kickoo, TribeType::Imperius],
        [TribeType::Imperius, TribeType::Kickoo],
    ];
    for (size, asymmetric_islands, symmetric_islands) in sizes {
        for symmetric in [false, true] {
            for tribes in pairings {
                for seed in (0..64).chain([-999, 82, 248, 2026, i64::MIN, i64::MAX]) {
                    let state = generate(MapGenSettings {
                        size,
                        map_type: MapType::Continents,
                        tribes: tribes.to_vec(),
                        seed,
                        version: 115,
                        symmetric,
                    });
                    let case = format!("{size:?}, {tribes:?}, seed {seed}, symmetric {symmetric}");
                    assert_eq!(
                        state.settings.symmetric,
                        symmetric.then_some(true),
                        "{case}"
                    );
                    let capitals = [
                        check_capital(&state, 1, &case),
                        check_capital(&state, 2, &case),
                    ];
                    assert_ne!(capitals[0], capitals[1], "duplicate capitals: {case}");
                    let components = land_components(&state);
                    assert!(
                        components.iter().all(|component| {
                            !component.contains(&capitals[0]) || !component.contains(&capitals[1])
                        }),
                        "capitals share a landmass: {case}"
                    );
                    if symmetric || size == MapSize::Tiny {
                        for (seat, capital) in capitals.iter().enumerate() {
                            let continent = components
                                .iter()
                                .find(|component| component.contains(capital))
                                .unwrap_or_else(|| panic!("missing capital landmass: {case}"));
                            let villages = continent
                                .iter()
                                .filter(|&&idx| is_neutral_village(&state, idx))
                                .count();
                            assert!(
                                villages >= 2,
                                "player {} has {villages} land-connected villages: {case}",
                                seat + 1
                            );
                        }
                    }
                    assert!(
                        state.tiles.values().any(|tile| tile.is_water_terrain()),
                        "no water: {case}"
                    );
                    let islands = components
                        .iter()
                        .filter(|component| {
                            component.len() == 1
                                && get_structure_type_at(&state, component[0])
                                    == Some(StructureType::Village)
                        })
                        .count();
                    assert_eq!(
                        islands,
                        if symmetric {
                            symmetric_islands
                        } else {
                            asymmetric_islands
                        },
                        "offshore islands: {case}"
                    );
                    if symmetric {
                        assert_eq!(capitals[0] + capitals[1], state.tile_count() - 1, "{case}");
                        for (idx, tile) in state.tiles.iter() {
                            let opposite = state.tile_count() - 1 - idx;
                            assert_eq!(
                                tile.terrain_type, state.tiles[&opposite].terrain_type,
                                "terrain mirror at {idx}: {case}"
                            );
                            assert_eq!(
                                is_neutral_village(&state, *idx),
                                is_neutral_village(&state, opposite),
                                "village mirror at {idx}: {case}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn continents_duel_separation_covers_all_playable_tribes() {
    use TribeType::{
        AiMo, Aquarion, Bardur, Cymanti, Elyrion, Hoodrick, Imperius, Kickoo, Luxidoor, Oumaji,
        Polaris, Quetzali, Vengir, XinXi, Yadakk, Zebasi,
    };
    for size in [
        MapSize::Tiny,
        MapSize::Small,
        MapSize::Normal,
        MapSize::Large,
        MapSize::Huge,
        MapSize::Massive,
    ] {
        for tribe in [
            AiMo, Aquarion, Bardur, Cymanti, Elyrion, Hoodrick, Imperius, Kickoo, Luxidoor, Oumaji,
            Polaris, Quetzali, Vengir, XinXi, Yadakk, Zebasi,
        ] {
            for tribes in [[tribe, Imperius], [Imperius, tribe]] {
                for symmetric in [false, true] {
                    for seed in [0, 248] {
                        let case =
                            format!("{size:?}, {tribes:?}, seed {seed}, symmetric {symmetric}");
                        let state = generate(MapGenSettings {
                            size,
                            map_type: MapType::Continents,
                            tribes: tribes.to_vec(),
                            seed,
                            version: 115,
                            symmetric,
                        });
                        let capitals = [
                            check_capital(&state, 1, &case),
                            check_capital(&state, 2, &case),
                        ];
                        assert_ne!(capitals[0], capitals[1], "duplicate capitals: {case}");
                        assert!(
                            land_components(&state).iter().all(|component| {
                                !component.contains(&capitals[0])
                                    || !component.contains(&capitals[1])
                            }),
                            "capitals share a landmass: {case}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn asymmetric_small_continents_can_have_fewer_than_two_villages() {
    // Characterize the existing village shortfall until that route is addressed.
    let state = generate(MapGenSettings {
        size: MapSize::Small,
        map_type: MapType::Continents,
        tribes: vec![TribeType::Imperius, TribeType::Bardur],
        seed: 5,
        version: 115,
        symmetric: false,
    });
    let capital = check_capital(&state, 1, "Small seed 5, asymmetric");
    let components = land_components(&state);
    let continent = components
        .iter()
        .find(|component| component.contains(&capital))
        .expect("capital landmass");
    let villages = continent
        .iter()
        .filter(|&&idx| is_neutral_village(&state, idx))
        .count();
    assert!(
        villages < 2,
        "expected the known village shortfall, found {villages}"
    );
}

#[test]
fn asymmetric_small_continents_gives_imperius_two_starting_fruits() {
    let state = generate(MapGenSettings {
        size: MapSize::Small,
        map_type: MapType::Continents,
        tribes: vec![TribeType::Imperius, TribeType::Oumaji],
        seed: 32,
        version: 115,
        symmetric: false,
    });
    let capital = check_capital(&state, 1, "Small seed 32, asymmetric");
    let fruit = get_adjacent_indices(&state, capital, 1)
        .into_iter()
        .filter(|idx| {
            state.tiles[idx].owner == 1
                && state.tiles[idx].terrain_type == TerrainType::Field
                && state
                    .resources
                    .get(idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|resource| resource.resource_type == ResourceType::Fruit)
        })
        .count();
    assert!(
        fruit >= 2,
        "Imperius needs two owned starting fruits, found {fruit}"
    );
}

#[test]
fn imperius_duels_receive_two_starting_fruits() {
    for map_type in [
        MapType::Drylands,
        MapType::Lakes,
        MapType::Continents,
        MapType::Archipelago,
        MapType::WaterWorld,
        MapType::Pangea,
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
                for tribes in [
                    [TribeType::Imperius, TribeType::Oumaji],
                    [TribeType::Kickoo, TribeType::Imperius],
                    [TribeType::Imperius, TribeType::Kickoo],
                    [TribeType::Imperius, TribeType::Imperius],
                    [TribeType::Bardur, TribeType::Imperius],
                ] {
                    for seed in [-999, -5, 0, 1, 19, 32, 42, 115, 132, 2026] {
                        let state = generate(MapGenSettings {
                            size,
                            map_type,
                            tribes: tribes.to_vec(),
                            seed,
                            version: 115,
                            symmetric,
                        });
                        let case = format!(
                            "{map_type:?} {size:?} symmetric={symmetric} seed={seed} tribes={tribes:?}"
                        );
                        for player in 1..=2 {
                            if tribes[(player - 1) as usize] != TribeType::Imperius {
                                continue;
                            }
                            let capital = state.tribes[&player].starting_tile_coords.idx;
                            let fruit = get_adjacent_indices(&state, capital, 1)
                                .into_iter()
                                .filter(|idx| {
                                    state.tiles[idx].owner == player
                                        && state.tiles[idx].terrain_type == TerrainType::Field
                                        && state
                                            .resources
                                            .get(idx)
                                            .and_then(Option::as_ref)
                                            .is_some_and(|r| r.resource_type == ResourceType::Fruit)
                                })
                                .count();
                            assert!(fruit >= 2, "player {player}, {case}: found {fruit} fruit");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn symmetric_waterworld_repair_preserves_bardur_game() {
    let state = generate(MapGenSettings {
        size: MapSize::Huge,
        map_type: MapType::WaterWorld,
        tribes: vec![TribeType::Bardur, TribeType::Imperius],
        seed: -5,
        version: 115,
        symmetric: true,
    });
    assert_starting_resource(
        &state,
        1,
        ResourceType::Game,
        TerrainType::Forest,
        2,
        "Huge WaterWorld seed -5",
    );
    assert_starting_resource(
        &state,
        2,
        ResourceType::Fruit,
        TerrainType::Field,
        2,
        "Huge WaterWorld seed -5",
    );
}

fn check_capital(state: &GameState, player: i32, case: &str) -> i32 {
    let seat = &state.tribes[&player];
    assert_eq!(seat.cities.len(), 1, "player {player} city: {case}");
    assert_eq!(seat.units.len(), 1, "player {player} units: {case}");
    let index = seat.starting_tile_coords.idx;
    assert_eq!(
        seat.cities[0].idx, index,
        "player {player} city index: {case}"
    );
    assert_eq!(
        seat.cities[0].owner, player,
        "player {player} city owner: {case}"
    );
    assert_eq!(
        seat.units[0].coords.idx, index,
        "player {player} unit index: {case}"
    );
    assert_eq!(
        seat.units[0].owner, player,
        "player {player} unit owner: {case}"
    );
    assert_eq!(
        state.tiles[&index].capital_of, player,
        "capital marker: {case}"
    );
    assert!(
        !state.tiles[&index].is_water_terrain(),
        "capital underwater: {case}"
    );
    assert_eq!(state.tiles[&index].owner, player, "capital owner: {case}");
    index
}

#[test]
fn tiny_continents_capitals_have_their_starting_resources_in_both_seats() {
    for &(tribe, resource, terrain, minimum) in &STARTING_REQUIREMENTS {
        for seat in 0..2 {
            let mut tribes = [TribeType::Oumaji; 2];
            tribes[seat] = tribe;
            for symmetric in [false, true] {
                for version in [113, 114, 115] {
                    for seed in [-999, 0, 8, 42, 248] {
                        let state = generate(MapGenSettings {
                            size: MapSize::Tiny,
                            map_type: MapType::Continents,
                            tribes: tribes.to_vec(),
                            seed,
                            version,
                            symmetric,
                        });
                        let player = seat as i32 + 1;
                        let case = format!(
                            "{tribes:?}, seed {seed}, version {version}, symmetric {symmetric}"
                        );
                        assert_starting_resource(&state, player, resource, terrain, minimum, &case);
                    }
                }
            }
        }
    }
}

#[test]
fn symmetric_tiny_continents_meets_both_tribes_starting_requirements() {
    for &(left, left_resource, left_terrain, left_minimum) in &STARTING_REQUIREMENTS {
        for &(right, right_resource, right_terrain, right_minimum) in &STARTING_REQUIREMENTS {
            for version in [113, 114, 115] {
                for seed in (0..128).chain([-999, 248, i64::MIN, i64::MAX]) {
                    let case = format!(
                        "{left:?}/{right:?}, seed {seed}, version {version}, symmetric true"
                    );
                    let state = std::panic::catch_unwind(|| {
                        generate(MapGenSettings {
                            size: MapSize::Tiny,
                            map_type: MapType::Continents,
                            tribes: vec![left, right],
                            seed,
                            version,
                            symmetric: true,
                        })
                    })
                    .unwrap_or_else(|error| panic!("generation panicked: {case}: {error:?}"));
                    assert_starting_resource(
                        &state,
                        1,
                        left_resource,
                        left_terrain,
                        left_minimum,
                        &case,
                    );
                    assert_starting_resource(
                        &state,
                        2,
                        right_resource,
                        right_terrain,
                        right_minimum,
                        &case,
                    );
                }
            }
        }
    }
}

#[test]
fn symmetric_larger_continents_meets_both_tribes_starting_requirements() {
    for size in [
        MapSize::Small,
        MapSize::Normal,
        MapSize::Large,
        MapSize::Huge,
        MapSize::Massive,
    ] {
        for &(left, left_resource, left_terrain, left_minimum) in &STARTING_REQUIREMENTS {
            for &(right, right_resource, right_terrain, right_minimum) in &STARTING_REQUIREMENTS {
                for version in [113, 114, 115] {
                    for seed in [-999, 0, 8, 42, 248] {
                        let case = format!(
                            "{size:?}, {left:?}/{right:?}, seed {seed}, version {version}, symmetric true"
                        );
                        let state = generate(MapGenSettings {
                            size,
                            map_type: MapType::Continents,
                            tribes: vec![left, right],
                            seed,
                            version,
                            symmetric: true,
                        });
                        let capitals = [
                            check_capital(&state, 1, &case),
                            check_capital(&state, 2, &case),
                        ];
                        assert!(
                            land_components(&state).iter().all(|component| {
                                !component.contains(&capitals[0])
                                    || !component.contains(&capitals[1])
                            }),
                            "capitals share a landmass: {case}"
                        );
                        assert_starting_resource(
                            &state,
                            1,
                            left_resource,
                            left_terrain,
                            left_minimum,
                            &case,
                        );
                        assert_starting_resource(
                            &state,
                            2,
                            right_resource,
                            right_terrain,
                            right_minimum,
                            &case,
                        );
                    }
                }
            }
        }
    }
}

fn assert_starting_resource(
    state: &GameState,
    player: i32,
    resource: ResourceType,
    terrain: TerrainType,
    minimum: usize,
    case: &str,
) {
    let capital = state.tribes[&player].starting_tile_coords.idx;
    let found = get_adjacent_indices(state, capital, 1)
        .into_iter()
        .filter(|idx| {
            state.tiles[idx].owner == player
                && state.tiles[idx].terrain_type == terrain
                && state
                    .resources
                    .get(idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|item| item.resource_type == resource)
        })
        .count();
    assert!(
        found >= minimum,
        "player {player}, {case}: expected {minimum} {resource:?}, found {found}"
    );
    assert!(
        found <= 3,
        "player {player}, {case}: expected at most 3 {resource:?}, found {found}"
    );
}

fn check_duels(symmetric: bool, version: i32) {
    use TribeType::{
        AiMo, Aquarion, Bardur, Cymanti, Elyrion, Hoodrick, Imperius, Kickoo, Luxidoor, Oumaji,
        Polaris, Quetzali, Vengir, XinXi, Yadakk, Zebasi,
    };

    let seeds = (0..256).chain([
        -999,
        i64::from(i32::MIN),
        i64::from(i32::MAX),
        i64::MIN,
        i64::MAX,
    ]);
    let mut pairs = vec![[Imperius, Bardur], [Imperius; 2], [Kickoo, Aquarion]];
    for tribe in [
        AiMo, Aquarion, Bardur, Cymanti, Elyrion, Hoodrick, Imperius, Kickoo, Luxidoor, Oumaji,
        Polaris, Quetzali, Vengir, XinXi, Yadakk, Zebasi,
    ] {
        pairs.push([tribe, Imperius]);
        pairs.push([Imperius, tribe]);
    }
    for seed in seeds {
        for &tribes in &pairs {
            let case = format!("seed {seed}, {tribes:?}, symmetric {symmetric}, version {version}");
            let state = std::panic::catch_unwind(|| {
                generate(MapGenSettings {
                    size: MapSize::Tiny,
                    map_type: MapType::Continents,
                    tribes: tribes.to_vec(),
                    seed,
                    version,
                    symmetric,
                })
            })
            .unwrap_or_else(|error| panic!("generation panicked: {case}: {error:?}"));
            assert_eq!(state.settings.map_type, MapType::Continents, "{case}");
            assert_eq!(
                state.settings.symmetric,
                symmetric.then_some(true),
                "{case}"
            );
            assert_eq!(state.settings.version, version, "{case}");
            assert_eq!(state.settings.seed, seed, "{case}");
            assert_eq!(state.map_size(), 11, "{case}");
            assert_eq!(state.tiles.len(), 121, "{case}");
            assert_eq!(state.tribes.len(), 2, "{case}");
            for (idx, tile) in state.tiles.iter() {
                if tile.terrain_type == TerrainType::Ocean {
                    assert!(
                        get_plus_sign_indices(*idx, state.map_size())
                            .iter()
                            .all(|near| state.tiles[near].is_water_terrain()),
                        "ocean adjacent to land at {idx}: {case}"
                    );
                }
            }

            let capitals = [
                check_start(&state, 1, tribes[0], &case),
                check_start(&state, 2, tribes[1], &case),
            ];
            assert_eq!(
                state
                    .tiles
                    .values()
                    .filter(|tile| tile.capital_of > 0)
                    .count(),
                2,
                "capital marker count: {case}"
            );

            let components = land_components(&state);
            assert_eq!(components.len(), 2, "land component count: {case}");
            for component in components {
                assert_eq!(
                    capitals
                        .iter()
                        .filter(|idx| component.contains(idx))
                        .count(),
                    1,
                    "capitals per continent: {case}"
                );
                let villages = component
                    .iter()
                    .filter(|&&idx| is_neutral_village(&state, idx))
                    .count();
                assert!(
                    (2..=3).contains(&villages),
                    "{villages} neutral villages on a continent: {case}"
                );
            }

            if symmetric {
                assert_eq!(capitals[0] + capitals[1], state.tile_count() - 1, "{case}");
                for (idx, tile) in state.tiles.iter() {
                    let opposite = state.tile_count() - 1 - idx;
                    assert_eq!(
                        tile.terrain_type, state.tiles[&opposite].terrain_type,
                        "terrain mirror at {idx}: {case}"
                    );
                    assert_eq!(
                        is_neutral_village(&state, *idx),
                        is_neutral_village(&state, opposite),
                        "village mirror at {idx}: {case}"
                    );
                }
            }
        }
    }
}

fn check_start(state: &GameState, player: i32, tribe: TribeType, case: &str) -> i32 {
    let seat = &state.tribes[&player];
    assert_eq!(seat.tribe_type, tribe, "player {player}: {case}");
    assert_eq!(seat.cities.len(), 1, "player {player} cities: {case}");
    assert_eq!(seat.units.len(), 1, "player {player} units: {case}");

    let capital = seat.starting_tile_coords;
    let city = &seat.cities[0];
    let unit = &seat.units[0];
    let tile = &state.tiles[&capital.idx];
    assert!(
        (capital.x <= 2 || capital.x >= 8) && (capital.y <= 2 || capital.y >= 8),
        "player {player} capital is not near a corner: {case}"
    );
    assert_eq!(city.idx, capital.idx, "player {player} city: {case}");
    assert_eq!(city.owner, player, "player {player} city owner: {case}");
    assert_eq!(tile.coords, capital, "player {player} capital: {case}");
    assert_eq!(
        tile.capital_of, player,
        "player {player} capital marker: {case}"
    );
    assert_eq!(tile.owner, player, "player {player} capital owner: {case}");
    assert!(
        !tile.is_water_terrain(),
        "player {player} capital is underwater: {case}"
    );
    assert_eq!(
        get_structure_type_at(state, capital.idx),
        Some(StructureType::Village),
        "player {player} capital structure: {case}"
    );
    assert_eq!(
        unit.coords, capital,
        "player {player} starting unit: {case}"
    );
    assert_eq!(unit.owner, player, "player {player} unit owner: {case}");
    assert_eq!(
        unit.home_coords,
        Some(capital),
        "player {player} unit home: {case}"
    );
    capital.idx
}

fn is_neutral_village(state: &GameState, idx: i32) -> bool {
    let tile = &state.tiles[&idx];
    tile.capital_of == 0
        && tile.owner == 0
        && get_structure_type_at(state, idx) == Some(StructureType::Village)
}

fn land_components(state: &GameState) -> Vec<Vec<i32>> {
    let mut seen = vec![false; state.tile_count() as usize];
    let mut components = Vec::new();
    for start in 0..state.tile_count() {
        if seen[start as usize] || state.tiles[&start].is_water_terrain() {
            continue;
        }
        seen[start as usize] = true;
        let mut frontier = vec![start];
        let mut component = Vec::new();
        while let Some(idx) = frontier.pop() {
            component.push(idx);
            for next in get_adjacent_indices(state, idx, 1) {
                if !seen[next as usize] && !state.tiles[&next].is_water_terrain() {
                    seen[next as usize] = true;
                    frontier.push(next);
                }
            }
        }
        components.push(component);
    }
    components
}
