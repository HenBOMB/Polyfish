use polyfish::functions::{get_adjacent_indices, get_plus_sign_indices, get_structure_type_at};
use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::{GameState, MapSize, MapType, ResourceType, StructureType, TerrainType, TribeType};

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
fn symmetric_mixed_tribes_can_lose_starting_fish() {
    // Characterize the resource shortfall until the starting-resource fix lands.
    let state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Continents,
        tribes: vec![TribeType::Imperius, TribeType::Kickoo],
        seed: 8,
        version: 115,
        symmetric: true,
    });
    let capital = state.tribes[&2].starting_tile_coords.idx;
    let fish = get_adjacent_indices(&state, capital, 1)
        .into_iter()
        .filter(|idx| {
            state.tiles[idx].owner == 2
                && state.tiles[idx].terrain_type == TerrainType::Water
                && state
                    .resources
                    .get(idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|resource| resource.resource_type == ResourceType::Fish)
        })
        .count();
    assert_eq!(fish, 0);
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
            let state = generate(MapGenSettings {
                size: MapSize::Tiny,
                map_type: MapType::Continents,
                tribes: tribes.to_vec(),
                seed,
                version,
                symmetric,
            });
            let case = format!("seed {seed}, {tribes:?}, symmetric {symmetric}, version {version}");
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
