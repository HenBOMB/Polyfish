use polyfish::mapgen::{
    MapGenSettings, MapgenProfile, generate, generate_for_simulator, generate_with_profile,
};
use polyfish::types::{MapSize, MapType, TribeType};

const SIZES: [MapSize; 6] = [
    MapSize::Tiny,
    MapSize::Small,
    MapSize::Normal,
    MapSize::Large,
    MapSize::Huge,
    MapSize::Massive,
];
const MAP_TYPES: [MapType; 7] = [
    MapType::None,
    MapType::Drylands,
    MapType::Lakes,
    MapType::Continents,
    MapType::Pangea,
    MapType::Archipelago,
    MapType::WaterWorld,
];

fn settings(size: MapSize, map_type: MapType, players: usize, symmetric: bool) -> MapGenSettings {
    MapGenSettings {
        size,
        map_type,
        tribes: vec![TribeType::Imperius; players],
        seed: 0,
        version: 115,
        symmetric,
    }
}

#[test]
fn all_sizes_reject_more_than_six_players_at_every_entry_point() {
    for size in SIZES {
        for map_type in MAP_TYPES {
            for symmetric in [false, true] {
                for players in [7, 197] {
                    let input = settings(size, map_type, players, symmetric);
                    let case =
                        format!("{size:?} {map_type:?}, {players} players, symmetric={symmetric}");
                    for run in [generate as fn(MapGenSettings) -> _, generate_for_simulator] {
                        let error = std::panic::catch_unwind(|| run(input.clone())).unwrap_err();
                        let message = error
                            .downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| error.downcast_ref::<&str>().copied());
                        assert_eq!(message, Some("Maps support at most 6 players"), "{case}");
                    }
                    for profile in [
                        MapgenProfile::Legacy,
                        MapgenProfile::DrylandsEdge,
                        MapgenProfile::DrylandsSpacing,
                        MapgenProfile::DenseDrylands,
                    ] {
                        assert_eq!(
                            generate_with_profile(input.clone(), profile).unwrap_err(),
                            "Maps support at most 6 players",
                            "{case}, profile={profile:?}",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn all_sizes_accept_six_players_on_every_map_type() {
    for size in SIZES {
        for map_type in MAP_TYPES {
            let input = settings(size, map_type, 6, false);
            let _ = generate(input.clone());
            let _ = generate_for_simulator(input.clone());
            assert!(
                generate_with_profile(input, MapgenProfile::Legacy).is_ok(),
                "{size:?} {map_type:?}"
            );
        }
    }
}

#[test]
fn symmetric_duel_with_a_shortfall_keeps_reflected_capitals() {
    let mut input = settings(MapSize::Tiny, MapType::None, 2, true);
    input.tribes = vec![TribeType::Oumaji; 2];
    for seed in [7_943, 248, 0] {
        input.seed = seed;
        let state = generate(input.clone());
        assert_eq!(state.settings.symmetric, Some(true), "seed {seed}");
        let capital = |player| state.tribes[&player].starting_tile_coords.idx;
        assert_eq!(capital(1) + capital(2), state.settings.tile_count - 1);
        assert_eq!(state.tiles[&capital(1)].capital_of, 1);
        assert_eq!(state.tiles[&capital(2)].capital_of, 2);
    }
}

#[test]
fn tiny_pangea_gives_every_player_a_capital() {
    assert_capital_count(MapType::Pangea, 6, 5);
}

#[test]
fn tiny_continents_gives_every_player_a_capital() {
    assert_capital_count(MapType::Continents, 3, 2);
}

fn assert_capital_count(map_type: MapType, players: usize, seed: i64) {
    let mut input = settings(MapSize::Tiny, map_type, players, false);
    input.seed = seed;
    let state = generate(input);
    let actual: usize = state.tribes.values().map(|tribe| tribe.cities.len()).sum();
    assert_eq!(
        actual, players,
        "{map_type:?}, {players} players, seed {seed}"
    );
}
