use polyfish::mapgen::{
    MapGenSettings, MapgenProfile, generate, generate_for_simulator, generate_with_profile,
};
use polyfish::types::{MapSize, MapType, TribeType};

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
fn tiny_rejects_more_than_six_players_at_every_entry_point() {
    for map_type in [
        MapType::None,
        MapType::Drylands,
        MapType::Lakes,
        MapType::Continents,
        MapType::Pangea,
        MapType::Archipelago,
        MapType::WaterWorld,
    ] {
        for symmetric in [false, true] {
            for players in [7, 17] {
                let input = settings(MapSize::Tiny, map_type, players, symmetric);
                for run in [generate as fn(MapGenSettings) -> _, generate_for_simulator] {
                    let error = std::panic::catch_unwind(|| run(input.clone())).unwrap_err();
                    let message = error
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| error.downcast_ref::<&str>().copied());
                    assert_eq!(message, Some("Tiny maps support at most 6 players"));
                }
                for profile in [
                    MapgenProfile::Legacy,
                    MapgenProfile::DrylandsEdge,
                    MapgenProfile::DrylandsSpacing,
                    MapgenProfile::DenseDrylands,
                ] {
                    assert_eq!(
                        generate_with_profile(input.clone(), profile).unwrap_err(),
                        "Tiny maps support at most 6 players"
                    );
                }
            }
        }
    }
}

#[test]
fn tiny_accepts_six_players_on_every_map_type() {
    for map_type in [
        MapType::None,
        MapType::Drylands,
        MapType::Lakes,
        MapType::Continents,
        MapType::Pangea,
        MapType::Archipelago,
        MapType::WaterWorld,
    ] {
        let input = settings(MapSize::Tiny, map_type, 6, false);
        let _ = generate(input.clone());
        let _ = generate_for_simulator(input.clone());
        assert!(generate_with_profile(input, MapgenProfile::Legacy).is_ok());
    }
}

#[test]
fn larger_maps_still_accept_seven_players() {
    let input = settings(MapSize::Small, MapType::Drylands, 7, false);
    let _ = generate(input.clone());
    let _ = generate_for_simulator(input.clone());
    assert!(generate_with_profile(input, MapgenProfile::Legacy).is_ok());
}

#[test]
fn tiny_player_limit_does_not_yet_guarantee_all_capitals() {
    // Characterize the existing shortfalls until an approved fix replaces this test.
    for (map_type, players, seed, expected) in
        [(MapType::Pangea, 6, 5, 4), (MapType::Continents, 3, 2, 2)]
    {
        let mut input = settings(MapSize::Tiny, map_type, players, false);
        input.seed = seed;
        let state = generate(input);
        let actual: usize = state.tribes.values().map(|tribe| tribe.cities.len()).sum();
        assert_eq!(
            actual, expected,
            "{map_type:?}, {players} players, seed {seed}"
        );
    }
}

#[test]
fn symmetric_tiny_continents_duel_can_still_lose_a_capital() {
    // Characterize the existing shortfall until an approved fix replaces this test.
    let mut input = settings(MapSize::Tiny, MapType::Continents, 2, true);
    input.tribes = vec![TribeType::Imperius, TribeType::Bardur];
    input.seed = 248;
    let state = generate(input);
    assert_eq!(
        state
            .tiles
            .values()
            .filter(|tile| tile.capital_of > 0)
            .count(),
        1
    );
}
