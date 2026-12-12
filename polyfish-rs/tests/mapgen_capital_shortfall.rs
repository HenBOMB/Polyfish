use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::types::{MapSize, MapType, TribeType};

// These characterize known shortfalls until the supported-input policy is resolved.
fn capital_count(map_type: MapType, requested: usize) -> usize {
    let state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type,
        tribes: vec![TribeType::Imperius; requested],
        seed: 0,
        version: 115,
        symmetric: false,
    });
    state.tribes.values().map(|tribe| tribe.cities.len()).sum()
}

#[test]
fn drylands_tiny_seed_zero_capital_shortfall() {
    let requested = 17;
    let actual = capital_count(MapType::Drylands, requested);
    println!("Drylands Tiny seed 0: requested {requested} capitals, generated {actual}");
    assert_eq!(
        actual, 16,
        "requested {requested} capitals, generated {actual}"
    );
}

#[test]
fn pangea_tiny_seed_zero_capital_shortfall() {
    let requested = 10;
    let actual = capital_count(MapType::Pangea, requested);
    println!("Pangea Tiny seed 0: requested {requested} capitals, generated {actual}");
    assert_eq!(
        actual, 7,
        "requested {requested} capitals, generated {actual}"
    );
}

#[test]
fn pangea_tiny_nine_players_seed_zero_capital_shortfall() {
    let requested = 9;
    let actual = capital_count(MapType::Pangea, requested);
    println!("Pangea Tiny seed 0: requested {requested} capitals, generated {actual}");
    assert_eq!(
        actual, 7,
        "requested {requested} capitals, generated {actual}"
    );
}
