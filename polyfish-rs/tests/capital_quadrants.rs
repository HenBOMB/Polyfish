use polyfish::mapgen::{MapGenSettings, capital_spawn_quadrant, generate};
use polyfish::{MapSize, MapType, TribeType};
use std::collections::HashSet;

#[test]
fn drylands_capitals_occupy_distinct_spawn_regions() {
    for size in [
        MapSize::Tiny,
        MapSize::Small,
        MapSize::Normal,
        MapSize::Large,
        MapSize::Huge,
        MapSize::Massive,
    ] {
        let max_players = if size == MapSize::Tiny { 6 } else { 16 };
        for count in 1..=max_players {
            for seed in [-999, -5, 0, 1, 19, 42, 115, 2026] {
                let state = generate(MapGenSettings {
                    size,
                    map_type: MapType::Drylands,
                    tribes: vec![TribeType::Imperius; count],
                    seed,
                    symmetric: false,
                    ..Default::default()
                });
                let mut regions = HashSet::new();
                for tile in state.tiles.values().filter(|tile| tile.capital_of > 0) {
                    let region = capital_spawn_quadrant(tile.coords.idx, size.get_size(), count)
                        .unwrap_or_else(|| {
                            panic!(
                                "capital outside region: {size:?} {count} {seed} {:?}",
                                tile.coords
                            )
                        });
                    assert!(
                        regions.insert(region),
                        "duplicate region {region}: {size:?} {count} {seed}"
                    );
                }
                assert_eq!(
                    regions.len(),
                    count,
                    "missing capital: {size:?} {count} {seed}"
                );
            }
        }
    }
}
