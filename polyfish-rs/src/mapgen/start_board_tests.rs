use crate::dotnet_rng::DotNetRandom;

use super::{GenTile, InitialBoard, MapSize, MapType, TribeType, board_init, capital_writes};
use super::{initialize, quadrant_capitals, rng_seed};

fn original_prefix(
    size: MapSize,
    map_type: MapType,
    tribes: &[TribeType],
    seed: i64,
) -> (InitialBoard, DotNetRandom) {
    let mut rng = DotNetRandom::new(seed as i32);
    let (size, tile_count, mut map, mut is_land) = board_init::initial_board(size);
    let mut capital_cells = Vec::new();
    if matches!(
        map_type,
        MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::WaterWorld
    ) {
        capital_cells =
            quadrant_capitals::select(size, tribes.len(), &mut |lo, hi| rng.next_range(lo, hi));
        capital_writes::stamp_capitals(&capital_cells, tribes, &mut map, &mut is_land, &|| {
            "capital".to_string()
        });
    }
    let mut village_map = board_init::empty_settlements(tile_count);
    capital_writes::mark_capitals(&capital_cells, &mut village_map);
    (
        InitialBoard {
            size,
            tile_count,
            map,
            is_land,
            capital_cells,
            village_map,
        },
        rng,
    )
}

fn tile_fields(
    tile: &GenTile,
) -> (
    i32,
    super::super::TerrainType,
    Option<&str>,
    Option<TribeType>,
    Option<TribeType>,
) {
    (
        tile.idx,
        tile.terrain_type,
        tile.above.as_deref(),
        tile.tribe_affinity,
        tile.orig_tribe_affinity,
    )
}

#[test]
fn preserves_original_prefix_board_and_rng() {
    let sizes = [
        MapSize::Tiny,
        MapSize::Small,
        MapSize::Normal,
        MapSize::Large,
        MapSize::Huge,
        MapSize::Massive,
    ];
    let map_types = [
        MapType::None,
        MapType::Drylands,
        MapType::Lakes,
        MapType::Continents,
        MapType::Archipelago,
        MapType::WaterWorld,
        MapType::Pangea,
    ];
    let seeds = [
        i64::MIN,
        i64::from(i32::MIN) - 1,
        i64::from(i32::MIN),
        -1,
        0,
        42,
        i64::from(i32::MAX),
        i64::from(i32::MAX) + 1,
        i64::MAX,
    ];
    for size in sizes {
        for map_type in map_types {
            for players in [0, 1, 2, 4, 5, 9, 10, 16, 20] {
                let tribes: Vec<_> = [TribeType::Imperius, TribeType::Bardur, TribeType::Oumaji]
                    .into_iter()
                    .cycle()
                    .take(players)
                    .collect();
                for seed in seeds {
                    let (expected, expected_rng) = original_prefix(size, map_type, &tribes, seed);
                    let mut rng = DotNetRandom::new(rng_seed(seed));
                    let board = initialize(
                        size,
                        map_type,
                        &tribes,
                        &mut |lo, hi| rng.next_range(lo, hi),
                        &|| "capital".to_string(),
                    );
                    let case = (size, map_type, players, seed);
                    assert_eq!(board.size, expected.size, "{case:?}");
                    assert_eq!(board.tile_count, expected.tile_count, "{case:?}");
                    assert_eq!(board.capital_cells, expected.capital_cells, "{case:?}");
                    assert_eq!(board.is_land, expected.is_land, "{case:?}");
                    assert_eq!(board.village_map, expected.village_map, "{case:?}");
                    assert!(
                        board
                            .map
                            .iter()
                            .map(tile_fields)
                            .eq(expected.map.iter().map(tile_fields)),
                        "{case:?}"
                    );
                    assert_eq!(rng, expected_rng, "{case:?}");
                }
            }
        }
    }
}
