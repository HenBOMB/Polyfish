use crate::types::{MapSize, MapType, TribeType};

use super::{GenTile, board_init, capital_writes, quadrant_capitals};

pub(super) struct InitialBoard {
    pub(super) size: i32,
    pub(super) tile_count: i32,
    pub(super) map: Vec<GenTile>,
    pub(super) is_land: Vec<bool>,
    pub(super) capital_cells: Vec<i32>,
    pub(super) village_map: Vec<i32>,
}

pub(super) fn rng_seed(seed: i64) -> i32 {
    seed as i32
}

pub(super) fn initialize(
    map_size: MapSize,
    map_type: MapType,
    tribes: &[TribeType],
    draw: &mut impl FnMut(i32, i32) -> i32,
    capital_tag: &impl Fn() -> String,
) -> InitialBoard {
    let (size, tile_count, mut map, mut is_land) = board_init::initial_board(map_size);
    let mut capital_cells = Vec::new();
    if matches!(
        map_type,
        MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::WaterWorld
    ) {
        capital_cells = quadrant_capitals::select(size, tribes.len(), draw);
        capital_writes::stamp_capitals(&capital_cells, tribes, &mut map, &mut is_land, capital_tag);
    }
    let mut village_map = board_init::empty_settlements(tile_count);
    capital_writes::mark_capitals(&capital_cells, &mut village_map);
    InitialBoard {
        size,
        tile_count,
        map,
        is_land,
        capital_cells,
        village_map,
    }
}

#[cfg(test)]
#[path = "start_board_tests.rs"]
mod tests;
