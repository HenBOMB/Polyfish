use crate::types::MapSize;

use super::GenTile;

pub(super) fn initial_board(map_size: MapSize) -> (i32, i32, Vec<GenTile>, Vec<bool>) {
    let size = map_size.get_size();
    let tile_count = size * size;
    let mut map = Vec::with_capacity(tile_count as usize);
    let mut index = 0;
    while index < tile_count {
        map.push(GenTile::new(index));
        index += 1;
    }
    let is_land = vec![false; tile_count as usize];
    (size, tile_count, map, is_land)
}

pub(super) fn empty_settlements(tile_count: i32) -> Vec<i32> {
    vec![0; tile_count as usize]
}
