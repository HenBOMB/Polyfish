use super::GenTile;
use crate::TerrainType;

fn allows_terrain(terrain: TerrainType, target: TerrainType) -> bool {
    terrain == target
        || matches!(
            terrain,
            TerrainType::Field | TerrainType::Forest | TerrainType::Mountain | TerrainType::Water
        )
}

fn allows_candidate(tile: &GenTile, index: i32, capital: i32, terrain: TerrainType) -> bool {
    index != capital && tile.above.is_none() && allows_terrain(tile.terrain_type, terrain)
}

fn collect_drylands(
    map: &[GenTile],
    square: &[i32],
    capital: i32,
    terrain: TerrainType,
) -> Vec<i32> {
    let mut candidates = Vec::new();
    let mut slot = 0;
    while slot < square.len() {
        let index = square[slot];
        if allows_candidate(&map[index as usize], index, capital, terrain) {
            candidates.push(index);
        }
        slot += 1;
    }
    candidates
}

fn remove_from_prefix(candidates: &mut [i32], pick: usize, remaining: usize) -> i32 {
    let index = candidates[pick];
    let mut source = pick + 1;
    while source < remaining {
        candidates.swap(source - 1, source);
        source += 1;
    }
    index
}

fn place_drylands(
    map: &mut [GenTile],
    candidates: &mut [i32],
    needed: i32,
    terrain: TerrainType,
    draw: &mut impl FnMut(usize) -> usize,
    make_tag: &impl Fn() -> String,
) {
    let mut remaining = candidates.len();
    let mut placed = 0;
    while placed < needed && remaining != 0 {
        let pick = draw(remaining);
        let index = remove_from_prefix(candidates, pick, remaining);
        remaining -= 1;
        let tile = &mut map[index as usize];
        tile.terrain_type = terrain;
        tile.above = Some(make_tag());
        placed += 1;
    }
}

pub(super) fn place_drylands_from_square(
    map: &mut [GenTile],
    square: &[i32],
    capital: i32,
    needed: i32,
    terrain: TerrainType,
    draw: &mut impl FnMut(usize) -> usize,
    make_tag: &impl Fn() -> String,
) {
    let mut candidates = collect_drylands(map, square, capital, terrain);
    place_drylands(map, &mut candidates, needed, terrain, draw, make_tag);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn keeps_stable_pick_order_and_writes_only_selected_candidates() {
        let mut map: Vec<_> = (0..8).map(GenTile::new).collect();
        map[2].above = Some("village".to_string());
        let mut candidates = [5, 4, 0, 1, 7];
        let calls = Cell::new(0);
        place_drylands(
            &mut map,
            &mut candidates,
            3,
            TerrainType::Water,
            &mut |len| {
                let call = calls.get();
                assert_eq!(len, 5 - call);
                calls.set(call + 1);
                [1, 1, 0][call]
            },
            &|| calls.get().to_string(),
        );
        assert_eq!(calls.get(), 3);
        for (index, tag) in [(4, "1"), (0, "2"), (5, "3")] {
            assert_eq!(map[index].above.as_deref(), Some(tag));
            assert_eq!(map[index].terrain_type, TerrainType::Water);
        }
        assert_eq!(&candidates[..2], &[1, 7]);
        assert_eq!(map[2].above.as_deref(), Some("village"));
        for index in [1, 2, 3, 6, 7] {
            assert_eq!(map[index].terrain_type, TerrainType::Ocean);
        }
    }

    #[test]
    fn skips_tagged_tiles_and_capital_and_stops_when_square_is_exhausted() {
        let mut map: Vec<_> = (0..5).map(GenTile::new).collect();
        for tile in &mut map {
            tile.terrain_type = TerrainType::Field;
        }
        map[1].above = Some("village".to_string());
        map[2].terrain_type = TerrainType::Ocean;
        let calls = Cell::new(0);
        let mut draw = |length| {
            assert_eq!(length, 1);
            calls.set(calls.get() + 1);
            0
        };
        let tag = || "fish".to_string();
        let square = [0, 1, 2, 3];
        place_drylands_from_square(&mut map, &square, 0, 0, TerrainType::Water, &mut draw, &tag);
        place_drylands_from_square(&mut map, &[], 0, 2, TerrainType::Water, &mut draw, &tag);
        assert_eq!(calls.get(), 0);
        place_drylands_from_square(&mut map, &square, 0, 2, TerrainType::Water, &mut draw, &tag);
        assert_eq!(calls.get(), 1);
        assert_eq!(map[0].terrain_type, TerrainType::Field);
        assert_eq!(map[0].above, None);
        assert_eq!(map[1].terrain_type, TerrainType::Field);
        assert_eq!(map[1].above.as_deref(), Some("village"));
        assert_eq!(map[2].above, None);
        assert_eq!(map[3].above.as_deref(), Some("fish"));
        assert_eq!(map[3].terrain_type, TerrainType::Water);
        assert_eq!(map[4].above, None);
    }
}
