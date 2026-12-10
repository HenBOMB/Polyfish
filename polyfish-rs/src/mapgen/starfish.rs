use super::GenTile;
use crate::TerrainType;

fn eligible(tile: &GenTile) -> bool {
    (tile.terrain_type == TerrainType::Water || tile.terrain_type == TerrainType::Ocean)
        && tile.above.is_none()
}

fn try_place(
    map: &mut [GenTile],
    index: i32,
    neighbors_permit: &impl Fn(&[GenTile], i32) -> bool,
    make_tag: &impl Fn() -> String,
) -> bool {
    if !eligible(&map[index as usize]) {
        return false;
    }
    if !neighbors_permit(map, index) {
        return false;
    }
    let tag = make_tag();
    let tile = &mut map[index as usize];
    tile.above = Some(tag);
    true
}

pub(super) fn place(
    map: &mut [GenTile],
    tile_count: i32,
    starfish_count: i32,
    draw: &mut impl FnMut(i32) -> i32,
    neighbors_permit: &impl Fn(&[GenTile], i32) -> bool,
    make_tag: &impl Fn() -> String,
) {
    let mut attempted = 0;
    let mut placed = 0;
    while attempted < 1000 && placed < starfish_count {
        let index = draw(tile_count);
        if try_place(map, index, neighbors_permit, make_tag) {
            placed += 1;
        }
        attempted += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn skips_tagged_targets_and_respects_both_limits() {
        for (limit, expected_draws) in [(-1, 0), (0, 0), (1, 4), (2, 5), (3, 1000)] {
            let mut map = std::array::from_fn::<_, 5, _>(|index| GenTile::new(index as i32));
            map[0].terrain_type = TerrainType::Water;
            map[0].above = Some("village".to_string());
            map[1].terrain_type = TerrainType::Field;
            map[2].terrain_type = TerrainType::Water;
            map[3].terrain_type = TerrainType::Water;
            map[4].terrain_type = TerrainType::Ocean;
            let mut draws = 0;
            let proximity_calls = Cell::new(0);
            let writes = Cell::new(0);
            place(
                &mut map,
                5,
                limit,
                &mut |count| {
                    assert_eq!(count, 5);
                    let index = draws % count;
                    draws += 1;
                    index
                },
                &|current, index| {
                    assert_eq!(current[index as usize].above, None);
                    proximity_calls.set(proximity_calls.get() + 1);
                    index != 2
                },
                &|| {
                    writes.set(writes.get() + 1);
                    "starfish".to_string()
                },
            );
            assert_eq!(draws, expected_draws);
            let picked = limit.clamp(0, 2);
            let rejected = if limit == 3 {
                200
            } else {
                i32::from(limit > 0)
            };
            assert_eq!(proximity_calls.get(), picked + rejected);
            assert_eq!(writes.get(), picked);
            assert_eq!(map[0].above.as_deref(), Some("village"));
            assert_eq!(map[1].above, None);
            assert_eq!(map[2].above, None);
            assert_eq!(map[3].above.as_deref(), (limit > 0).then_some("starfish"));
            assert_eq!(map[4].above.as_deref(), (limit > 1).then_some("starfish"));
        }
    }
}
