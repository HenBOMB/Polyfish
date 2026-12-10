use super::GenTile;
use crate::TerrainType;

fn target_excluded(map: &[GenTile], settlements: &[i32], index: i32) -> bool {
    map[index as usize].above.is_some() || settlements[index as usize] > 0
}

fn write_tag(map: &mut [GenTile], index: i32, tag: String) {
    let tile = &mut map[index as usize];
    tile.above = Some(tag);
}

pub(super) fn try_place(
    map: &mut [GenTile],
    settlements: &[i32],
    index: i32,
    can_place_in_water: bool,
    neighbors_permit: &impl Fn(&[GenTile], &[i32], i32) -> bool,
    make_tag: &impl Fn() -> String,
) -> Option<bool> {
    let terrain = map[index as usize].terrain_type;
    let is_water = terrain == TerrainType::Water || terrain == TerrainType::Ocean;
    if target_excluded(map, settlements, index) || (is_water && !can_place_in_water) {
        return None;
    }
    if !neighbors_permit(map, settlements, index) {
        return None;
    }
    write_tag(map, index, make_tag());
    Some(is_water)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn ruin_targets_require_empty_tag_and_nonpositive_status() {
        let mut tile = GenTile::new(0);
        for status in [-1, 0, 1, 2] {
            assert_eq!(
                target_excluded(std::slice::from_ref(&tile), &[status], 0),
                status > 0
            );
        }
        tile.above = Some("village".to_string());
        assert!(target_excluded(&[tile], &[], 0));
    }

    #[test]
    fn ruin_attempt_matches_previous_checks_and_writes() {
        for terrain in [TerrainType::Field, TerrainType::Water, TerrainType::Ocean] {
            for status in [-1, 0, 1, 2] {
                for existing in [None, Some("village"), Some("ruin")] {
                    for can_place_in_water in [false, true] {
                        for allowed_neighbors in [false, true] {
                            let mut tile = GenTile::new(0);
                            tile.terrain_type = terrain;
                            tile.above = existing.map(str::to_owned);
                            let mut map = [tile];
                            let adjacency_calls = Cell::new(0);
                            let tag_calls = Cell::new(0);
                            let result = try_place(
                                &mut map,
                                &[status],
                                0,
                                can_place_in_water,
                                &|_, _, _| {
                                    adjacency_calls.set(adjacency_calls.get() + 1);
                                    allowed_neighbors
                                },
                                &|| {
                                    tag_calls.set(tag_calls.get() + 1);
                                    "ruin".to_string()
                                },
                            );
                            let water = matches!(terrain, TerrainType::Water | TerrainType::Ocean);
                            let check_neighbors =
                                existing.is_none() && status <= 0 && (!water || can_place_in_water);
                            let place = check_neighbors && allowed_neighbors;
                            assert_eq!(adjacency_calls.get(), u8::from(check_neighbors));
                            assert_eq!(tag_calls.get(), u8::from(place));
                            assert_eq!(result, place.then_some(water));
                            assert_eq!(
                                map[0].above.as_deref(),
                                if place { Some("ruin") } else { existing }
                            );
                            assert_eq!(map[0].terrain_type, terrain);
                        }
                    }
                }
            }
        }
    }
}
