use super::{GenTile, PRIMARY_RESOURCE_CAP};
use crate::functions::get_square_indices;

fn matches_tile(tile: &GenTile, matches: &impl Fn(&Option<String>) -> bool) -> bool {
    matches(&tile.above)
}

fn collect_matches(
    map: &[GenTile],
    sites: &[i32],
    matches: &impl Fn(&Option<String>) -> bool,
) -> Vec<i32> {
    let mut candidates = Vec::new();
    let mut slot = 0;
    while slot < sites.len() {
        let index = sites[slot];
        if matches_tile(&map[index as usize], matches) {
            candidates.push(index);
        }
        slot += 1;
    }
    candidates
}

fn clear_excess(
    map: &mut [GenTile],
    candidates: &mut [i32],
    draw: &mut impl FnMut(usize) -> usize,
) {
    let mut remaining = candidates.len();
    while remaining > PRIMARY_RESOURCE_CAP {
        let pick = draw(remaining);
        let index = candidates[pick];
        remaining -= 1;
        candidates.swap(pick, remaining);
        let tile = &mut map[index as usize];
        tile.above = None;
    }
}

pub(super) fn trim_primary(
    map: &mut [GenTile],
    center: i32,
    width: i32,
    matches: &impl Fn(&Option<String>) -> bool,
    draw: &mut impl FnMut(usize) -> usize,
) {
    let sites = get_square_indices(center, 1, width);
    let mut candidates = collect_matches(map, &sites, matches);
    clear_excess(map, &mut candidates, draw);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_swap_remove_draw_order() {
        let mut map: Vec<_> = (0..16).map(GenTile::new).collect();
        for idx in [0, 1, 2, 4, 5, 6, 8, 10, 15] {
            map[idx].above = Some("fruit".to_string());
        }
        map[9].above = Some("village".to_string());
        let mut draws = [(8, 3), (7, 3), (6, 1), (5, 0), (4, 3)].into_iter();
        trim_primary(
            &mut map,
            5,
            4,
            &|tag| tag.as_deref() == Some("fruit"),
            &mut |len| {
                let (expected, index) = draws.next().unwrap();
                assert_eq!(len, expected);
                index
            },
        );
        assert_eq!(draws.next(), None);
        for index in [0, 1, 4, 8, 10] {
            assert_eq!(map[index].above, None);
        }
        for index in [2, 5, 6, 15] {
            assert_eq!(map[index].above.as_deref(), Some("fruit"));
        }
        assert_eq!(map[9].above.as_deref(), Some("village"));
    }

    #[test]
    fn keeps_empty_tags_distinct_from_absent_tags() {
        let mut map: Vec<_> = (0..4).map(GenTile::new).collect();
        for tile in &mut map[..3] {
            tile.above = Some(String::new());
        }
        trim_primary(
            &mut map,
            0,
            2,
            &|tag| tag.as_deref() == Some(""),
            &mut |_| panic!("a square with only three matching tags must use no draws"),
        );
        assert!(map[..3]
            .iter()
            .all(|tile| tile.above.as_deref() == Some("")));
        assert_eq!(map[3].above, None);
    }
}
