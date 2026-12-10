use super::GenTile;
use crate::{TerrainType, functions::get_square_indices};

pub(super) fn visit_unoccupied(
    map: &mut [GenTile],
    center: i32,
    radius: i32,
    width: i32,
    choose: &mut impl FnMut(TerrainType) -> Option<String>,
) {
    let sites = get_square_indices(center, radius, width);
    let mut slot = 0;
    while slot < sites.len() {
        let tile = &mut map[sites[slot] as usize];
        if tile.above.is_none() {
            if let Some(tag) = choose(tile.terrain_type) {
                tile.above = Some(tag);
            }
        }
        slot += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_only_untagged_tiles_in_row_major_square() {
        let mut map: Vec<_> = (0..16).map(GenTile::new).collect();
        map[0].above = Some("capital".to_string());
        map[5].above = Some("village".to_string());
        map[6].terrain_type = TerrainType::Forest;
        let mut calls = Vec::new();
        visit_unoccupied(&mut map, 5, 1, 4, &mut |terrain| {
            calls.push(terrain);
            (terrain != TerrainType::Forest).then(|| calls.len().to_string())
        });

        assert_eq!(calls.len(), 7);
        assert_eq!(calls[3], TerrainType::Forest);
        for (index, tag) in [
            (0, "capital"),
            (1, "1"),
            (2, "2"),
            (4, "3"),
            (5, "village"),
            (8, "5"),
            (9, "6"),
            (10, "7"),
        ] {
            assert_eq!(map[index].above.as_deref(), Some(tag));
        }
        for index in [3, 6, 7, 11, 12, 13, 14, 15] {
            assert_eq!(map[index].above, None);
        }
        assert_eq!(map[6].terrain_type, TerrainType::Forest);
    }
}
