use super::GenTile;
use crate::{TerrainType, dotnet_rng::DotNetRandom, functions::get_square_indices};

pub(super) trait ResourceRoll {
    fn roll(
        &self,
        rng: &mut DotNetRandom,
        count: &mut usize,
        inner: bool,
        terrain: TerrainType,
    ) -> Option<String>;
}

fn visit_unoccupied_with_roll(
    map: &mut [GenTile],
    center: i32,
    radius: i32,
    width: i32,
    chooser: &impl ResourceRoll,
    rng: &mut DotNetRandom,
    count: &mut usize,
) {
    let sites = get_square_indices(center, radius, width);
    let inner = radius == 1;
    let mut slot = 0;
    while slot < sites.len() {
        let tile = &mut map[sites[slot] as usize];
        if tile.above.is_none() {
            if let Some(tag) = chooser.roll(rng, count, inner, tile.terrain_type) {
                tile.above = Some(tag);
            }
        }
        slot += 1;
    }
}

pub(super) fn visit_settlement_with_roll(
    map: &mut [GenTile],
    center: i32,
    width: i32,
    chooser: &impl ResourceRoll,
    rng: &mut DotNetRandom,
    count: &mut usize,
) {
    visit_unoccupied_with_roll(map, center, 1, width, chooser, rng, count);
    visit_unoccupied_with_roll(map, center, 2, width, chooser, rng, count);
}

// Reference kernel for the existing capture and differential tests.
#[allow(dead_code)]
pub(super) fn visit_unoccupied(
    map: &mut [GenTile],
    center: i32,
    radius: i32,
    width: i32,
    choose: &mut impl FnMut(bool, TerrainType) -> Option<String>,
) {
    let sites = get_square_indices(center, radius, width);
    let inner = radius == 1;
    let mut slot = 0;
    while slot < sites.len() {
        let tile = &mut map[sites[slot] as usize];
        if tile.above.is_none() {
            if let Some(tag) = choose(inner, tile.terrain_type) {
                tile.above = Some(tag);
            }
        }
        slot += 1;
    }
}

#[allow(dead_code)]
pub(super) fn visit_settlement(
    map: &mut [GenTile],
    center: i32,
    width: i32,
    choose: &mut impl FnMut(bool, TerrainType) -> Option<String>,
) {
    visit_unoccupied(map, center, 1, width, choose);
    visit_unoccupied(map, center, 2, width, choose);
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
        visit_unoccupied(&mut map, 5, 1, 4, &mut |inner, terrain| {
            assert!(inner);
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

    #[test]
    fn visits_both_radii_with_one_choice_state() {
        let mut map: Vec<_> = (0..25).map(GenTile::new).collect();
        map[12].above = Some("village".to_string());
        let mut calls = Vec::new();
        visit_settlement(&mut map, 12, 5, &mut |inner, _| {
            calls.push(inner);
            (calls.len() == 1).then(|| "fruit".to_string())
        });
        assert_eq!(&calls[..8], &[true; 8]);
        assert_eq!(&calls[8..], &[false; 23]);
        assert_eq!(map[6].above.as_deref(), Some("fruit"));
        assert_eq!(map[12].above.as_deref(), Some("village"));
    }
}
