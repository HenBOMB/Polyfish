use super::{GenTile, MapgenProfile, village_eligibility};
use crate::TerrainType;

fn mark(settlements: &mut [i32], index: i32) {
    settlements[index as usize] = 1;
}

fn finish(map: &mut [GenTile], index: i32, make_tag: &impl Fn() -> String) {
    let tile = &mut map[index as usize];
    if tile.terrain_type == TerrainType::Forest {
        tile.terrain_type = TerrainType::Field;
    }
    tile.above = Some(make_tag());
}

fn place_on_board(
    mut candidates: Vec<i32>,
    draw: &mut impl FnMut(usize) -> usize,
    map: &mut [GenTile],
    settlements: &mut [i32],
    profile: MapgenProfile,
    width: i32,
    make_tag: &impl Fn() -> String,
) {
    while !candidates.is_empty() {
        let selected = candidates[draw(candidates.len())];
        mark(settlements, selected);
        profile.prune_village_candidates(&mut candidates, selected, width);
        finish(map, selected, make_tag);
    }
}

pub(super) fn place_post_terrain(
    tile_count: i32,
    width: i32,
    profile: MapgenProfile,
    map: &mut [GenTile],
    land: &[bool],
    settlements: &mut [i32],
    draw: &mut impl FnMut(usize) -> usize,
    make_tag: &impl Fn() -> String,
) {
    let candidates =
        village_eligibility::collect(tile_count, width, profile, map, land, settlements);
    place_on_board(candidates, draw, map, settlements, profile, width, make_tag);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapgen::village_placement;
    use crate::types::TribeType;
    use std::cell::Cell;

    #[test]
    fn post_terrain_matches_former_phase() {
        for width in [1, 11, 14, 16, 18, 20, 30] {
            for profile in [
                MapgenProfile::Legacy,
                MapgenProfile::DrylandsEdge,
                MapgenProfile::DrylandsSpacing,
                MapgenProfile::DenseDrylands,
            ] {
                let cells = width * width;
                let mut map: Vec<_> = (0..cells)
                    .map(|index| {
                        let mut tile = GenTile::new(index);
                        tile.terrain_type = match index % 5 {
                            0 => TerrainType::Mountain,
                            1 => TerrainType::Wetland,
                            2 => TerrainType::Forest,
                            3 => TerrainType::Field,
                            _ => TerrainType::Ice,
                        };
                        tile.above = Some("old-tag".into());
                        tile.tribe_affinity = Some(TribeType::Imperius);
                        tile.orig_tribe_affinity = Some(TribeType::Bardur);
                        tile
                    })
                    .collect();
                let mut settlements: Vec<_> = (0..cells)
                    .map(|index| {
                        if index == cells / 4 {
                            2
                        } else if index == cells / 2 {
                            1
                        } else {
                            0
                        }
                    })
                    .collect();
                let land: Vec<_> = (0..cells).map(|index| index % 9 != 0).collect();
                let mut old_map = map.clone();
                let mut old_settlements = settlements.clone();
                let mut old_draws = Vec::new();
                let candidates = village_eligibility::collect(
                    cells,
                    width,
                    profile,
                    &old_map,
                    &land,
                    &old_settlements,
                );
                village_placement::place(
                    candidates,
                    &mut |len| {
                        old_draws.push(len);
                        len / 2
                    },
                    &mut |index| old_settlements[index as usize] = 1,
                    |mut candidates, index| {
                        profile.prune_village_candidates(&mut candidates, index, width);
                        candidates
                    },
                    &mut |index| {
                        let tile = &mut old_map[index as usize];
                        if tile.terrain_type == TerrainType::Forest {
                            tile.terrain_type = TerrainType::Field;
                        }
                        tile.above = Some("village".to_string());
                    },
                );

                let mut draws = Vec::new();
                let tags = Cell::new(0);
                place_post_terrain(
                    cells,
                    width,
                    profile,
                    &mut map,
                    &land,
                    &mut settlements,
                    &mut |len| {
                        draws.push(len);
                        len / 2
                    },
                    &|| {
                        tags.set(tags.get() + 1);
                        "village".to_string()
                    },
                );
                assert_eq!(draws, old_draws);
                assert_eq!(tags.get(), draws.len());
                assert_eq!(settlements, old_settlements);
                for (tile, old) in map.iter().zip(&old_map) {
                    assert_eq!(tile.idx, old.idx);
                    assert_eq!(tile.terrain_type, old.terrain_type);
                    assert_eq!(tile.above, old.above);
                    assert_eq!(tile.tribe_affinity, old.tribe_affinity);
                    assert_eq!(tile.orig_tribe_affinity, old.orig_tribe_affinity);
                }
            }
        }
    }
}
