use super::{GenTile, MapgenProfile, village_placement};

pub(super) fn collect(
    tile_count: i32,
    width: i32,
    profile: MapgenProfile,
    map: &[GenTile],
    is_land: &[bool],
    settlements: &[i32],
) -> Vec<i32> {
    village_placement::collect(tile_count, |index| {
        profile.village_candidate_allows(
            index,
            width,
            map[index as usize].terrain_type,
            is_land[index as usize],
            settlements,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::{GenTile, MapgenProfile, collect};
    use crate::TerrainType;
    use crate::mapgen::placement::village_terrain_allows;

    #[test]
    fn matches_the_previous_candidate_filter() {
        let terrains = [
            TerrainType::Field,
            TerrainType::Forest,
            TerrainType::Mountain,
            TerrainType::Ice,
        ];
        for width in [11, 14, 30] {
            let tile_count = width * width;
            let map: Vec<_> = (0..tile_count)
                .map(|index| {
                    let mut tile = GenTile::new(index);
                    tile.terrain_type = terrains[index as usize % terrains.len()];
                    tile
                })
                .collect();
            let land: Vec<_> = (0..tile_count).map(|index| index % 5 != 3).collect();
            let mut settlements = vec![0; tile_count as usize];
            settlements[(tile_count / 2) as usize] = 2;
            settlements[(tile_count / 4) as usize] = 1;
            settlements[(tile_count * 3 / 4) as usize] = -1;
            for profile in [
                MapgenProfile::Legacy,
                MapgenProfile::DrylandsEdge,
                MapgenProfile::DrylandsSpacing,
                MapgenProfile::DenseDrylands,
            ] {
                let expected: Vec<_> = (0..tile_count)
                    .filter(|&index| {
                        let terrain = map[index as usize].terrain_type;
                        let legal_terrain = if profile.is_legacy() {
                            terrain != TerrainType::Mountain
                        } else {
                            village_terrain_allows(terrain)
                        };
                        land[index as usize]
                            && settlements[index as usize] == 0
                            && legal_terrain
                            && profile.village_edge_allows(index, width)
                            && settlements.iter().enumerate().all(|(settlement, &status)| {
                                status == 0
                                    || !profile.blocks_village(index, settlement as i32, width, status == 2)
                            })
                    })
                    .collect();
                assert_eq!(collect(tile_count, width, profile, &map, &land, &settlements), expected);
            }
        }
    }

    #[test]
    fn keeps_ordinary_and_capital_clearance_distinct() {
        let width = 11;
        let profile = MapgenProfile::DenseDrylands;
        let mut settlements = vec![0; (width * width) as usize];
        let candidate = 5 * width + 5;
        let settlement = (5 * width + 3) as usize;
        settlements[settlement] = 1;
        assert!(profile.village_candidate_allows(candidate, width, TerrainType::Field, true, &settlements));
        settlements[settlement] = 2;
        assert!(!profile.village_candidate_allows(candidate, width, TerrainType::Field, true, &settlements));
    }
}
