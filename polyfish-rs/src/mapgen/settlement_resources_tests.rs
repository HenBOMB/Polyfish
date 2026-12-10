use super::*;
use crate::types::TerrainType;
use strum::IntoEnumIterator;

fn previous_loop(map: &mut [GenTile], settlements: &[i32], width: i32, rng: &mut DotNetRandom) {
    let positions: Vec<_> = (0..width * width)
        .filter(|&center| settlements[center as usize] > 0)
        .collect();
    for &center in &positions {
        let tribe = map[center as usize]
            .tribe_affinity
            .unwrap_or(TribeType::Luxidoor);
        let primary = primary_resource(tribe);
        let mut count = resource_chooser::prepare(map, center, width, primary);
        resources::visit_settlement(map, center, width, &mut |inner, terrain| {
            resource_chooser::choose(rng, &mut count, tribe, primary, inner, terrain)
        });
    }
}

#[test]
fn extracted_phase_matches_previous_overlapping_settlement_visits() {
    let terrains: Vec<_> = TerrainType::iter().collect();
    let tribes: Vec<_> = TribeType::iter().collect();
    for width in [1, 4, 11, 30] {
        let tile_count = width * width;
        for statuses in [
            [0, -1, 0, 0, -2, 0],
            [1, 0, 2, 1, -1, 0],
            [1, 1, 1, 2, 1, 1],
        ] {
            let settlements: Vec<_> = statuses
                .into_iter()
                .cycle()
                .take(tile_count as usize)
                .collect();
            let initial: Vec<_> = (0..tile_count)
                .map(|index| {
                    let mut tile = GenTile::new(index);
                    let slot = index as usize;
                    tile.terrain_type = terrains[slot % terrains.len()];
                    tile.tribe_affinity = (slot % 3 != 0).then_some(tribes[slot % tribes.len()]);
                    tile.orig_tribe_affinity = (slot % 2 == 0).then_some(TribeType::Cymanti);
                    tile.above = match slot % 11 {
                        0 => Some("capital".to_string()),
                        1 => Some("village".to_string()),
                        2 => Some("fruit".to_string()),
                        3 => Some("été".to_string()),
                        _ => None,
                    };
                    tile
                })
                .collect();
            for seed in [i32::MIN, -9, 0, 41, i32::MAX] {
                let mut expected = initial.clone();
                let mut actual = initial.clone();
                let mut expected_rng = DotNetRandom::new(seed);
                let mut actual_rng = expected_rng.clone();
                previous_loop(&mut expected, &settlements, width, &mut expected_rng);
                visit_all(
                    &mut actual,
                    &settlements,
                    tile_count,
                    width,
                    &mut actual_rng,
                );
                assert_eq!(actual_rng, expected_rng);
                for (tile, expected) in actual.iter().zip(&expected) {
                    assert_eq!(tile.idx, expected.idx);
                    assert_eq!(tile.terrain_type, expected.terrain_type);
                    assert_eq!(tile.tribe_affinity, expected.tribe_affinity);
                    assert_eq!(tile.orig_tribe_affinity, expected.orig_tribe_affinity);
                    assert_eq!(tile.above, expected.above);
                }
            }
        }
    }
}
