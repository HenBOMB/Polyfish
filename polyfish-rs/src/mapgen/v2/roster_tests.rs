use super::*;
use crate::types::MapSize;
use std::collections::HashSet;

const SIZES: [MapSize; 6] = [
    MapSize::Tiny,
    MapSize::Small,
    MapSize::Normal,
    MapSize::Large,
    MapSize::Huge,
    MapSize::Massive,
];
const PROFILES: [MapgenProfile; 4] = [
    MapgenProfile::Legacy,
    MapgenProfile::DrylandsEdge,
    MapgenProfile::DrylandsSpacing,
    MapgenProfile::DenseDrylands,
];

fn cfg(size: MapSize, tribes: Vec<TribeType>, seed: i64, symmetric: bool) -> MapGenSettings {
    MapGenSettings {
        size,
        map_type: MapType::Drylands,
        tribes,
        seed,
        version: 115,
        symmetric,
    }
}

fn distance(a: i32, b: i32, w: i32) -> i32 {
    (a % w - b % w).abs().max((a / w - b / w).abs())
}

fn structure(s: &GameState, i: i32) -> Option<StructureType> {
    s.structures
        .get(&i)
        .and_then(|v| v.as_ref())
        .map(|v| v.structure_type)
}

fn resource(s: &GameState, i: i32) -> Option<ResourceType> {
    s.resources
        .get(&i)
        .and_then(|v| v.as_ref())
        .map(|v| v.resource_type)
}

fn capitals(s: &GameState, count: usize) -> Vec<i32> {
    (1..=count)
        .map(|id| s.tribes[&(id as i32)].cities[0].idx)
        .collect()
}

#[test]
fn roster_domain_and_profile_gating() {
    use TribeType::*;
    let roster = [Imperius, Bardur, Zebasi, Kickoo, Cymanti, Elyrion, Oumaji];
    for size in SIZES {
        for count in 0..=7 {
            for symmetric in [false, true] {
                let input = cfg(size, roster[..count].to_vec(), 17, symmetric);
                for profile in PROFILES {
                    let accepted = count <= 6
                        && (profile == MapgenProfile::Legacy || (count == 2 && !symmetric));
                    let result = drylands(&input, profile);
                    assert_eq!(
                        result.is_some(),
                        accepted,
                        "{size:?} {count} {symmetric} {profile:?}"
                    );
                    if let Some(state) = result {
                        assert_eq!(
                            state.tiles.len(),
                            (size.get_size() * size.get_size()) as usize
                        );
                        assert_eq!(
                            state.settings.symmetric == Some(true),
                            symmetric && count == 2
                        );
                        assert_eq!(state.settings.mapgen_profile, profile);
                    }
                }
            }
        }
    }
}

#[test]
fn starts_have_distinct_owned_quotas_and_quadrants() {
    use ResourceType::*;
    use TribeType::*;
    let cases = [
        (
            vec![Imperius, Bardur, Zebasi, Kickoo, Cymanti, Elyrion],
            vec![
                (Fruit, 2),
                (Game, 2),
                (Crop, 1),
                (Fish, 2),
                (Spores, 2),
                (Game, 2),
            ],
        ),
        (vec![Imperius; 6], vec![(Fruit, 2); 6]),
        (vec![Bardur; 6], vec![(Game, 2); 6]),
        (vec![Kickoo; 6], vec![(Fish, 2); 6]),
        (vec![Cymanti; 6], vec![(Spores, 2); 6]),
        (vec![Zebasi; 6], vec![(Crop, 1); 6]),
    ];
    for size in SIZES {
        let w = size.get_size();
        for (roster, quotas) in &cases {
            for count in 1..=6 {
                let input = cfg(size, roster[..count].to_vec(), 19, false);
                let state = drylands(&input, MapgenProfile::Legacy).unwrap();
                let caps = capitals(&state, count);
                let mut quadrants = HashSet::new();
                let mut reserved = HashSet::new();
                for (seat, &cap) in caps.iter().enumerate() {
                    let id = seat as i32 + 1;
                    let quadrant = crate::mapgen::capital_spawn_quadrant(cap, w, count)
                        .expect("capital outside spawn quadrants");
                    assert!(quadrants.insert(quadrant), "{size:?} {count} {caps:?}");
                    let (kind, minimum) = quotas[seat];
                    let owned: Vec<_> = (0..w * w)
                        .filter(|&i| {
                            distance(i, cap, w) <= 1
                                && state.tiles[&i].owner == id
                                && resource(&state, i) == Some(kind)
                        })
                        .collect();
                    assert!(
                        owned.len() >= minimum,
                        "{size:?} {count} seat {seat} {kind:?}: {owned:?}"
                    );
                    for &i in owned.iter().take(minimum) {
                        assert!(reserved.insert(i));
                    }
                }
            }
        }
    }
}

#[test]
fn limited_ruin_pass_reaches_the_interior() {
    let input = cfg(
        MapSize::Massive,
        vec![TribeType::Imperius, TribeType::Bardur],
        0,
        true,
    );
    let state = drylands(&input, MapgenProfile::Legacy).unwrap();
    let ruins: Vec<_> = (0..900)
        .filter(|&i| structure(&state, i) == Some(StructureType::Ruin))
        .collect();
    assert!(ruins.iter().any(|&i| (300..600).contains(&i)), "{ruins:?}");
}

#[test]
fn mirrored_ruins_do_not_touch() {
    for (size, seed) in [(MapSize::Small, 50), (MapSize::Normal, 4)] {
        let input = cfg(
            size,
            vec![TribeType::Imperius, TribeType::Bardur],
            seed,
            true,
        );
        let state = drylands(&input, MapgenProfile::Legacy).unwrap();
        let w = size.get_size();
        let ruins: Vec<_> = (0..w * w)
            .filter(|&i| structure(&state, i) == Some(StructureType::Ruin))
            .collect();
        for (n, &r) in ruins.iter().enumerate() {
            assert!(
                ruins[..n].iter().all(|&s| distance(r, s, w) > 1),
                "{ruins:?}"
            );
        }
    }
}

#[test]
fn ruin_budgets_by_size() {
    for (size, budget) in SIZES.into_iter().zip([4, 5, 7, 9, 11, 23]) {
        for symmetric in [false, true] {
            let input = cfg(size, vec![TribeType::Imperius; 2], 42, symmetric);
            let state = drylands(&input, MapgenProfile::Legacy).unwrap();
            let count = (0..size.get_size().pow(2))
                .filter(|&i| structure(&state, i) == Some(StructureType::Ruin))
                .count();
            assert!(count <= budget, "{size:?} {symmetric}: {count} > {budget}");
            if !symmetric && size == MapSize::Massive {
                assert_eq!(count, budget);
            }
        }
    }
}

#[test]
fn orientations_rotation_and_village_geometry() {
    use TribeType::*;
    for size in SIZES {
        let w = size.get_size();
        let mut orientations = HashSet::new();
        for seed in 0..16 {
            let input = cfg(size, vec![Imperius, Bardur], seed, false);
            let state = drylands(&input, MapgenProfile::Legacy).unwrap();
            let first = capitals(&state, 2)[0];
            orientations.insert((first % w < w / 2, first / w < w / 2));
        }
        assert_eq!(orientations.len(), 4, "{size:?}");
        for (profile, symmetric) in PROFILES
            .into_iter()
            .map(|p| (p, false))
            .chain([(MapgenProfile::Legacy, true)])
        {
            let state =
                drylands(&cfg(size, vec![Imperius, Bardur], 23, symmetric), profile).unwrap();
            let caps = capitals(&state, 2);
            let villages: Vec<_> = (0..w * w)
                .filter(|&i| {
                    structure(&state, i) == Some(StructureType::Village)
                        && state.tiles[&i].capital_of == 0
                })
                .collect();
            assert!(!villages.is_empty(), "{size:?} {profile:?}");
            for (n, &v) in villages.iter().enumerate() {
                assert!(profile.village_edge_allows(v, w));
                assert!(caps.iter().all(|&c| !profile.blocks_village(v, c, w, true)));
                assert!(
                    villages[..n]
                        .iter()
                        .all(|&u| !profile.blocks_village(v, u, w, false))
                );
            }
            if symmetric {
                assert_eq!(caps[0] + caps[1], w * w - 1);
                for i in 0..w * w {
                    let j = w * w - 1 - i;
                    assert_eq!(state.tiles[&i].terrain_type, state.tiles[&j].terrain_type);
                    assert_eq!(resource(&state, i), resource(&state, j));
                    assert_eq!(structure(&state, i), structure(&state, j));
                }
            }
        }
    }
}
