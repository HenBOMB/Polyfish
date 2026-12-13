use super::*;
use crate::functions::adjacent_indices;
use crate::{MapSize, MapType, StructureType, functions::get_structure_type_at};
use strum::IntoEnumIterator;

fn fresh(cfg: &MapGenSettings, profile: MapgenProfile) -> GameState {
    let starts = reserve::build(cfg.size.get_size(), &cfg.tribes);
    select(cfg, profile, starts, None)
}

fn check_start(board: &GameState, pid: i32, tribe: TribeType) {
    use ResourceType::{Crop, Fish, Fruit, Game, Spores};
    use TerrainType::{Field, Forest, Water};
    use TribeType::*;
    let player = &board.tribes[&pid];
    let cap = player.starting_tile_coords;
    assert_eq!(player.tribe_type, tribe);
    assert_eq!(player.cities.len(), 1);
    assert_eq!(player.cities[0].idx, cap.idx);
    assert_eq!(player.units.len(), 1);
    assert_eq!(player.units[0].coords, cap);
    assert_eq!(board.tiles[&cap.idx].capital_of, pid);
    let territory = &player.cities[0]._territory;
    let mut expected = adjacent_indices(board.settings.size, cap.idx, 1)
        .filter(|&i| matches_site(board, i, pid, tribe));
    assert_eq!(
        locate(board, pid, tribe, cap.idx, territory),
        (expected.next().unwrap_or(-1), expected.next().unwrap_or(-1)),
    );
    assert_eq!(
        get_structure_type_at(board, cap.idx),
        Some(StructureType::Village)
    );
    let (kind, terrain, minimum) = match tribe {
        Imperius => (Fruit, Field, 2),
        Bardur | Elyrion => (Game, Forest, 2),
        Zebasi => (Crop, Field, 1),
        Kickoo | Aquarion => (Fish, Water, 2),
        Cymanti => (Spores, Field, 2),
        _ => return,
    };
    let found = board
        .tiles
        .iter()
        .filter(|(i, t)| {
            t.owner == pid
                && t.capital_of == 0
                && t.terrain_type == terrain
                && (t.coords.x - cap.x).abs().max((t.coords.y - cap.y).abs()) == 1
                && board
                    .resources
                    .get(i)
                    .and_then(Option::as_ref)
                    .is_some_and(|r| r.resource_type == kind)
        })
        .count();
    assert!(
        (minimum..=3).contains(&found),
        "{tribe:?}, player {pid}, found {found}"
    );
}

#[test]
fn no_draft_all_sizes_routes_counts_and_tribes() {
    for size in MapSize::iter() {
        for map_type in MapType::iter() {
            for n in 1..=6 {
                for shift in 0..16 {
                    let tribes = (0..n)
                        .map(|i| TribeType::from(2 + (i + shift) % 16))
                        .collect();
                    let cfg = MapGenSettings {
                        size,
                        map_type,
                        tribes,
                        symmetric: shift % 2 == 1,
                        version: if shift % 2 == 0 { 113 } else { 114 },
                        seed: i64::MIN,
                    };
                    let board = fresh(&cfg, MapgenProfile::Legacy);
                    assert_eq!(board.settings.seed, cfg.seed);
                    assert_eq!(board.tiles.len(), size.get_size().pow(2) as usize);
                    assert_eq!(
                        board
                            .tiles
                            .values()
                            .filter(|tile| tile.capital_of != 0)
                            .count(),
                        n as usize
                    );
                    for (i, &tribe) in cfg.tribes.iter().enumerate() {
                        check_start(&board, i as i32 + 1, tribe);
                    }
                }
            }
        }
    }
}

fn home(board: &GameState, pid: i32) -> Vec<i32> {
    let cap = board.tribes[&pid].starting_tile_coords.idx;
    let mut seen = vec![false; board.tiles.len()];
    seen[cap as usize] = true;
    let mut queue = vec![cap];
    let mut connected = vec![];
    while let Some(i) = queue.pop() {
        connected.push(i);
        for j in adjacent_indices(board.settings.size, i, 1) {
            if !seen[j as usize] && !board.tiles[&j].is_water_terrain() {
                seen[j as usize] = true;
                queue.push(j);
            }
        }
    }
    connected
}

#[test]
fn continents_fresh_duels_keep_separate_playable_homes() {
    use TribeType::*;
    let choices = [
        Imperius, Bardur, Zebasi, Kickoo, Aquarion, Cymanti, Elyrion, Oumaji,
    ];
    for size in MapSize::iter() {
        for symmetric in [false, true] {
            for a in choices {
                for b in choices {
                    let cfg = MapGenSettings {
                        size,
                        symmetric,
                        tribes: vec![a, b],
                        map_type: MapType::Continents,
                        version: 115,
                        seed: i64::MAX,
                    };
                    let board = fresh(&cfg, MapgenProfile::Legacy);
                    check_start(&board, 1, a);
                    check_start(&board, 2, b);
                    let village = |i| {
                        get_structure_type_at(&board, i) == Some(StructureType::Village)
                            && board.tiles[&i].owner == 0
                    };
                    let first = home(&board, 1);
                    let second = home(&board, 2);
                    assert!(!first.contains(&second[0]));
                    for mainland in [&first, &second] {
                        assert!(mainland.iter().filter(|&&i| village(i)).count() >= 2);
                    }
                    let w = size.get_size();
                    for (i, t) in board.tiles.iter() {
                        if symmetric {
                            let other = w * w - 1 - i;
                            assert_eq!(t.terrain_type, board.tiles[&other].terrain_type);
                            assert_eq!(village(*i), village(other));
                        }
                        if !t.is_water_terrain() && !first.contains(i) && !second.contains(i) {
                            assert!(village(*i));
                            assert!(
                                adjacent_indices(w, *i, 1)
                                    .all(|j| board.tiles[&j].is_water_terrain())
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn symmetric_recovery_mirrors_matching_resource_quotas() {
    use TribeType::*;
    for size in MapSize::iter() {
        for tribe in [Imperius, Bardur, Elyrion, Kickoo, Aquarion, Cymanti, Zebasi] {
            let cfg = MapGenSettings {
                size,
                symmetric: true,
                tribes: vec![tribe, tribe],
                map_type: MapType::Drylands,
                ..Default::default()
            };
            let board = fresh(&cfg, MapgenProfile::Legacy);
            check_start(&board, 1, tribe);
            check_start(&board, 2, tribe);
            let last = size.get_size().pow(2) - 1;
            let resource = |k| {
                board.resources.get(&k).and_then(Option::as_ref).map(|r| r.resource_type)
            };
            for k in 0..=last {
                assert_eq!(resource(k), resource(last - k), "{size:?} {tribe:?} tile {k}");
            }
        }
    }
}

#[test]
fn fresh_drylands_preserves_profile() {
    for size in MapSize::iter() {
        for profile in [
            MapgenProfile::Legacy,
            MapgenProfile::DrylandsEdge,
            MapgenProfile::DrylandsSpacing,
            MapgenProfile::DenseDrylands,
        ] {
            let cfg = MapGenSettings {
                size,
                tribes: vec![TribeType::Kickoo, TribeType::Imperius],
                map_type: MapType::Drylands,
                symmetric: false,
                ..Default::default()
            };
            let board = fresh(&cfg, profile);
            assert_eq!(board.settings.mapgen_profile, profile);
            let w = size.get_size();
            let settlements: Vec<_> = board
                .tiles
                .iter()
                .filter(|(i, _)| get_structure_type_at(&board, **i) == Some(StructureType::Village))
                .collect();
            for (i, t) in board.tiles.iter() {
                if t.capital_of != 0 || t.is_water_terrain() {
                    continue;
                }
                let village = get_structure_type_at(&board, *i) == Some(StructureType::Village);
                let eligible = profile.village_edge_allows(*i, w)
                    && !settlements.iter().any(|(j, s)| {
                        i != *j && profile.blocks_village(*i, **j, w, s.capital_of != 0)
                    });
                assert_eq!(eligible, village, "{size:?} {profile:?} tile {i}");
            }
        }
    }
}
