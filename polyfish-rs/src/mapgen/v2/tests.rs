use super::*;
use crate::game::Game;
use crate::mapgen::{MapGenSettings, MapgenProfile};
use crate::moves::generate_legal_moves;
use crate::states::GameState;
use crate::types::{MapSize, MapType, TerrainType, TribeType};
use crate::types::{ResourceType, StructureType};

fn settings(tribes: [TribeType; 2], seed: i64) -> MapGenSettings {
    MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes: tribes.to_vec(),
        seed,
        version: 115,
        symmetric: false,
    }
}

fn distance(a: i32, b: i32) -> i32 {
    ((a % 11) - (b % 11)).abs().max(((a / 11) - (b / 11)).abs())
}

fn edge(i: i32) -> i32 {
    let (x, y) = (i % 11, i / 11);
    x.min(y).min(10 - x).min(10 - y)
}

fn resource(state: &GameState, i: i32) -> Option<ResourceType> {
    state
        .resources
        .get(&i)
        .and_then(|v| v.as_ref())
        .map(|v| v.resource_type)
}

fn structure(state: &GameState, i: i32) -> Option<StructureType> {
    state
        .structures
        .get(&i)
        .and_then(|v| v.as_ref())
        .map(|v| v.structure_type)
}

fn capitals(state: &GameState) -> Vec<i32> {
    (1..=2).map(|id| state.tribes[&id].cities[0].idx).collect()
}

fn villages(state: &GameState) -> Vec<i32> {
    (0..121)
        .filter(|&i| {
            structure(state, i) == Some(StructureType::Village) && state.tiles[&i].capital_of == 0
        })
        .collect()
}

fn quota(tribe: TribeType) -> Option<(ResourceType, usize)> {
    use ResourceType::{Crop, Fish, Fruit, Game, Spores};
    use TribeType::{Aquarion, Bardur, Cymanti, Elyrion, Imperius, Kickoo, Zebasi};
    match tribe {
        Imperius => Some((Fruit, 2)),
        Bardur | Elyrion => Some((Game, 2)),
        Zebasi => Some((Crop, 1)),
        Kickoo | Aquarion => Some((Fish, 2)),
        Cymanti => Some((Spores, 2)),
        _ => None,
    }
}

fn primary(tribe: TribeType) -> Option<ResourceType> {
    use ResourceType::{Crop, Fish, Fruit, Game, Spores};
    use TribeType::{
        Aquarion, Bardur, Cymanti, Elyrion, Hoodrick, Imperius, Kickoo, Quetzali, Yadakk, Zebasi,
    };
    match tribe {
        Imperius | Quetzali | Yadakk => Some(Fruit),
        Bardur | Elyrion | Hoodrick => Some(Game),
        Kickoo | Aquarion => Some(Fish),
        Zebasi => Some(Crop),
        Cymanti => Some(Spores),
        _ => None,
    }
}

fn count_near(state: &GameState, center: i32, kind: ResourceType) -> usize {
    (0..121)
        .filter(|&i| distance(i, center) <= 1 && resource(state, i) == Some(kind))
        .count()
}

#[test]
fn entry_domain_and_settings() {
    use TribeType::*;
    let mut s = settings([Imperius, Bardur], 17);
    for profile in [
        MapgenProfile::Legacy,
        MapgenProfile::DrylandsEdge,
        MapgenProfile::DrylandsSpacing,
        MapgenProfile::DenseDrylands,
    ] {
        let state = generate(&s, profile).unwrap();
        assert_eq!(
            (
                state.settings.size,
                state.settings.map_type,
                state.settings.seed,
                state.settings.version
            ),
            (11, MapType::Drylands, 17, 115)
        );
        assert_eq!(state.settings.mapgen_profile, profile);
        assert_ne!(state.settings.symmetric, Some(true));
    }
    s.symmetric = true;
    assert!(generate(&s, MapgenProfile::Legacy).is_some());
    assert!(generate(&s, MapgenProfile::DenseDrylands).is_none());
    s.symmetric = false;
    s.size = MapSize::Small;
    assert!(generate(&s, MapgenProfile::Legacy).is_some());
    s.size = MapSize::Tiny;
    s.map_type = MapType::Lakes;
    assert!(generate(&s, MapgenProfile::Legacy).is_some());
    assert!(generate(&s, MapgenProfile::DenseDrylands).is_none());
    s.map_type = MapType::Drylands;
    for roster in [vec![], vec![Imperius], vec![Imperius, Bardur, Oumaji]] {
        s.tribes = roster;
        assert!(generate(&s, MapgenProfile::Legacy).is_some());
        assert!(generate(&s, MapgenProfile::DenseDrylands).is_none());
    }
    for roster in [[None, Nature], [Imperius, Imperius]] {
        s.tribes = roster.to_vec();
        assert!(generate(&s, MapgenProfile::Legacy).is_some());
    }
}

#[test]
fn reproducible_and_seed_sensitive_at_integer_extremes() {
    use TribeType::*;
    let mut boards = Vec::new();
    for seed in [
        i64::MIN,
        i64::from(i32::MIN),
        -1,
        0,
        1,
        i64::from(i32::MAX),
        i64::MAX,
    ] {
        let s = settings([Imperius, Bardur], seed);
        let a = generate(&s, MapgenProfile::Legacy).unwrap();
        let b = generate(&s, MapgenProfile::Legacy).unwrap();
        let snapshot = |state: &GameState| {
            (0..121)
                .map(|i| {
                    (
                        state.tiles[&i].terrain_type,
                        resource(state, i),
                        structure(state, i),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(snapshot(&a), snapshot(&b), "seed {seed}");
        boards.push(snapshot(&a));
    }
    assert!(boards.windows(2).any(|pair| pair[0] != pair[1]));
}

fn check_start(state: &GameState, roster: [TribeType; 2], seed: i64) {
    assert_eq!(state.tiles.len(), 121);
    let caps = capitals(state);
    assert!(distance(caps[0], caps[1]) >= 3);
    assert_eq!(
        state.tiles.values().filter(|t| t.capital_of != 0).count(),
        2
    );
    for (seat, tribe) in roster.into_iter().enumerate() {
        let id = seat as i32 + 1;
        let player = &state.tribes[&id];
        let city = &player.cities[0];
        let cap = caps[seat];
        assert_eq!(player.tribe_type, tribe);
        assert!(edge(cap) >= 2);
        assert_eq!(structure(state, cap), Some(StructureType::Village));
        assert_eq!(state.tiles[&cap].terrain_type, TerrainType::Field);
        assert_eq!(city._territory.len(), 9);
        assert_eq!(player.cities.len(), 1);
        assert_eq!(player.units.len(), 1);
        assert_eq!(
            (
                city.owner,
                state.tiles[&cap].owner,
                state.tiles[&cap].capital_of
            ),
            (id, id, id)
        );
        assert_eq!(player.units[0].coords.idx, cap);
        assert!(city._territory.contains(&cap));
        for i in (0..121).filter(|&i| distance(i, cap) <= 1) {
            assert!(city._territory.contains(&i));
            assert_eq!(state.tiles[&i].owner, id);
            assert_eq!(state.tiles[&i].ruling_city_coords.map(|c| c.idx), Some(cap));
        }
        if let Some((kind, minimum)) = quota(tribe) {
            assert!(
                count_near(state, cap, kind) >= minimum,
                "{tribe:?} seed {seed}"
            );
        }
        if let Some(kind) = primary(tribe) {
            assert!(count_near(state, cap, kind) <= 3, "{tribe:?} seed {seed}");
        }
    }
}

#[test]
fn every_ordered_pair_keeps_ownership_and_quotas() {
    use strum::IntoEnumIterator;
    for a in TribeType::iter() {
        for b in TribeType::iter() {
            for seed in [-999, 0, 1, 19, 42, 115, 2026, i64::MAX] {
                for symmetric in [false, true] {
                    let mut input = settings([a, b], seed);
                    input.symmetric = symmetric;
                    let board = generate(&input, MapgenProfile::Legacy).unwrap();
                    check_start(&board, [a, b], seed);
                    if symmetric {
                        let caps = capitals(&board);
                        assert_eq!(board.settings.symmetric, Some(true));
                        assert_eq!(caps[0] + caps[1], 120);
                        for i in 0..60 {
                            let other = 120 - i;
                            assert_eq!(
                                board.tiles[&i].terrain_type,
                                board.tiles[&other].terrain_type
                            );
                            assert_eq!(resource(&board, i), resource(&board, other));
                            assert_eq!(structure(&board, i), structure(&board, other));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn village_geometry_and_maximal_placement() {
    use MapgenProfile::*;
    for (profile, symmetric) in [
        (Legacy, false),
        (Legacy, true),
        (DrylandsEdge, false),
        (DrylandsSpacing, false),
        (DenseDrylands, false),
    ] {
        for seed in 0..12 {
            let mut cfg = settings([TribeType::Imperius, TribeType::Bardur], seed);
            cfg.symmetric = symmetric;
            let state = generate(&cfg, profile).unwrap();
            check_start(&state, [TribeType::Imperius, TribeType::Bardur], seed);
            let caps = capitals(&state);
            let villages = villages(&state);
            assert!(!villages.is_empty());
            let spacing = if matches!(profile, DrylandsSpacing | DenseDrylands) {
                2
            } else {
                3
            };
            for (n, &v) in villages.iter().enumerate() {
                let e = edge(v);
                assert!(if matches!(profile, DrylandsEdge | DenseDrylands) {
                    e >= 1
                } else {
                    e >= 2 && e != 3
                });
                assert!(caps.iter().all(|&c| distance(c, v) >= 3));
                assert!(villages[..n].iter().all(|&u| distance(u, v) >= spacing));
                assert_eq!(state.tiles[&v].terrain_type, TerrainType::Field);
            }
            for i in 0..121 {
                let e = edge(i);
                let border = if matches!(profile, DrylandsEdge | DenseDrylands) {
                    e >= 1
                } else {
                    e >= 2 && e != 3
                };
                if border
                    && (!symmetric || i == 60 || distance(i, 120 - i) >= spacing)
                    && matches!(
                        state.tiles[&i].terrain_type,
                        TerrainType::Field | TerrainType::Forest
                    )
                {
                    assert!(
                        caps.iter().any(|&c| distance(c, i) < 3)
                            || villages.iter().any(|&v| distance(v, i) < spacing),
                        "unsaturated {profile:?} symmetric {symmetric} seed {seed} tile {i}"
                    );
                }
            }
        }
    }
}

#[test]
fn feature_legality_and_version_boundary() {
    for version in [113, 114, 115] {
        for seed in 0..8 {
            let mut s = settings([TribeType::Imperius, TribeType::Bardur], seed);
            s.version = version;
            let state = generate(&s, MapgenProfile::Legacy).unwrap();
            let caps = capitals(&state);
            let villages = villages(&state);
            let ruins: Vec<_> = (0..121)
                .filter(|&i| structure(&state, i) == Some(StructureType::Ruin))
                .collect();
            assert!(ruins.len() <= 4);
            for (n, &i) in ruins.iter().enumerate() {
                assert!(!matches!(
                    state.tiles[&i].terrain_type,
                    TerrainType::Water | TerrainType::Ocean
                ));
                assert!(caps.iter().chain(&villages).all(|&j| distance(i, j) > 1));
                assert!(ruins[..n].iter().all(|&j| distance(i, j) > 1));
            }
            for i in 0..121 {
                let terrain = state.tiles[&i].terrain_type;
                assert!(matches!(
                    terrain,
                    TerrainType::Field
                        | TerrainType::Forest
                        | TerrainType::Mountain
                        | TerrainType::Water
                        | TerrainType::Ocean
                ));
                match resource(&state, i) {
                    Some(ResourceType::Fruit | ResourceType::Crop | ResourceType::Spores) => {
                        assert_eq!(terrain, TerrainType::Field)
                    }
                    Some(ResourceType::Game) => assert_eq!(terrain, TerrainType::Forest),
                    Some(ResourceType::Metal) => assert_eq!(terrain, TerrainType::Mountain),
                    Some(ResourceType::Fish) => assert_eq!(terrain, TerrainType::Water),
                    Some(ResourceType::Starfish) => {
                        assert!(matches!(terrain, TerrainType::Water | TerrainType::Ocean))
                    }
                    None => (),
                    other => panic!("unexpected resource {other:?}"),
                }
                if [0, 10, 110, 120].contains(&i) {
                    assert_eq!(
                        structure(&state, i) == Some(StructureType::Lighthouse),
                        version >= 114
                    );
                }
            }
        }
    }
}

#[test]
fn symmetric_villages_respect_mountains_and_their_own_rotation() {
    let plan = Plan::duel(TribeType::Imperius, TribeType::Imperius, true, 115, 1);
    let mut fields = [Plot {
        ground: TerrainType::Field,
        climate: TribeType::Imperius,
        feature: Feature::Empty,
    }; 900];
    fields[60].ground = TerrainType::Mountain;
    plan.villages(
        &mut fields,
        MapgenProfile::Legacy,
        &mut DotNetRandom::new(44),
    );
    assert_eq!(fields[60].ground, TerrainType::Mountain);
    for key in 0..121 {
        if distance(60, key) <= 1 {
            assert!(matches!(plan.read(&fields, key).feature, Feature::Empty));
        }
    }
}

#[test]
fn lighthouses_preserve_the_corner_biome() {
    for symmetric in [false, true] {
        let mut cfg = settings([TribeType::Imperius; 2], 0);
        cfg.symmetric = symmetric;
        cfg.version = 114;
        let board = generate(&cfg, MapgenProfile::Legacy).unwrap();
        cfg.version = 113;
        let older = generate(&cfg, MapgenProfile::Legacy).unwrap();
        for k in [0, 10, 110, 120] {
            assert_eq!(structure(&board, k), Some(StructureType::Lighthouse));
            assert_eq!(board.tiles[&k].climate, TribeType::Imperius);
            assert_eq!(board.tiles[&k].terrain_type, older.tiles[&k].terrain_type);
        }
    }
}

#[test]
fn constructed_state_is_playable() {
    let state = generate(
        &settings([TribeType::Imperius, TribeType::Bardur], 123),
        MapgenProfile::Legacy,
    )
    .unwrap();
    let mut game = Game { state };
    game.post_load();
    assert!(!generate_legal_moves(&game.state).is_empty());
}

#[test]
fn all_pass_orders_cover_every_tile_once() {
    for width in [11, 14, 16, 18, 20, 30] {
        let area = width * width;
        for offset in 0..area {
            for stride in [149, 541] {
                let order = Order { offset, stride };
                let mut seen = vec![false; area as usize];
                for step in 0..area {
                    let slot = order.at(step, area) as usize;
                    assert!(!seen[slot]);
                    seen[slot] = true;
                }
                assert!(seen.into_iter().all(|visited| visited));
            }
        }
    }
}

#[test]
fn unforced_starts_still_get_ordinary_resources_terrain_and_ruins() {
    let mut layouts = std::collections::HashSet::new();
    for seed in 0..64 {
        let cfg = settings([TribeType::Oumaji, TribeType::Oumaji], seed);
        let state = generate(&cfg, MapgenProfile::Legacy).unwrap();
        layouts.insert(capitals(&state));
        assert!((0..121).any(|i| resource(&state, i).is_some()));
        assert!((0..121).any(|i| structure(&state, i) == Some(StructureType::Ruin)));
        assert!(
            state
                .tiles
                .values()
                .any(|tile| tile.terrain_type == TerrainType::Mountain)
        );
        assert!(
            state
                .tiles
                .values()
                .any(|tile| tile.terrain_type == TerrainType::Forest)
        );
    }
    assert_eq!(layouts.len(), 4);
}
