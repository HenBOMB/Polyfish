use super::*;
use crate::functions::{get_adjacent_indices, get_plus_sign_indices, get_structure_type_at};
use crate::types::MapSize;

const BOARDS: [MapSize; 6] = [
    MapSize::Tiny,
    MapSize::Small,
    MapSize::Normal,
    MapSize::Large,
    MapSize::Huge,
    MapSize::Massive,
];
const MAPS: [MapType; 6] = [
    MapType::None,
    MapType::Lakes,
    MapType::Pangea,
    MapType::Continents,
    MapType::Archipelago,
    MapType::WaterWorld,
];

fn islands(s: &GameState) -> Vec<Vec<i32>> {
    let mut todo: Vec<_> = (0..s.tile_count())
        .map(|k| !s.tiles[&k].is_water_terrain())
        .collect();
    let mut groups = vec![];
    for k in 0..s.tile_count() {
        if !todo[k as usize] {
            continue;
        }
        let mut stack = vec![k];
        let mut group = vec![];
        while let Some(i) = stack.pop() {
            if std::mem::take(&mut todo[i as usize]) {
                group.push(i);
                stack.extend(get_adjacent_indices(s, i, 1));
            }
        }
        groups.push(group);
    }
    groups
}

fn inspect(s: &GameState, cfg: &MapGenSettings) {
    let w = cfg.size.get_size();
    let n = cfg.tribes.len();
    let sym = cfg.symmetric && n == 2;
    let village = |i| get_structure_type_at(s, i) == Some(StructureType::Village);
    let resource = |i| {
        s.resources
            .get(&i)
            .and_then(Option::as_ref)
            .map(|r| r.resource_type)
    };
    assert_eq!(s.tribes.len(), n, "{cfg:?}");
    assert_eq!(s.tiles.len(), (w * w) as usize);
    assert_eq!(s.settings.map_type, cfg.map_type);
    let mut settlements: Vec<i32> = vec![];
    let mut regions = std::collections::HashSet::new();
    for k in 0..w * w {
        let t = &s.tiles[&k];
        if sym {
            let j = w * w - 1 - k;
            assert_eq!(t.terrain_type, s.tiles[&j].terrain_type, "{cfg:?} {k}");
            assert_eq!(
                get_structure_type_at(s, k),
                get_structure_type_at(s, j),
                "{cfg:?} {k}"
            );
            assert_eq!(resource(k), resource(j), "{cfg:?} {k}");
        }
        if t.is_water_terrain() {
            assert_eq!(t.climate, TribeType::Nature, "{cfg:?} {k}");
        }
        if t.terrain_type == TerrainType::Ocean {
            assert!(
                get_plus_sign_indices(k, w)
                    .iter()
                    .all(|i| s.tiles[i].is_water_terrain()),
                "{cfg:?} ocean {k}"
            );
        }
        if !village(k) {
            continue;
        }
        assert!(!t.is_water_terrain(), "{cfg:?} {k}");
        let (x, y) = (k % w, k / w);
        assert!(x > 0 && x < w - 1 && y > 0 && y < w - 1, "{cfg:?} {k}");
        for &j in &settlements {
            assert!(
                i32::max((x - j % w).abs(), (y - j / w).abs()) >= 3,
                "{cfg:?} {k} vs {j}"
            );
        }
        settlements.push(k);
        if matches!(cfg.map_type, MapType::Archipelago | MapType::WaterWorld) {
            assert!(
                get_plus_sign_indices(k, w)
                    .iter()
                    .any(|i| s.tiles[i].terrain_type == TerrainType::Water),
                "{cfg:?} inland {k}"
            );
        }
        if t.capital_of > 0
            && !sym
            && matches!(
                cfg.map_type,
                MapType::Lakes | MapType::Archipelago | MapType::WaterWorld
            )
        {
            let region = crate::mapgen::capital_spawn_quadrant(k, w, n)
                .unwrap_or_else(|| panic!("{cfg:?} {k}"));
            assert!(regions.insert(region), "{cfg:?} {k}");
        }
    }
    let edge = (0..w * w).filter(|k| {
        let (x, y) = (k % w, k / w);
        x == 0 || x == w - 1 || y == 0 || y == w - 1
    });
    let groups = islands(s);
    match cfg.map_type {
        MapType::Lakes => assert!(
            edge.clone().all(|k| !s.tiles[&k].is_water_terrain()),
            "{cfg:?}"
        ),
        MapType::Pangea => {
            assert!(
                edge.clone().all(|k| s.tiles[&k].is_water_terrain()),
                "{cfg:?}"
            );
            let mainland = groups.iter().max_by_key(|g| g.len()).unwrap();
            assert!(mainland.contains(&(w / 2 * (w + 1))), "{cfg:?}");
            for seat in s.tribes.values() {
                assert!(mainland.contains(&seat.starting_tile_coords.idx), "{cfg:?}");
            }
        }
        MapType::Archipelago | MapType::WaterWorld => {
            let mut open = vec![false; (w * w) as usize];
            let mut frontier: Vec<_> = edge.collect();
            while let Some(k) = frontier.pop() {
                if !open[k as usize] && s.tiles[&k].is_water_terrain() {
                    open[k as usize] = true;
                    frontier.extend(get_adjacent_indices(s, k, 1));
                }
            }
            for seat in s.tribes.values() {
                let cap = seat.starting_tile_coords.idx;
                assert!(
                    get_adjacent_indices(s, cap, 1).into_iter().any(|k| {
                        open[k as usize]
                            && s.tiles[&k].owner == seat.id
                            && s.tiles[&k].terrain_type == TerrainType::Water
                    }),
                    "{cfg:?} enclosed harbor at {cap}"
                );
            }
        }
        _ => {}
    }
    for &k in &settlements {
        let (x, y) = (k % w, k / w);
        let ring = x.min(y).min(w - 1 - x).min(w - 1 - y);
        if ring < 2
            || (ring == 3
                && s.tiles[&k].capital_of == 0
                && !matches!(cfg.map_type, MapType::Archipelago | MapType::WaterWorld))
        {
            assert!(
                matches!(cfg.map_type, MapType::Pangea | MapType::Continents)
                    && groups.iter().any(|g| g.as_slice() == [k]),
                "{cfg:?} unexpected settlement {k} on ring {ring}"
            );
        }
    }
    let count = |g: &Vec<i32>| g.iter().filter(|&&k| village(k)).count();
    let land = groups.iter().map(Vec::len).sum::<usize>() * 100 / s.tiles.len();
    let range = match cfg.map_type {
        MapType::Lakes => {
            assert_eq!(groups.len(), 1, "{cfg:?}");
            67..=73
        }
        MapType::Pangea | MapType::Continents => 44..=57,
        MapType::Archipelago => 32..=40,
        MapType::WaterWorld => 11..=17,
        _ => 0..=100,
    };
    if n == 2 {
        assert!(range.contains(&land), "{cfg:?} {land}%");
        assert!(settlements.len() >= 4, "{cfg:?} {settlements:?}");
        if matches!(cfg.map_type, MapType::Pangea | MapType::Continents) {
            let offshore = groups
                .iter()
                .filter(|g| g.len() == 1 && village(g[0]))
                .count();
            let expected = match w {
                11 => 0,
                14 => 1,
                16 => 2,
                18 => 3,
                20 => 4,
                _ => 9,
            };
            assert_eq!(
                offshore,
                if sym { expected / 2 * 2 } else { expected },
                "{cfg:?}"
            );
        }
    }
    if matches!(cfg.map_type, MapType::Archipelago | MapType::WaterWorld) {
        assert!(groups.len() >= 3, "{cfg:?}");
        let max = if cfg.map_type == MapType::WaterWorld {
            2
        } else {
            1
        };
        assert!(
            groups.iter().all(|g| count(g) <= max),
            "{cfg:?} {settlements:?}"
        );
    }
    if cfg.map_type == MapType::Continents && n >= 2 {
        let mut occupied = vec![];
        for g in &groups {
            let players = g.iter().filter(|&&k| s.tiles[&k].capital_of > 0).count();
            if players > 0 {
                occupied.push(players);
                if n == 2 {
                    assert!(count(g) >= 3, "{cfg:?} {g:?}");
                }
            }
        }
        assert_eq!(occupied.len(), 2, "{cfg:?}");
        assert_eq!(occupied.iter().sum::<usize>(), n);
        assert!(occupied[0].abs_diff(occupied[1]) <= 1, "{cfg:?}");
        if w == 11 {
            assert_eq!(groups.len(), if n == 6 { 3 } else { 2 });
            assert!(settlements.len() > n, "{cfg:?} no expansion village");
        }
    }
}

#[test]
fn tiny_pangea_keeps_villages_inside_prediction_support() {
    let cfg = MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Pangea,
        tribes: vec![TribeType::Imperius, TribeType::Bardur, TribeType::Oumaji],
        ..Default::default()
    };
    let mut game = crate::game::Game {
        state: generate(&cfg, MapgenProfile::Legacy).unwrap(),
    };
    game.post_load();
    let belief = crate::settlement::MapBelief::observe(&game.state, 1);
    let mut hidden = 0;
    for (k, tile) in &game.state.tiles {
        if tile.capital_of == 0
            && !tile.explorers.contains(&1)
            && get_structure_type_at(&game.state, *k) == Some(StructureType::Village)
        {
            assert!(belief.p_village(*k) > 0.0, "unexpected exclusion at {k}");
            hidden += 1;
        }
    }
    assert!(hidden > 0);
}

#[test]
fn water_routes_preserve_topology_and_owned_starts() {
    use ResourceType::{Crop, Fish, Fruit, Game, Spores};
    use TerrainType::{Field, Forest, Water};
    use TribeType::*;
    let mixed = [Imperius, Kickoo, Bardur, Aquarion, Zebasi, Cymanti];
    for size in BOARDS {
        for map_type in MAPS {
            for n in 0..=6 {
                for seed in [-999, 0, 1, 2, 3, 2026] {
                    let tribes = match seed {
                        0 => vec![Imperius; n],
                        1 => vec![Kickoo; n],
                        2 => {
                            vec![Bardur, Imperius, Elyrion, Zebasi, Kickoo, Aquarion][..n].to_vec()
                        }
                        _ => mixed[..n].to_vec(),
                    };
                    let cfg = MapGenSettings {
                        size,
                        map_type,
                        tribes,
                        seed,
                        version: 115,
                        symmetric: seed == 2 || seed == -999,
                    };
                    let s = generate(&cfg, MapgenProfile::Legacy).unwrap();
                    inspect(&s, &cfg);
                    for (i, &tribe) in cfg.tribes.iter().enumerate() {
                        let pid = i as i32 + 1;
                        let cap = s.tribes[&pid].starting_tile_coords.idx;
                        assert_eq!(s.tiles[&cap].capital_of, pid, "{cfg:?} {cap}");
                        let (kind, ground, min) = match tribe {
                            Imperius => (Fruit, Field, 2),
                            Kickoo | Aquarion => (Fish, Water, 2),
                            Bardur | Elyrion => (Game, Forest, 2),
                            Zebasi => (Crop, Field, 1),
                            Cymanti => (Spores, Field, 2),
                            _ => continue,
                        };
                        let got = get_adjacent_indices(&s, cap, 1)
                            .iter()
                            .filter(|&&k| {
                                s.tiles[&k].owner == pid
                                    && s.tiles[&k].terrain_type == ground
                                    && s.resources
                                        .get(&k)
                                        .and_then(Option::as_ref)
                                        .is_some_and(|r| r.resource_type == kind)
                            })
                            .count();
                        assert!(got >= min, "{cfg:?} player {pid}, {cap} got {got}");
                    }
                }
            }
        }
    }
}
