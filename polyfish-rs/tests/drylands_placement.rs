use polyfish::actions::city::add_population;
use polyfish::functions::{
    get_chebyshev_distance, get_city_at, get_square_indices, get_structure_type_at,
};
use polyfish::mapgen::{
    MapGenSettings, MapgenProfile, generate, generate_for_simulator, generate_with_profile,
};
use polyfish::{
    Action, CityRewardType, Game, GameState, MapSize, MapType, StructureType, TribeType,
};

#[test]
fn legacy_mapgen_reproduces_existing_boards() {
    use TribeType::*;

    for (seed, tribes, map_type, expected) in [
        (19, vec![Oumaji, Bardur], MapType::Drylands, 0x4556d72c),
        (0, vec![Imperius, Bardur], MapType::Drylands, 0x49ad804c),
        (-5, vec![XinXi, Oumaji], MapType::Drylands, 0x9937a424),
        (23, vec![Oumaji, Bardur], MapType::Lakes, 0x9cd8b80c),
    ] {
        let board = generate(MapGenSettings {
            size: MapSize::Tiny,
            map_type,
            tribes,
            seed,
            ..Default::default()
        });
        let json = serde_json::to_value(&board).unwrap();
        assert!(json["settings"].get("mapgenProfile").is_none());
        assert_eq!(
            polyfish::hash::xxhash32(&serde_json::to_vec(&json).unwrap(), 0),
            expected,
            "legacy board changed for seed {seed}"
        );
        let loaded: GameState = serde_json::from_value(json).unwrap();
        assert_eq!(loaded.settings.mapgen_profile, MapgenProfile::Legacy);
    }
}

#[test]
fn extra_placement_rules_are_scoped_to_asymmetric_drylands_duels() {
    let tiny = MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        ..Default::default()
    };
    let unsupported = [
        MapGenSettings {
            map_type: MapType::Lakes,
            ..tiny.clone()
        },
        MapGenSettings {
            symmetric: true,
            ..tiny.clone()
        },
        MapGenSettings {
            tribes: vec![TribeType::Imperius; 3],
            ..tiny.clone()
        },
    ];
    for profile in [
        MapgenProfile::DrylandsEdge,
        MapgenProfile::DrylandsSpacing,
        MapgenProfile::DenseDrylands,
    ] {
        for size in polyfish::research::BOARD_SIZES {
            assert!(
                generate_with_profile(
                    MapGenSettings {
                        size,
                        ..tiny.clone()
                    },
                    profile
                )
                .is_ok()
            );
        }
        for settings in &unsupported {
            assert!(generate_with_profile(settings.clone(), profile).is_err());
        }
    }
    for size in polyfish::research::BOARD_SIZES {
        let settings = MapGenSettings {
            size,
            ..tiny.clone()
        };
        let simulator = generate_for_simulator(settings.clone());
        let dense = generate_with_profile(settings.clone(), MapgenProfile::DenseDrylands).unwrap();
        assert_eq!(
            serde_json::to_value(simulator).unwrap(),
            serde_json::to_value(dense).unwrap()
        );
        assert_eq!(
            generate(settings).settings.mapgen_profile,
            MapgenProfile::Legacy
        );
        for (map_type, _, _) in polyfish::research::MAP_TYPES {
            if map_type != MapType::Drylands {
                let board = generate_for_simulator(MapGenSettings {
                    size,
                    map_type,
                    ..tiny.clone()
                });
                assert_eq!(board.settings.mapgen_profile, MapgenProfile::Legacy);
            }
        }
    }
    for settings in unsupported {
        assert_eq!(
            generate_for_simulator(settings).settings.mapgen_profile,
            MapgenProfile::Legacy
        );
    }
}

#[test]
fn game_loading_rejects_an_incompatible_placement_profile() {
    let lakes = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Lakes,
        ..Default::default()
    });
    let mut save = serde_json::to_value(lakes).unwrap();
    assert!(Game::from_json(&save.to_string()).is_ok());

    save["settings"]["mapgenProfile"] = serde_json::json!("denseDrylands");
    let Err(error) = Game::from_json(&save.to_string()) else {
        panic!("loaded a dense Drylands profile on a Lakes board");
    };
    assert!(error.to_string().contains("profile is incompatible"));

    save["settings"]["mapgenProfile"] = serde_json::json!("unknownProfile");
    assert!(Game::from_json(&save.to_string()).is_err());
}

fn nearby_villages() -> (Game, i32, i32) {
    let mut game = Game::new();
    game.state = generate_for_simulator(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        seed: 19,
        ..Default::default()
    });
    game.post_load();
    let villages: Vec<_> = (0..game.state.settings.tile_count)
        .filter(|&idx| {
            game.state.tiles[&idx].owner == 0
                && get_structure_type_at(&game.state, idx) == Some(StructureType::Village)
        })
        .collect();
    let (a, b) = villages
        .iter()
        .enumerate()
        .find_map(|(i, &a)| {
            villages[i + 1..]
                .iter()
                .copied()
                .find(|&b| get_chebyshev_distance(a, b, game.map_size()) == 2)
                .map(|b| (a, b))
        })
        .unwrap();
    (game, a, b)
}

fn position_unit(game: &mut Game, player: i32, index: i32) {
    let unit = &mut game.state.tribes.get_mut(&player).unwrap().units[0];
    game.state.tiles[&unit.coords.idx]._unit_owner_id = None;
    unit.coords = game.state.tiles[&index].coords;
    unit.moved = false;
    unit.attacked = false;
    game.state.tiles[&index]._unit_owner_id = Some(player);
    game.state.tiles[&index].explorers.insert(player);
}

fn capture(game: &mut Game, player: i32, index: i32) {
    position_unit(game, player, index);
    game.state.settings.current_player_turn_id = player;
    let _ = game
        .play(&Action::Capture {
            source: index,
            reward: None,
            revealed_tiles: None,
            technology: None,
        })
        .unwrap();
}

#[test]
fn border_growth_leaves_a_nearby_village_available_for_capture() {
    let (mut game, first, second) = nearby_villages();
    capture(&mut game, 1, first);
    let _ = add_population(&mut game.state, first, 9);
    for reward in [
        CityRewardType::Workshop,
        CityRewardType::Resources,
        CityRewardType::BorderGrowth,
    ] {
        let _ = game
            .play(&Action::Reward {
                target: first,
                reward,
                revealed_tiles: None,
            })
            .unwrap();
    }

    assert_eq!(get_city_at(&game.state, first).unwrap().border_size, 2);
    assert_eq!(game.state.tiles[&second].owner, 0);
    capture(&mut game, 1, second);
    assert_eq!(get_city_at(&game.state, second).unwrap().owner, 1);
}

#[test]
fn capturing_a_city_transfers_only_its_claimed_territory() {
    let (mut game, first, second) = nearby_villages();
    let shared = get_square_indices(first, 1, game.map_size())
        .into_iter()
        .find(|&tile| get_chebyshev_distance(tile, second, game.map_size()) == 1)
        .unwrap();
    capture(&mut game, 1, first);
    capture(&mut game, 1, second);
    position_unit(&mut game, 1, first);

    let mut loaded = Game::from_json(&game.to_json().unwrap()).unwrap();
    for state in [&mut game, &mut loaded] {
        capture(state, 2, second);
        assert_eq!(get_city_at(&state.state, second).unwrap().owner, 2);
        assert_eq!(state.state.tiles[&shared].owner, 1);
        assert_eq!(
            state.state.tiles[&shared].ruling_city_coords.unwrap().idx,
            first
        );
    }
}
