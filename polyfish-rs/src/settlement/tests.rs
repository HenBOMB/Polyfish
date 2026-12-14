use std::sync::Arc;

use crate::{GameState, MapType, TerrainType, TribeType, mapgen::MapgenProfile, states::TileState};

use super::{
    Border, MapBelief, MapBeliefCache, Observation, ObservationHistory, ObservedTile, Site,
};

fn observation(profile: MapgenProfile) -> Observation {
    Observation {
        observer: 1,
        opponent: 2,
        width: 14,
        map_type: MapType::Drylands,
        profile,
        player_count: 2,
        own_tribe: TribeType::Imperius,
        opponent_tribe: TribeType::Bardur,
        own_capital: Some(44),
        opponent_capital: None,
        symmetric: Some(false),
        tiles: vec![None; 196],
        history: ObservationHistory::default(),
    }
}

fn tile(owner: i32, edges: u8) -> ObservedTile {
    ObservedTile {
        owner,
        terrain: TerrainType::Field,
        climate: 0,
        site: Site::Empty,
        ruling_city: None,
        ruling_city_hidden: false,
        border: Border {
            known: 0b1111,
            edges,
        },
    }
}

#[test]
fn corner_and_neutral_tiles_move_mass_to_the_matching_city() {
    let mut board = observation(MapgenProfile::Legacy);
    for idx in 63..=65 {
        board.tiles[idx] = Some(tile(0, 0));
        board.history.neutral.insert(idx as i32);
    }
    let before = MapBelief::from_observation(&board);
    board.tiles[50] = Some(tile(2, 0b1100));
    let after = MapBelief::from_observation(&board);
    assert!(after.p_enemy_city(37) > before.p_enemy_city(37));
    assert!(after.p_enemy_city(37) > after.p_enemy_city(38));
    assert!(after.p_enemy_city(37) > after.p_enemy_city(39));
    assert!(after.p_village(37) > 0.0);
    assert!(after.p_enemy_city(37) > 0.0);
    assert!(after.p_village(37) + after.p_enemy_city(37) <= 1.0 + f32::EPSILON);
    assert!(after.p_capital(37) <= after.p_enemy_city(37));
    assert_ne!(before.key(), after.key());
}

#[test]
fn a_same_visibility_border_change_changes_the_belief_key() {
    let mut board = observation(MapgenProfile::DenseDrylands);
    board.tiles[50] = Some(tile(2, 0b1100));
    let before = MapBelief::from_observation(&board);
    board.tiles[50].as_mut().unwrap().border = Border {
        known: 0b1111,
        edges: 0,
    };
    let interior = MapBelief::from_observation(&board);
    board.tiles[50].as_mut().unwrap().border = Border::default();
    let unknown = MapBelief::from_observation(&board);
    assert_ne!(before.key(), interior.key());
    assert_ne!(interior.key(), unknown.key());
}

#[test]
fn straight_corner_and_clipped_edges_favor_different_footprints() {
    use super::borders::footprint_weight;

    let mut board = observation(MapgenProfile::DenseDrylands);
    board.tiles[50] = Some(tile(2, 0b0100));
    let straight = footprint_weight(&board, 36, 50, 1);
    assert!(straight > footprint_weight(&board, 37, 50, 1));
    assert!(straight > footprint_weight(&board, 36, 50, 2));

    board.tiles[50] = Some(tile(2, 0b1100));
    let corner = footprint_weight(&board, 37, 50, 1);
    assert!(corner > footprint_weight(&board, 36, 50, 1));
    assert!(corner > footprint_weight(&board, 38, 50, 2));

    board.tiles[49] = Some(tile(1, 0));
    assert_eq!(footprint_weight(&board, 36, 50, 1), corner);
    board.tiles[49] = Some(tile(0, 0));
    assert_eq!(footprint_weight(&board, 36, 50, 1), 0.0);
}

#[test]
fn an_owned_city_never_becomes_a_neutral_village() {
    let mut board = observation(MapgenProfile::DenseDrylands);
    let mut city = tile(2, 0);
    city.site = Site::City { capital: true };
    board.tiles[37] = Some(city);
    board.opponent_capital = Some(37);
    let belief = MapBelief::from_observation(&board);
    assert_eq!(belief.p_village(37), 0.0);
    assert_eq!(belief.p_enemy_city(37), 1.0);
    assert_eq!(belief.p_capital(37), 1.0);
    assert_eq!(belief.p_settlement(37), 1.0);
}

#[test]
fn a_sighted_city_of_another_opponent_is_still_an_enemy_city() {
    let mut board = observation(MapgenProfile::Legacy);
    board.player_count = 3;
    let mut city = tile(3, 0);
    city.site = Site::City { capital: false };
    board.tiles[37] = Some(city);
    let belief = MapBelief::from_observation(&board);
    assert_eq!(belief.p_enemy_city(37), 1.0);
    assert_eq!(belief.p_settlement(37), 1.0);
}

#[test]
fn a_hidden_ruler_cannot_be_explained_by_an_unrelated_visible_city() {
    let mut board = observation(MapgenProfile::DenseDrylands);
    let mut city = tile(2, 0);
    city.site = Site::City { capital: false };
    board.tiles[48] = Some(city);
    let mut territory = tile(2, 0);
    territory.border = Border::default();
    board.tiles[50] = Some(territory);
    let unknown_ruler = MapBelief::from_observation(&board);

    board.tiles[50].as_mut().unwrap().ruling_city_hidden = true;
    let hidden_ruler = MapBelief::from_observation(&board);
    assert!(hidden_ruler.p_enemy_city(36) > unknown_ruler.p_enemy_city(36));
}

#[test]
fn a_normal_visible_city_can_explain_territory_with_no_ruler_record() {
    let mut board = observation(MapgenProfile::DenseDrylands);
    let mut city = tile(2, 0);
    city.site = Site::City { capital: false };
    board.tiles[94] = Some(city);
    board.tiles[109] = Some(tile(2, 0b0100));
    for index in [54, 123] {
        board.tiles[index] = Some(tile(0, 0));
        board.history.neutral.insert(index as i32);
    }
    let belief = MapBelief::from_observation(&board);
    assert!(belief.p_enemy_city(96) < 1.0);
}

#[test]
fn mirrored_capital_excludes_nearby_hidden_cities() {
    let mut board = observation(MapgenProfile::Legacy);
    board.width = 11;
    board.tiles.resize(121, None);
    board.own_capital = Some(24);
    board.symmetric = Some(true);
    board.tiles[84] = Some(tile(2, 0b1001));
    let belief = MapBelief::from_observation(&board);
    assert_eq!(belief.p_capital(96), 1.0);
    assert_eq!(belief.p_enemy_city(85), 0.0);
    assert_eq!(belief.p_settlement(85), 0.0);
}

#[test]
fn generated_offshore_villages_have_support_without_sight() {
    use crate::functions::get_structure_type_at;
    use crate::mapgen::{MapGenSettings, generate};
    use crate::{Game, MapSize, StructureType};

    for (size, map_type, island, neighbor) in [
        (MapSize::Small, MapType::Pangea, 19, 20),
        (MapSize::Massive, MapType::Continents, 326, 356),
    ] {
        let mut game = Game {
            state: generate(MapGenSettings {
                size,
                map_type,
                ..Default::default()
            }),
        };
        game.post_load();
        let state = &game.state;
        assert_eq!(
            get_structure_type_at(state, island),
            Some(StructureType::Village)
        );
        assert_eq!(state.tiles[&island].capital_of, 0);
        assert!(!state.tiles[&island].explorers.contains(&1));
        let belief = MapBelief::observe(state, 1);
        assert!(belief.p_village(island) > 0.0, "{map_type:?} {island}");
        assert_eq!(belief.p_village(neighbor), 0.0);
        let legacy = MapBelief::observe_with(state, 1, super::Fidelity::LegacyBugs);
        assert_eq!(legacy.p_village(island), 0.0);
    }
}

#[test]
fn lakes_suburbs_can_use_the_inner_edge() {
    let mut board = observation(MapgenProfile::Legacy);
    let index = 4 * board.width + 1;
    assert_eq!(MapBelief::from_observation(&board).p_village(index), 0.0);
    board.map_type = MapType::Lakes;
    let belief = MapBelief::from_observation(&board);
    assert!(belief.p_village(index) > 0.0);
    assert_eq!(belief.p_village(index - 1), 0.0);
}

#[test]
fn shaped_water_maps_do_not_force_post_terrain_villages() {
    let mut board = observation(MapgenProfile::Legacy);
    board.map_type = MapType::Archipelago;
    let mut city = tile(2, 0);
    city.site = Site::City { capital: true };
    board.tiles[160] = Some(city);
    board.opponent_capital = Some(160);
    for index in crate::functions::get_square_indices(75, 2, board.width) {
        let mut mountain = tile(0, 0);
        mountain.terrain = TerrainType::Mountain;
        board.tiles[index as usize] = Some(mountain);
    }
    board.tiles[75] = Some(tile(0, 0));
    board.tiles[76] = None;
    let shaped = MapBelief::from_observation(&board);
    assert!(shaped.p_village(76) > 0.0 && shaped.p_village(76) < 1.0);
    board.symmetric = Some(true);
    assert_eq!(MapBelief::from_observation(&board).p_village(76), 1.0);
}

#[test]
fn a_newly_revealed_crop_does_not_expose_its_hidden_origin() {
    use crate::{
        ResourceType, TechnologyState, TechnologyType,
        states::{ResourceState, TribeState},
    };

    let mut baseline = GameState::default();
    baseline.settings.turn = 0;
    baseline.tribes.insert(
        1,
        TribeState {
            tech_vanilla: vec![TechnologyState {
                tech_type: TechnologyType::Organization,
                discovered: true,
                discovered_turn: 0,
            }],
            ..Default::default()
        },
    );
    baseline.tiles.insert(
        48,
        TileState {
            owner: 2,
            terrain_type: TerrainType::Field,
            ..Default::default()
        },
    );
    let crop = Some(ResourceState {
        resource_type: ResourceType::Crop,
    });
    let mut natural = baseline.clone();
    natural.resources.insert(48, crop.clone());
    let _ = super::record_observation(&mut natural);
    let _ = super::record_observation(&mut baseline);
    baseline.resources.insert(48, crop);
    for state in [&mut baseline, &mut natural] {
        state.settings.turn = 1;
        state.tiles[&48].explorers.insert(1);
        assert!(crate::functions::is_resource_visible_to_tribe(
            state,
            ResourceType::Crop,
            1,
            Some(48)
        ));
        let _ = super::record_observation(state);
    }
    assert_eq!(
        Observation::capture(&natural, 1),
        Observation::capture(&baseline, 1)
    );
}

#[test]
fn committed_undo_keeps_clues_on_tiles_that_remain_explored() {
    use crate::{
        Action, MapSize, ResourceType,
        functions::{get_chebyshev_distance, get_structure_at},
        research::{self, MatchConfig, Opponent},
        states::ResourceState,
    };

    let mut game = research::new_match(
        MapSize::Tiny,
        [TribeType::Imperius, TribeType::Bardur],
        42,
        MatchConfig::new(Opponent::Human, 2),
    );
    let source = game.state.tribes[&1].units[0].coords.idx;
    let width = game.map_size();
    for (index, tile) in game.state.tiles.iter_mut() {
        if get_chebyshev_distance(source, *index, width) > 1 {
            tile.explorers.remove(&1);
        }
    }
    for (&index, tile) in &game.state.tiles {
        if !tile.explorers.contains(&1)
            && matches!(tile.terrain_type, TerrainType::Field | TerrainType::Forest)
            && get_structure_at(&game.state, index).is_none()
        {
            game.state.resources.insert(
                index,
                Some(ResourceState {
                    resource_type: ResourceType::Fruit,
                }),
            );
        }
    }
    game.state._settlement_memory = None;
    let _ = super::record_observation(&mut game.state);
    let opening = Observation::capture(&game.state, 1);
    for action in game
        .legal_actions()
        .into_iter()
        .filter(|action| matches!(action, Action::Step { .. }))
    {
        let mut trial = game.clone();
        let undo = trial.play(&action).unwrap();
        let moved = Observation::capture(&trial.state, 1);
        if moved.history.resources == opening.history.resources {
            continue;
        }
        undo(&mut trial.state);
        assert_eq!(
            Observation::capture(&trial.state, 1).history.resources,
            moved.history.resources
        );
        return;
    }
    panic!("expected a step to reveal fruit");
}

#[test]
fn neutral_targets_only_include_existing_tiles() {
    use crate::states::{CityState, TribeState};

    let mut state = GameState::default();
    state.tribes.insert(
        1,
        TribeState {
            cities: vec![CityState {
                idx: 24,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    state.tiles.insert(48, TileState::default());
    let belief = MapBelief::observe(&state, 1);
    assert_eq!(belief.top_neutral_sites(&state, 5), [48]);
}

#[test]
fn disabling_fog_makes_tiles_visible_without_explorer_flags() {
    let mut state = GameState::default();
    state.settings._fow = false;
    state.tiles.insert(
        37,
        TileState {
            owner: 2,
            capital_of: 2,
            ..Default::default()
        },
    );
    assert!(!state.tiles[&37].explorers.contains(&1));
    let belief = MapBelief::observe(&state, 1);
    assert_eq!(belief.p_enemy_city(37), 1.0);
    assert_eq!(belief.p_village(37), 0.0);
}

#[test]
fn cache_reuses_belief_for_hidden_mutations_and_invalidates_on_border_growth() {
    let mut state = GameState::default();
    state.settings._fow = true;
    for index in 0..state.settings.size.pow(2) {
        state.tiles.insert(index, TileState::default());
    }
    state.tiles[&49].owner = 2;
    state.tiles[&49].explorers.insert(1);

    let mut cache = MapBeliefCache::default();
    let original = cache.get(&state, 1);
    let evidence = Observation::capture(&state, 1);
    assert_eq!(evidence.tile(49).unwrap().border, Border::default());

    state.tiles[&50].terrain_type = TerrainType::Mountain;
    state.tiles[&50].owner = 3;
    state.tiles[&50].capital_of = 3;
    assert_eq!(Observation::capture(&state, 1), evidence);
    assert!(Arc::ptr_eq(&original, &cache.get(&state, 1)));

    state.tiles[&50].owner = 2;
    assert!(Arc::ptr_eq(&original, &cache.get(&state, 1)));

    state.tiles[&50].explorers.insert(1);
    let grown = cache.get(&state, 1);
    assert!(!Arc::ptr_eq(&original, &grown));
    assert_eq!(
        Observation::capture(&state, 1).tile(49).unwrap().border,
        Border {
            known: 0b0010,
            edges: 0
        }
    );
    state.tiles[&50].owner = 3;
    let edged = cache.get(&state, 1);
    assert_ne!(edged.key(), grown.key());

    state.obscure_fog(1);
    let restricted = cache.get(&state, 1);
    assert!(Arc::ptr_eq(&restricted, &edged));
    state.settings.mapgen_profile = MapgenProfile::DenseDrylands;
    assert_ne!(restricted.key(), cache.get(&state, 1).key());

    state.settings._fow = false;
    assert_eq!(
        Observation::capture(&state, 1).tile(49).unwrap().border,
        Border {
            known: 0b1111,
            edges: 0b1111
        }
    );
}
