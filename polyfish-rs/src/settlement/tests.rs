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
    assert!(after.p_settlement(37) <= 1.0);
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
    let belief = MapBelief::from_observation(&board);
    assert_eq!(belief.p_village(37), 0.0);
    assert_eq!(belief.p_enemy_city(37), 1.0);
    assert_eq!(belief.p_capital(37), 1.0);
    assert_eq!(belief.p_settlement(37), 1.0);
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
    assert_eq!(evidence.tile(49).unwrap().border.edges, 0b1111);

    state.tiles[&50].terrain_type = TerrainType::Mountain;
    state.tiles[&50].owner = 3;
    state.tiles[&50].capital_of = 3;
    assert_eq!(Observation::capture(&state, 1), evidence);
    assert!(Arc::ptr_eq(&original, &cache.get(&state, 1)));

    state.tiles[&50].owner = 2;
    let grown = cache.get(&state, 1);
    assert!(!Arc::ptr_eq(&original, &grown));
    assert_eq!(
        Observation::capture(&state, 1)
            .tile(49)
            .unwrap()
            .border
            .edges,
        0b1101
    );

    state._settlement_view = Some(1);
    assert_eq!(
        Observation::capture(&state, 1).tile(49).unwrap().border,
        Border::default()
    );
    assert_ne!(grown.key(), cache.get(&state, 1).key());
    state.settings.mapgen_profile = MapgenProfile::DenseDrylands;
    assert_ne!(grown.key(), cache.get(&state, 1).key());
}
