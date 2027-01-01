use polyfish::{
    MapType, PlayerId,
    replay::ReplayPlayback,
    settlement::{MapBelief, Observation, Site},
};
use serde::Serialize;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct VillageBelief {
    observer: PlayerId,
    probabilities: Vec<Option<f32>>,
    settlement_probabilities: Vec<f32>,
    enemy_city_probabilities: Vec<f32>,
    capital_probabilities: Vec<f32>,
    border_edges: Vec<Option<u8>>,
    border_known: Vec<Option<u8>>,
}

pub(super) fn observe(playback: &mut ReplayPlayback) -> Option<VillageBelief> {
    let game = playback.game();
    let settings = &game.state.settings;
    let match_config = settings.research?;
    if !settings._fow || settings.map_type != MapType::Drylands {
        return None;
    }
    let observer = match_config.observing_player(game.current_player_id());
    let (observation, belief) = playback.settlement_observation(observer);
    Some(project(observation, belief))
}

fn project(observation: &Observation, belief: &MapBelief) -> VillageBelief {
    let indices = 0..observation.tiles.len() as i32;
    VillageBelief {
        observer: observation.observer,
        probabilities: observation
            .tiles
            .iter()
            .zip(indices.clone())
            .map(|(tile, index)| {
                (!matches!(tile.map(|tile| tile.site), Some(Site::City { .. })))
                    .then(|| belief.p_village(index))
            })
            .collect(),
        settlement_probabilities: indices
            .clone()
            .map(|index| belief.p_settlement(index))
            .collect(),
        enemy_city_probabilities: indices
            .clone()
            .map(|index| belief.p_enemy_city(index))
            .collect(),
        capital_probabilities: indices.map(|index| belief.p_capital(index)).collect(),
        border_edges: observation
            .tiles
            .iter()
            .map(|tile| {
                tile.filter(|tile| tile.border.known != 0)
                    .map(|tile| tile.border.edges)
            })
            .collect(),
        border_known: observation
            .tiles
            .iter()
            .map(|tile| tile.map(|tile| tile.border.known))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyfish::{
        AbilityType, Game, GameState, MapSize, MoveType, ResourceType, StructureType,
        TechnologyState, TechnologyType, TerrainType, TribeType,
        functions::{get_square_indices, get_structure_type_at},
        mapgen::MapgenProfile,
        replay::{
            ReplayCommand, ReplayMetadata, ReplayPlayerMetadata, ReplayRecorder, ReplaySource,
        },
        research::{self, MatchConfig, Opponent},
        states::{CityState, StructureState, TileState, TribeState},
    };

    fn estimate(
        state: &GameState,
        observer: PlayerId,
        ruins: impl Iterator<Item = i32>,
        resources: impl Iterator<Item = (i32, ResourceType)>,
    ) -> Vec<Option<f32>> {
        let mut observation = Observation::capture(state, observer);
        observation.history.ruins.extend(ruins);
        observation.history.resources.extend(resources);
        project(&observation, &MapBelief::from_observation(&observation)).probabilities
    }

    fn new_match(seed: i64, opponent: Opponent) -> Game {
        research::new_match(
            MapSize::Small,
            [TribeType::Imperius, TribeType::Bardur],
            seed,
            MatchConfig::new(opponent, 2),
        )
    }

    // The recorded walks and fog evidence belong to these saved V1 boards.
    fn archived(json: &str) -> Game {
        research::new_match_from_state(
            serde_json::from_str(json).unwrap(),
            MatchConfig::new(Opponent::Normal, 2),
        )
    }

    fn recorded_match(
        mut game: Game,
        commands: impl IntoIterator<Item = ReplayCommand>,
    ) -> ReplayPlayback {
        let width = game.map_size() as usize;
        let mut recorder = ReplayRecorder::new(
            game.state.clone(),
            ReplayMetadata {
                source: ReplaySource::Other,
                game_id: None,
                created_at: None,
                map_width: width,
                map_height: width,
                mapgen_profile: game.state.settings.mapgen_profile,
                max_turns: game.state.settings.max_turns,
                game_mode: game.state.settings.mode,
                players: game
                    .state
                    .tribes
                    .values()
                    .map(|tribe| ReplayPlayerMetadata {
                        player_id: tribe.id,
                        tribe: tribe.tribe_type,
                        name: None,
                    })
                    .collect(),
                source_diagnostics: None,
            },
        );
        for command in commands {
            recorder
                .record_command(game.turn(), game.current_player_id(), command.clone())
                .unwrap();
            let _undo = game.play(&command).unwrap();
        }
        ReplayPlayback::new(recorder.finish(None)).unwrap()
    }

    fn walk(path: &[i32]) -> impl Iterator<Item = ReplayCommand> + '_ {
        path.windows(2).flat_map(|step| {
            [
                ReplayCommand::Step {
                    source: step[0],
                    target: step[1],
                },
                ReplayCommand::EndTurn,
                ReplayCommand::EndTurn,
            ]
        })
    }

    #[test]
    fn replay_moves_follow_game_over_even_at_the_end_of_a_recording() {
        for complete in [false, true] {
            let mut game = new_match(42, Opponent::Human);
            game.state.settings.mode = polyfish::types::ModeType::Domination;
            game.state.settings.max_turns = game.turn();
            let mut commands = vec![ReplayCommand::EndTurn];
            if complete {
                commands.push(ReplayCommand::EndTurn);
            }
            let mut playback = recorded_match(game, commands);
            playback.seek(playback.total_commands()).unwrap();
            assert_eq!(playback.game().is_game_over(), complete);
            let frame = crate::replay_playback_json(&mut playback, None);
            assert_eq!(frame["legalMoves"].as_array().unwrap().is_empty(), complete);
        }
    }

    #[test]
    fn native_replays_keep_the_human_view_or_follow_hotseat_turns() {
        for (opponent, next_observer) in [(Opponent::Normal, 1), (Opponent::Human, 2)] {
            let mut playback = recorded_match(new_match(0, opponent), [ReplayCommand::EndTurn]);
            assert_eq!(observe(&mut playback).unwrap().observer, 1);
            playback.seek(1).unwrap();
            let belief = observe(&mut playback).unwrap();
            assert_eq!(belief.observer, next_observer);
            let capital = playback.game().state.tribes[&next_observer].cities[0].idx;
            assert_eq!(belief.probabilities[capital as usize], None);
            playback.seek(0).unwrap();
            assert_eq!(observe(&mut playback).unwrap().observer, 1);
        }
    }

    #[test]
    fn replay_probabilities_match_direct_belief_after_rewind() {
        let mut playback = recorded_match(
            archived(include_str!("../tests/fixtures/mapgen_v1/rewind.json")),
            walk(&[158, 145, 132, 119, 106, 93, 80, 67]),
        );
        let end = playback.total_commands();
        let opening = serde_json::to_value(observe(&mut playback).unwrap()).unwrap();
        for cursor in [end, 3, end, 0] {
            playback.seek(cursor).unwrap();
            let projection = observe(&mut playback).unwrap();
            let belief = MapBelief::observe(&playback.game().state, projection.observer);
            for (index, &probability) in projection.settlement_probabilities.iter().enumerate() {
                let tile = index as i32;
                assert_eq!(probability, belief.p_settlement(tile));
                assert_eq!(
                    projection.enemy_city_probabilities[index],
                    belief.p_enemy_city(tile)
                );
                assert_eq!(
                    projection.capital_probabilities[index],
                    belief.p_capital(tile)
                );
                if let Some(neutral) = projection.probabilities[index] {
                    assert_eq!(neutral, belief.p_village(tile));
                }
            }
        }
        assert_eq!(
            serde_json::to_value(observe(&mut playback).unwrap()).unwrap(),
            opening
        );
    }

    #[test]
    fn replay_reuses_belief_for_unchanged_evidence() {
        let mut playback = recorded_match(new_match(0, Opponent::Normal), [ReplayCommand::EndTurn]);
        let (_, opening) = playback.settlement_observation(1);
        let opening_key = opening.key();
        let opening_belief = std::ptr::from_ref(opening);
        playback.seek(0).unwrap();
        assert_eq!(
            std::ptr::from_ref(playback.settlement_observation(1).1),
            opening_belief
        );
        assert_ne!(playback.settlement_observation(2).1.key(), opening_key);
        assert_eq!(playback.settlement_observation(1).1.key(), opening_key);
    }

    fn visible_tile(state: &mut GameState, index: i32, terrain_type: TerrainType, capital_of: i32) {
        let mut tile = TileState {
            terrain_type,
            capital_of,
            ..Default::default()
        };
        tile.explorers.insert(1);
        state.tiles.insert(index, tile);
    }

    #[test]
    fn the_dense_profile_relaxes_village_spacing_but_keeps_capital_spacing() {
        let mut state = GameState::default();
        state.tribes.insert(1, TribeState::default());
        visible_tile(&mut state, 57, TerrainType::Field, 0);
        state.structures.insert(
            57,
            Some(StructureState {
                structure_type: StructureType::Village,
                ..Default::default()
            }),
        );
        let legacy = estimate(&state, 1, [].into_iter(), [].into_iter());
        assert_eq!(legacy[59], Some(0.0));
        assert_eq!(legacy[12], Some(0.0));

        state.settings.mapgen_profile = MapgenProfile::DenseDrylands;
        let dense = estimate(&state, 1, [].into_iter(), [].into_iter());
        assert_eq!(dense[58], Some(0.0));
        assert!(dense[59].unwrap() > 0.0);
        assert!(dense[12].unwrap() > 0.0);
        assert_eq!(dense[0], Some(0.0));

        state.tribes.get_mut(&1).unwrap().cities.push(CityState {
            idx: 57,
            ..Default::default()
        });
        assert!(estimate(&state, 1, [].into_iter(), [].into_iter())[59].unwrap() > 0.0);
        state.tiles[&57].capital_of = 1;
        assert_eq!(
            estimate(&state, 1, [].into_iter(), [].into_iter())[59],
            Some(0.0)
        );
    }

    #[test]
    fn dense_saturation_uses_neutral_spacing_and_allows_for_a_hidden_capital() {
        let mut state = GameState::default();
        state.tribes.insert(
            1,
            TribeState {
                cities: vec![CityState {
                    idx: 96,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        visible_tile(&mut state, 96, TerrainType::Field, 1);
        for tile in get_square_indices(48, 1, 11) {
            if tile != 49 {
                visible_tile(&mut state, tile, TerrainType::Mountain, 0);
            }
        }
        state.tiles[&48].terrain_type = TerrainType::Field;
        let empty = |state: &GameState| estimate(state, 1, [].into_iter(), [].into_iter());
        assert!(empty(&state)[49].unwrap() < 1.0);
        state.settings.mapgen_profile = MapgenProfile::DenseDrylands;
        assert_eq!(empty(&state)[49], Some(1.0));
        assert_eq!(empty(&state)[50], Some(0.0));

        state.tribes.insert(2, TribeState::default());
        assert_eq!(empty(&state)[49], Some(1.0));
        state.tiles[&36].owner = 2;
        assert!(empty(&state)[49].unwrap() < 1.0);
    }

    #[test]
    fn an_unseen_capital_does_not_force_an_empty_tile_to_be_a_village() {
        let game = archived(include_str!("../tests/fixtures/mapgen_v1/rewind.json"));
        let mut playback = recorded_match(game, walk(&[158, 145, 132, 119, 106, 93, 80, 67]));
        playback.seek(playback.total_commands()).unwrap();

        let state = &playback.game().state;
        assert!(!state.tiles[&51].explorers.contains(&1));
        assert!(!state.tiles[&109].explorers.contains(&1));
        assert_eq!(get_structure_type_at(state, 109), None);
        assert!(observe(&mut playback).unwrap().probabilities[109].unwrap() < 1.0);
    }

    #[test]
    fn an_occupied_quadrant_cannot_hide_a_second_capital() {
        let game = archived(include_str!("../tests/fixtures/mapgen_v1/quadrant.json"));
        let mut playback = recorded_match(game, walk(&[43, 58, 73, 90, 107, 124]));
        playback.seek(playback.total_commands()).unwrap();

        assert!(!playback.game().state.tiles[&93].explorers.contains(&1));
        assert_eq!(observe(&mut playback).unwrap().probabilities[93], Some(1.0));
    }

    #[test]
    fn a_partial_replay_keeps_resource_clues_with_a_known_origin() {
        let game = archived(include_str!("../tests/fixtures/mapgen_v1/partial.json"));
        let mut full = recorded_match(game, [ReplayCommand::EndTurn, ReplayCommand::EndTurn]);
        full.seek(2).unwrap();
        let mut partial = recorded_match(full.game().clone(), []);
        let expected: Vec<_> = full.observed_resources(1).collect();
        assert_eq!(expected.len(), 6);
        assert_eq!(partial.observed_resources(1).collect::<Vec<_>>(), expected);
        assert_eq!(
            observe(&mut partial).unwrap().probabilities[35],
            observe(&mut full).unwrap().probabilities[35],
        );
    }

    #[test]
    fn resource_clues_survive_harvest_but_ignore_player_created_crops() {
        for (board, target, candidate, ability) in [
            (include_str!("../tests/fixtures/mapgen_v1/rewind.json"), 128, 100, Some(AbilityType::BurnForest)),
            (include_str!("../tests/fixtures/mapgen_v1/harvest.json"), 32, 33, None),
        ] {
            let mut game = archived(board);
            let width = game.map_size();
            let capital = game.state.tribes[&1].cities[0].idx;
            game.state.tribes.get_mut(&1).unwrap().cities[0].border_size = 2;
            let _undo = polyfish::actions::city::claim_territory(
                &mut game.state,
                &get_square_indices(capital, 2, width),
                capital,
                false,
            );
            let tribe = game.state.tribes.get_mut(&1).unwrap();
            tribe.stars = 50;
            for tech_type in [TechnologyType::Construction, TechnologyType::Farming] {
                tribe.tech_vanilla.push(TechnologyState {
                    tech_type,
                    discovered: true,
                    discovered_turn: 1,
                });
            }
            game.post_load();
            let action = game
                .legal_moves()
                .into_iter()
                .find(|candidate| {
                    candidate.target_idx().ok() == Some(target)
                        && ability.map_or_else(
                            || candidate.move_type() == MoveType::Harvest,
                            |ability| candidate.ability_type() == Ok(ability),
                        )
                })
                .unwrap();
            let mut playback =
                recorded_match(game, [ReplayCommand::from_move(action.as_ref()).unwrap()]);
            let opening_probability = observe(&mut playback).unwrap().probabilities[candidate];
            let expected = ability.is_none().then_some(ResourceType::Fruit);
            for cursor in [0, 1, 0, 1] {
                playback.seek(cursor).unwrap();
                let resource = playback
                    .observed_resources(1)
                    .find_map(|(idx, resource)| (idx == target as i32).then_some(resource));
                assert_eq!(resource, expected);
                assert_eq!(
                    observe(&mut playback).unwrap().probabilities[candidate],
                    opening_probability,
                );
            }
            if ability.is_some() {
                let partial = recorded_match(playback.game().clone(), []);
                assert!(
                    partial
                        .observed_resources(1)
                        .all(|(idx, _)| idx != target as i32)
                );
            }
        }
    }

    #[test]
    fn a_crop_near_a_known_capital_still_boosts_a_candidate_until_a_ruin_rules_it_out() {
        let mut state = GameState::default();
        state.settings.size = 14;
        state.tribes.insert(
            1,
            TribeState {
                tribe_type: TribeType::Imperius,
                cities: vec![CityState {
                    idx: 44,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        for index in [44, 73] {
            let mut tile = TileState {
                climate: TribeType::Imperius,
                terrain_type: TerrainType::Field,
                ..Default::default()
            };
            tile.explorers.insert(1);
            state.tiles.insert(index, tile);
        }
        let crop = [(73, ResourceType::Crop)];
        let prior = estimate(&state, 1, std::iter::empty(), std::iter::empty());
        let updated = estimate(&state, 1, std::iter::empty(), crop.into_iter());
        assert!(updated[88].unwrap() > prior[88].unwrap());

        let blocked = estimate(&state, 1, [88].into_iter(), crop.into_iter());
        for index in [102, 103] {
            assert_eq!(blocked[index], Some(0.0));
        }
        assert!(blocked[116].unwrap() > 0.0);
    }

    #[test]
    fn a_crop_with_no_adjacent_fog_candidates_does_not_boost_the_outer_ring() {
        let mut state = GameState::default();
        state.settings.size = 14;
        state.tribes.insert(
            1,
            TribeState {
                tribe_type: TribeType::Imperius,
                ..Default::default()
            },
        );
        for index in get_square_indices(56, 1, 14) {
            let mut tile = TileState {
                climate: TribeType::Imperius,
                terrain_type: TerrainType::Field,
                ..Default::default()
            };
            tile.explorers.insert(1);
            state.tiles.insert(index, tile);
        }
        let prior = estimate(&state, 1, std::iter::empty(), std::iter::empty());
        assert!(prior[86].unwrap() > 0.0);

        let updated = estimate(
            &state,
            1,
            std::iter::empty(),
            [(56, ResourceType::Crop)].into_iter(),
        );
        assert_eq!(updated[86], prior[86]);
    }
}
