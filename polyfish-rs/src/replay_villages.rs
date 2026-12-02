use std::collections::HashSet;

use polyfish::{
    MapType, PlayerId, ResourceType, StructureType, TerrainType,
    functions::{get_square_indices, get_structure_type_at},
    mapgen::{RUIN_SETTLEMENT_CLEARANCE, capital_spawn_quadrant, get_tribe_biome_rates},
    replay::ReplayPlayback,
    states::GameState,
};
use serde::Serialize;

mod resource_clues;
use resource_clues::apply_resource_clues;

// Historical fit from Tiny Drylands.
const BASE_RATE: f32 = 0.1664;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Knowledge {
    Fog,
    Explored,
    Village,
    City,
    Ruin,
}

struct Estimate {
    knowledge: Knowledge,
    probability: Option<f32>,
}

#[derive(Serialize)]
pub(super) struct VillageBelief {
    observer: PlayerId,
    probabilities: Vec<Option<f32>>,
}

pub(super) fn observe(playback: &ReplayPlayback) -> Option<VillageBelief> {
    let game = playback.game();
    let settings = &game.state.settings;
    let match_config = settings.research?;
    if !settings._fow || settings.map_type != MapType::Drylands {
        return None;
    }

    let observer = match_config.observing_player(game.current_player_id());
    let board = polyfish::research::observation(game, observer);
    Some(VillageBelief {
        observer,
        probabilities: estimate(
            &board.state,
            observer,
            playback.observed_ruins(observer),
            playback.observed_resources(observer),
        ),
    })
}

fn edge_allows(index: i32, width: i32) -> bool {
    let (x, y) = (index % width, index / width);
    let edge = x.min(y).min(width - 1 - x).min(width - 1 - y);
    edge >= 1
}

fn estimate(
    board: &GameState,
    observer: PlayerId,
    ruins: impl Iterator<Item = i32>,
    resources: impl Iterator<Item = (i32, ResourceType)>,
) -> Vec<Option<f32>> {
    let width = board.settings.size;
    let count = width * width;
    let player_count = board.tribes.len();
    let mut knowledge = vec![Knowledge::Fog; count as usize];
    let mut known_capitals = HashSet::new();
    let mut occupied_quadrants = HashSet::new();
    for (&index, tile) in board.tiles.iter() {
        if tile.explorers.contains(&observer) {
            if tile.capital_of > 0 {
                known_capitals.insert(tile.capital_of);
                if let Some(quadrant) = capital_spawn_quadrant(index, width, player_count) {
                    occupied_quadrants.insert(quadrant);
                }
            }
            knowledge[index as usize] =
                if get_structure_type_at(board, index) == Some(StructureType::Village) {
                    Knowledge::Village
                } else {
                    Knowledge::Explored
                };
        }
    }
    for tribe in board.tribes.values() {
        for city in &tribe.cities {
            if knowledge[city.idx as usize] != Knowledge::Fog {
                knowledge[city.idx as usize] = Knowledge::City;
            }
        }
    }

    let mut near_settlement = vec![false; count as usize];
    for (index, cell) in knowledge.iter().enumerate() {
        if matches!(cell, Knowledge::Village | Knowledge::City) {
            for tile in get_square_indices(index as i32, 2, width) {
                near_settlement[tile as usize] = true;
            }
        }
    }

    let mut ruin_exclusion = vec![false; count as usize];
    for ruin in ruins {
        knowledge[ruin as usize] = Knowledge::Ruin;
        for tile in get_square_indices(ruin, RUIN_SETTLEMENT_CLEARANCE, width) {
            ruin_exclusion[tile as usize] = true;
        }
    }
    let has_hidden_capital = board.tribes.keys().any(|id| !known_capitals.contains(id));

    let terrain_prior = board
        .tribes
        .values()
        .map(|tribe| 1.0 - get_tribe_biome_rates(tribe.tribe_type).mountain)
        .sum::<f32>()
        / board.tribes.len().max(1) as f32;
    let mut tiles: Vec<_> = knowledge
        .into_iter()
        .enumerate()
        .map(|(index, knowledge)| {
            let probability = match knowledge {
                Knowledge::Fog
                    if edge_allows(index as i32, width)
                        && !near_settlement[index]
                        && !ruin_exclusion[index] =>
                {
                    Some(BASE_RATE * terrain_prior)
                }
                Knowledge::Fog | Knowledge::Explored | Knowledge::Ruin => Some(0.0),
                Knowledge::Village => Some(1.0),
                Knowledge::City => None,
            };
            Estimate {
                knowledge,
                probability,
            }
        })
        .collect();

    let constraints: Vec<_> = (0..count)
        .filter_map(|index| {
            if !matches!(
                tiles[index as usize].knowledge,
                Knowledge::Explored | Knowledge::Ruin
            ) || near_settlement[index as usize]
            {
                return None;
            }
            let legal_terrain = board.tiles.get(&index).is_some_and(|tile| {
                matches!(tile.terrain_type, TerrainType::Field | TerrainType::Forest)
            });
            if !legal_terrain || !edge_allows(index, width) {
                return None;
            }
            let neighborhood = get_square_indices(index, 2, width);
            // A hidden capital can account for the spacing without requiring a village.
            if has_hidden_capital
                && neighborhood.iter().any(|&tile| {
                    let cell = tile as usize;
                    tiles[cell].knowledge == Knowledge::Fog
                        && !near_settlement[cell]
                        && !ruin_exclusion[cell]
                        && capital_spawn_quadrant(tile, width, player_count)
                            .is_some_and(|quadrant| !occupied_quadrants.contains(&quadrant))
                })
            {
                return None;
            }
            let support: Vec<_> = neighborhood
                .into_iter()
                .filter(|&tile| {
                    tiles[tile as usize].knowledge == Knowledge::Fog
                        && tiles[tile as usize].probability.is_some_and(|p| p > 0.0)
                })
                .map(|tile| tile as usize)
                .collect();
            Some(support)
        })
        .collect();

    for _ in 0..3 {
        for support in &constraints {
            let held: f32 = support.iter().map(|&i| tiles[i].probability.unwrap()).sum();
            if held >= 1.0 {
                continue;
            }
            let room: f32 = support
                .iter()
                .map(|&i| 1.0 - tiles[i].probability.unwrap())
                .sum();
            if room <= 1e-9 {
                continue;
            }
            for &i in support {
                let tile = &mut tiles[i];
                let p = tile.probability.unwrap();
                tile.probability = Some((p + (1.0 - p) * (1.0 - held) / room).min(1.0));
            }
        }
    }
    apply_resource_clues(board, observer, &mut tiles, resources);
    tiles.into_iter().map(|tile| tile.probability).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyfish::{
        AbilityType, Game, MapSize, MoveType, TechnologyState, TechnologyType, TribeType,
        replay::{
            ReplayCommand, ReplayMetadata, ReplayPlayerMetadata, ReplayRecorder, ReplaySource,
        },
        research::{self, MatchConfig, Opponent},
        states::{CityState, TileState, TribeState},
    };

    fn new_match(seed: i64, opponent: Opponent) -> Game {
        research::new_match(
            MapSize::Small,
            [TribeType::Imperius, TribeType::Bardur],
            seed,
            MatchConfig::new(opponent, 2),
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

    #[test]
    fn native_replays_keep_the_human_view_or_follow_hotseat_turns() {
        for (opponent, next_observer) in [(Opponent::Normal, 1), (Opponent::Human, 2)] {
            let mut playback = recorded_match(new_match(0, opponent), [ReplayCommand::EndTurn]);
            assert_eq!(observe(&playback).unwrap().observer, 1);
            playback.seek(1).unwrap();
            let belief = observe(&playback).unwrap();
            assert_eq!(belief.observer, next_observer);
            let capital = playback.game().state.tribes[&next_observer].cities[0].idx;
            assert_eq!(belief.probabilities[capital as usize], None);
            playback.seek(0).unwrap();
            assert_eq!(observe(&playback).unwrap().observer, 1);
        }
    }

    #[test]
    fn an_unseen_capital_does_not_force_an_empty_tile_to_be_a_village() {
        let width = 14;
        let mut state = GameState::default();
        state.settings.size = width;
        let cap1 = 2 * width + 2; // (2, 2) in quadrant 0
        let cap2 = 2 * width + 10; // (10, 2) in quadrant 1 (unseen)
        state.tribes.insert(
            1,
            TribeState {
                id: 1,
                tribe_type: TribeType::Imperius,
                cities: vec![CityState {
                    idx: cap1,
                    owner: 1,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        state.tribes.insert(
            2,
            TribeState {
                id: 2,
                tribe_type: TribeType::Bardur,
                cities: vec![CityState {
                    idx: cap2,
                    owner: 2,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        let center = 5 * width + 8; // (8, 5), dist 6 from cap1
        let fog_in_q1 = 3 * width + 9; // (9, 3), in unoccupied quadrant 1
        assert_eq!(capital_spawn_quadrant(fog_in_q1, width, 2), Some(1));
        for index in 0..(width * width) {
            let mut tile = TileState {
                climate: TribeType::Imperius,
                terrain_type: TerrainType::Field,
                ..Default::default()
            };
            if index == cap1 {
                tile.capital_of = 1;
                tile.explorers.insert(1);
            } else if index == cap2 {
                tile.capital_of = 2;
            }
            state.tiles.insert(index, tile);
        }
        // Explore the entire 5x5 neighborhood around `center` except `fog_in_q1`.
        for index in get_square_indices(center, 2, width) {
            if index != fog_in_q1 {
                state.tiles.get_mut(&index).unwrap().explorers.insert(1);
            }
        }

        let probs = estimate(&state, 1, std::iter::empty(), std::iter::empty());
        assert!(probs[fog_in_q1 as usize].unwrap() < 1.0);
    }

    #[test]
    fn an_occupied_quadrant_cannot_hide_a_second_capital() {
        let width = 16;
        let mut state = GameState::default();
        state.settings.size = width;
        let cap1 = 2 * width + 2; // (2, 2) in quadrant 0
        let cap2 = 12 * width + 12; // (12, 12) in quadrant 3 (unseen)
        state.tribes.insert(
            1,
            TribeState {
                id: 1,
                tribe_type: TribeType::Imperius,
                cities: vec![CityState {
                    idx: cap1,
                    owner: 1,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        state.tribes.insert(
            2,
            TribeState {
                id: 2,
                tribe_type: TribeType::Bardur,
                cities: vec![CityState {
                    idx: cap2,
                    owner: 2,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        let center = 5 * width + 5; // (5, 5), dist 3 from cap1
        let fog_in_q0 = 5 * width + 3; // (3, 5), in occupied quadrant 0, dist 3 from cap1
        assert_eq!(capital_spawn_quadrant(cap1, width, 2), Some(0));
        assert_eq!(capital_spawn_quadrant(fog_in_q0, width, 2), Some(0));
        for index in 0..(width * width) {
            let mut tile = TileState {
                climate: TribeType::Imperius,
                terrain_type: TerrainType::Field,
                ..Default::default()
            };
            if index == cap1 {
                tile.capital_of = 1;
                tile.explorers.insert(1);
            } else if index == cap2 {
                tile.capital_of = 2;
            }
            state.tiles.insert(index, tile);
        }
        for index in get_square_indices(center, 2, width) {
            if index != fog_in_q0 {
                state.tiles.get_mut(&index).unwrap().explorers.insert(1);
            }
        }

        let probs = estimate(&state, 1, std::iter::empty(), std::iter::empty());
        assert_eq!(probs[fog_in_q0 as usize], Some(1.0));
    }

    #[test]
    fn a_partial_replay_keeps_resource_clues_with_a_known_origin() {
        let game = research::new_match(
            MapSize::Small,
            [TribeType::XinXi, TribeType::Imperius],
            3,
            MatchConfig::new(Opponent::Normal, 2),
        );
        let mut full = recorded_match(game, [ReplayCommand::EndTurn, ReplayCommand::EndTurn]);
        full.seek(2).unwrap();
        let partial = recorded_match(full.game().clone(), []);
        let expected: Vec<_> = full.observed_resources(1).collect();
        assert!(!expected.is_empty());
        assert_eq!(partial.observed_resources(1).collect::<Vec<_>>(), expected);
        assert_eq!(
            observe(&partial).unwrap().probabilities,
            observe(&full).unwrap().probabilities,
        );
    }

    #[test]
    fn resource_clues_survive_harvest_but_ignore_player_created_crops() {
        for ability in [Some(AbilityType::BurnForest), None] {
            let (game, action, target, candidate, expected) = (0..20)
                .find_map(|seed| {
                    let mut game = new_match(seed, Opponent::Normal);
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
                    for tech_type in [
                        TechnologyType::Construction,
                        TechnologyType::Farming,
                        TechnologyType::Hunting,
                    ] {
                        tribe.tech_vanilla.push(TechnologyState {
                            tech_type,
                            discovered: true,
                            discovered_turn: 1,
                        });
                    }
                    game.post_load();
                    let opening = recorded_match(game.clone(), []);
                    let probs = observe(&opening).unwrap().probabilities;
                    let chosen = game.legal_moves().into_iter().find_map(|m| {
                        let matches_kind = ability.map_or_else(
                            || m.move_type() == MoveType::Harvest,
                            |ab| m.ability_type() == Ok(ab),
                        );
                        if !matches_kind {
                            return None;
                        }
                        let target = m.target_idx().ok()?;
                        let candidate = get_square_indices(target as i32, 2, width)
                            .into_iter()
                            .find(|&idx| {
                                probs[idx as usize].is_some_and(|p| p > 0.0 && p < 1.0)
                            })? as usize;
                        let expected = if ability.is_none() {
                            game.state
                                .resources
                                .get(&(target as i32))
                                .and_then(Option::as_ref)
                                .map(|r| r.resource_type)
                        } else {
                            None
                        };
                        Some((m, target, candidate, expected))
                    })?;
                    Some((game, chosen.0, chosen.1, chosen.2, chosen.3))
                })
                .expect("should find a valid test case");

            let mut playback =
                recorded_match(game, [ReplayCommand::from_move(action.as_ref()).unwrap()]);
            let opening_probability = observe(&playback).unwrap().probabilities[candidate];
            for cursor in [0, 1, 0, 1] {
                playback.seek(cursor).unwrap();
                let resource = playback
                    .observed_resources(1)
                    .find_map(|(idx, resource)| (idx == target as i32).then_some(resource));
                assert_eq!(resource, expected);
                assert_eq!(
                    observe(&playback).unwrap().probabilities[candidate],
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
