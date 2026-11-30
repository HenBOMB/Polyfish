use polyfish::{
    MapType, PlayerId, StructureType, TerrainType,
    functions::{get_square_indices, get_structure_type_at},
    mapgen::{RUIN_SETTLEMENT_CLEARANCE, get_tribe_biome_rates},
    replay::{ReplayPlayback, ReplaySource},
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
    if !settings._fow
        || settings.map_type != MapType::Drylands
        || playback.replay().metadata.source != ReplaySource::PolyfishUi
    {
        return None;
    }

    let observer = if match_config.bot_seat == 1 { 2 } else { 1 };
    let board = polyfish::research::observation(game, observer);
    Some(VillageBelief {
        observer,
        probabilities: estimate(&board.state, observer, playback.observed_ruins(observer)),
    })
}

fn edge_allows(index: i32, width: i32) -> bool {
    let (x, y) = (index % width, index / width);
    let edge = x.min(y).min(width - 1 - x).min(width - 1 - y);
    edge >= 2 && edge != 3
}

fn estimate(
    board: &GameState,
    observer: PlayerId,
    ruins: impl Iterator<Item = i32>,
) -> Vec<Option<f32>> {
    let width = board.settings.size;
    let count = width * width;
    let mut knowledge = vec![Knowledge::Fog; count as usize];
    for (&index, tile) in board.tiles.iter() {
        if tile.explorers.contains(&observer) {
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
            let support: Vec<_> = get_square_indices(index, 2, width)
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
    apply_resource_clues(board, observer, &mut tiles);
    tiles.into_iter().map(|tile| tile.probability).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyfish::{
        ResourceType, TribeType,
        states::{CityState, ResourceState, TileState, TribeState},
    };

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
        let prior = estimate(&state, 1, std::iter::empty());
        state.resources.insert(
            73,
            Some(ResourceState {
                resource_type: ResourceType::Crop,
            }),
        );
        let updated = estimate(&state, 1, std::iter::empty());
        assert!(updated[88].unwrap() > prior[88].unwrap());

        let blocked = estimate(&state, 1, [88].into_iter());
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
        let prior = estimate(&state, 1, std::iter::empty());
        assert!(prior[86].unwrap() > 0.0);
        state.resources.insert(
            56,
            Some(ResourceState {
                resource_type: ResourceType::Crop,
            }),
        );

        let updated = estimate(&state, 1, std::iter::empty());
        assert_eq!(updated[86], prior[86]);
    }
}
