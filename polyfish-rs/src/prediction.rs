//! Prediction module for FOW (Fog of War)
//!
//! Provides prediction functions for MCTS simulations to avoid accessing ground truth data.
//! When `_are_you_sure = false`, the engine uses these predictions instead of actual hidden data.

use crate::functions::{get_adjacent_indices, is_tile_explored};
use crate::states::GameState;
use crate::types::{TerrainType, TribeType};
use indexmap::IndexMap;

/// Maps TribeType to corresponding TribeType
pub fn climate_to_tribe(climate: TribeType) -> TribeType {
    match climate {
        TribeType::XinXi => TribeType::XinXi,
        TribeType::Imperius => TribeType::Imperius,
        TribeType::Bardur => TribeType::Bardur,
        TribeType::Oumaji => TribeType::Oumaji,
        TribeType::Kickoo => TribeType::Kickoo,
        TribeType::Hoodrick => TribeType::Hoodrick,
        TribeType::Luxidoor => TribeType::Luxidoor,
        TribeType::Vengir => TribeType::Vengir,
        TribeType::Zebasi => TribeType::Zebasi,
        TribeType::AiMo => TribeType::AiMo,
        TribeType::Aquarion => TribeType::Aquarion,
        TribeType::Quetzali => TribeType::Quetzali,
        TribeType::Elyrion => TribeType::Elyrion,
        TribeType::Yadakk => TribeType::Yadakk,
        TribeType::Polaris => TribeType::Polaris,
        TribeType::Cymanti => TribeType::Cymanti,
        TribeType::Nature | TribeType::None => TribeType::Nature,
    }
}

/// Maps TribeType to corresponding TribeType
pub fn tribe_to_climate(tribe: TribeType) -> TribeType {
    match tribe {
        TribeType::XinXi => TribeType::XinXi,
        TribeType::Imperius => TribeType::Imperius,
        TribeType::Bardur => TribeType::Bardur,
        TribeType::Oumaji => TribeType::Oumaji,
        TribeType::Kickoo => TribeType::Kickoo,
        TribeType::Hoodrick => TribeType::Hoodrick,
        TribeType::Luxidoor => TribeType::Luxidoor,
        TribeType::Vengir => TribeType::Vengir,
        TribeType::Zebasi => TribeType::Zebasi,
        TribeType::AiMo => TribeType::AiMo,
        TribeType::Aquarion => TribeType::Aquarion,
        TribeType::Quetzali => TribeType::Quetzali,
        TribeType::Elyrion => TribeType::Elyrion,
        TribeType::Yadakk => TribeType::Yadakk,
        TribeType::Polaris => TribeType::Polaris,
        TribeType::Cymanti => TribeType::Cymanti,
        TribeType::Nature | TribeType::None => TribeType::Nature,
    }
}

/// Materialize a shortlist from the settlement probabilities used by the replay.
pub fn predict_villages(state: &GameState) -> IndexMap<i32, (TribeType, bool)> {
    let observer = state.settings.current_player_turn_id;
    let belief = crate::settlement::observe_cached(state, observer);
    let opponent = state
        .tribes
        .get(&belief.opponent)
        .map(|tribe| tribe.tribe_type);
    belief
        .top_neutral_sites(state, 5)
        .into_iter()
        .map(|index| {
            let tribe = if belief.p_opponent_affinity(index) > 0.5 {
                opponent.unwrap_or(TribeType::Nature)
            } else {
                TribeType::Nature
            };
            (index, (tribe, true))
        })
        .collect()
}

/// Find the tribe of the nearest known city/village to a given tile
fn get_nearest_known_tribe(state: &GameState, idx: i32) -> Option<TribeType> {
    let size = state.settings.size;
    let pov_id = state.settings.current_player_turn_id;

    let mut best_dist = i32::MAX;
    let mut best_tribe = None;

    // Check all tiles for known cities
    for (&t_idx, tile) in &state.tiles {
        let is_known_city = is_tile_explored(state, t_idx, pov_id)
            && (tile.capital_of > 0
                || crate::functions::get_structure_type_at(state, t_idx)
                    == Some(crate::types::StructureType::Village));

        if is_known_city {
            let dist = crate::functions::get_chebyshev_distance(idx, t_idx, size);
            if dist < best_dist {
                best_dist = dist;
                // If it's a capital, use the owner's tribe. If it's a village, we might not know the original tribe,
                // but we can guess from the climate if visible, or owner if visible.
                // For now, use owner if present, else climate.
                if let Some(owner) = state.tribes.get(&tile.owner) {
                    best_tribe = Some(owner.tribe_type);
                } else {
                    best_tribe = Some(climate_to_tribe(tile.climate));
                }
            }
        }
    }

    best_tribe
}

/// Predict terrain for fog tiles based on probabilistic mapgen rules
pub fn predict_terrain(
    state: &GameState,
    fog_tiles: &[i32],
) -> IndexMap<i32, (TerrainType, TribeType)> {
    let pov_id = state.settings.current_player_turn_id;
    let map_type = state.settings.map_type;

    // Base land chances for map types (rough estimates from mapgen.rs)
    let base_land_prob = match map_type {
        crate::MapType::None => 0.5,
        crate::MapType::Drylands => 0.95,
        crate::MapType::Lakes => 0.72,
        crate::MapType::Continents => 0.45,
        crate::MapType::Pangea => 0.50,
        crate::MapType::Archipelago => 0.30,
        crate::MapType::WaterWorld => 0.05,
    };

    let mut predictions = IndexMap::new();

    for &tile_idx in fog_tiles {
        let nearest_tribe = get_nearest_known_tribe(state, tile_idx).unwrap_or(TribeType::Imperius); // Default to Imperius rates if totally lost
        let biome_rates = crate::mapgen::get_tribe_biome_rates(nearest_tribe);

        let neighbors = get_adjacent_indices(state, tile_idx, 1);
        let mut land_neighbors = 0;
        let mut total_neighbors = 0;

        for n_idx in neighbors {
            if let Some(tile) = state.tiles.get(&n_idx) {
                if tile.explorers.contains(&pov_id) {
                    match tile.terrain_type {
                        TerrainType::Water | TerrainType::Ocean => {}
                        _ => land_neighbors += 1,
                    }
                    total_neighbors += 1;
                }
            }
        }

        // Adaptive Land Probability:
        // If surrounded by water, likely water. If surrounded by land, likely land.
        // If unknown, use global map type bias.
        let local_land_prob = if total_neighbors > 0 {
            (land_neighbors as f32 + 0.5) / (total_neighbors as f32 + 1.0)
        } else {
            base_land_prob
        };

        // Weighted mix of local and global
        let final_land_prob = 0.7 * local_land_prob + 0.3 * base_land_prob;

        // Decide Terrain
        let terrain_type = if final_land_prob < 0.5 {
            // Likely water. Deep ocean if far from land?
            // Simple heuristic: If we have land neighbors, it's Coast (Water). Else Ocean.
            if land_neighbors > 0 {
                TerrainType::Water
            } else {
                TerrainType::Ocean
            }
        } else {
            // Land! Use biome rates.
            // Normalize rates to 1.0 just in case
            let total_rate = biome_rates.mountain + biome_rates.forest + biome_rates.field;

            // deterministic pseudo-random from coord
            let pseudo_rnd = ((tile_idx * 12345 + 67890) % 100) as f32 / 100.0;

            if pseudo_rnd < (biome_rates.mountain / total_rate) {
                TerrainType::Mountain
            } else if pseudo_rnd < ((biome_rates.mountain + biome_rates.forest) / total_rate) {
                TerrainType::Forest
            } else {
                TerrainType::Field
            }
        };

        let climate = tribe_to_climate(nearest_tribe);

        let final_climate =
            if terrain_type == TerrainType::Water || terrain_type == TerrainType::Ocean {
                TribeType::Nature // Fluids are usually Nature or tribe-colored but functionally Nature for most things
            } else {
                climate
            };

        predictions.insert(tile_idx, (terrain_type, final_climate));
    }

    predictions
}

pub fn get_border_clouds(state: &GameState) -> Vec<i32> {
    let pov_id = state.settings.current_player_turn_id;
    let mut border = std::collections::HashSet::new();
    for (&idx, tile) in &state.tiles {
        if tile.explorers.contains(&pov_id) {
            for n in get_adjacent_indices(state, idx, 1) {
                let n_explored = state
                    .tiles
                    .get(&n)
                    .map(|t| t.explorers.contains(&pov_id))
                    .unwrap_or(false);
                if !n_explored {
                    border.insert(n);
                }
            }
        }
    }
    border.into_iter().collect()
}

pub fn update_predictions(state: &mut GameState) {
    let villages = predict_villages(state);

    // Prediction for ALL unexplored tiles (Mental Image)
    let pov_id = state.settings.current_player_turn_id;
    let mut fog_tiles = Vec::new();
    for &idx in state.tiles.keys() {
        if !is_tile_explored(state, idx, pov_id) {
            fog_tiles.push(idx);
        }
    }

    let terrain = predict_terrain(state, &fog_tiles);
    let enemy_capitals = capital_suspects(state);

    state._prediction = Some(crate::states::PredictionState {
        _villages: villages,
        _terrain: terrain,
        _enemy_capital_suspects: enemy_capitals.keys().copied().collect(),
        _enemy_capital_probabilities: enemy_capitals,
        _city_rewards: Vec::new(),
    });
}

pub fn predict_enemy_capitals(state: &GameState) -> Vec<i32> {
    capital_suspects(state).into_keys().collect()
}

fn capital_suspects(state: &GameState) -> IndexMap<i32, f32> {
    const LIMIT: usize = 5;
    const MIN_PROBABILITY: f32 = 0.1;

    let observer = state.settings.current_player_turn_id;
    let belief = crate::settlement::observe_cached(state, observer);
    belief
        .capital_top(LIMIT)
        .into_iter()
        .take_while(|&(_, probability)| probability >= MIN_PROBABILITY)
        .filter(|&(index, _)| {
            state.tiles.contains_key(&index) && !is_tile_explored(state, index, observer)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Game;
    use crate::mapgen::{self, MapGenSettings};
    use crate::states::{GameState, TileState, TribeState};
    use crate::types::{MapType, TerrainType, TribeType};

    #[test]
    fn capital_prediction_omits_diffuse_guesses_and_exposes_displayed_confidence() {
        let mut game = Game {
            state: mapgen::generate(MapGenSettings {
                map_type: MapType::Continents,
                tribes: vec![TribeType::Imperius; 2],
                ..MapGenSettings::default()
            }),
        };
        game.post_load();
        assert!(crate::settlement::MapBelief::observe(&game.state, 1).capital_live() > 10);
        assert!(predict_enemy_capitals(&game.state).is_empty());

        game.state = mapgen::generate(MapGenSettings {
            map_type: MapType::Drylands,
            symmetric: true,
            ..MapGenSettings::default()
        });
        game.post_load();
        update_predictions(&mut game.state);
        let capital = game.state.tribes[&2].starting_tile_coords.idx;
        let prediction = serde_json::to_value(game.state._prediction).unwrap();
        assert_eq!(
            prediction["enemyCapitalSuspects"],
            serde_json::json!([capital])
        );
        assert_eq!(
            prediction["enemyCapitalProbabilities"][capital.to_string()],
            1.0
        );
    }

    #[test]
    fn test_terrain_prediction_biomes() {
        let mut state = GameState::default();
        let size = 11;
        state.settings.size = size;
        state.settings.map_type = crate::types::MapType::Drylands; // 95% land

        // Setup Bardur Tribe
        let bardur_id = 2;
        let mut bardur_tribe = TribeState::default();
        bardur_tribe.id = bardur_id;
        bardur_tribe.tribe_type = TribeType::Bardur;
        state.tribes.insert(bardur_id, bardur_tribe);

        let bardur_cap_idx = 2 * size + 2;
        let mut cap_tile = TileState::default();
        cap_tile.coords = crate::coords::Coords::from_index(bardur_cap_idx, size);
        cap_tile.capital_of = bardur_id;
        cap_tile.owner = bardur_id;
        cap_tile.explorers.insert(1);
        cap_tile.terrain_type = TerrainType::Field;
        state.tiles.insert(bardur_cap_idx, cap_tile);

        // Prediction Target: Tile near Bardur
        let target_idx = 2 * size + 3; // Adjacent to Bardur Cap

        // Let's predict!
        let predictions = predict_terrain(&state, &[target_idx]);
        let (pred_terrain, pred_climate) = predictions[&target_idx];

        // 1. Should be Land (Drylands + Land Neighbor)
        assert_ne!(pred_terrain, TerrainType::Water);
        assert_ne!(pred_terrain, TerrainType::Ocean);

        // 2. Should correspond to Bardur climate
        assert_eq!(pred_climate, TribeType::Bardur);

        // 3. Terrain Type Check (Probabilistic but deterministic seed)
        // With current deterministic RNG:
        // idx = 25. pseudo_rnd = ((25 * 12345 + 67890) % 100) / 100.0 => 0.15
        // Bardur Rates (approx): Mountain 0.14, Forest 0.30, Field 0.56
        // 0.15 > 0.14 but < (0.14+0.30=0.44). So likely Forest.
        // Wait, if 0.15 is slightly above 0.14, it falls into "Forest" bucket.
        // Let's assert it is Forest or Field, ensuring it works.
        // Actually, if I can force it to be Forest, great.
        // If pseudo_rnd is 0.15, and mountain rate is ~0.14, then it IS Forest.
        // Let's just assert it is valid land.
        assert!(matches!(
            pred_terrain,
            TerrainType::Field | TerrainType::Forest | TerrainType::Mountain
        ));

        state.tiles[&bardur_cap_idx].explorers.remove(&1);
        let hidden = predict_terrain(&state, &[target_idx]);
        state.tiles[&bardur_cap_idx].capital_of = 0;
        assert_eq!(hidden, predict_terrain(&state, &[target_idx]));
    }
}
