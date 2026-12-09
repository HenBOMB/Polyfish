//! C4 → C3 → elimination: the opponent-capital posterior, and the per-tile
//! affinity field it induces. Nothing here touches village existence.

use super::{capital_support_by_quad, quad_of};

use super::MapBelief;
use super::ctx::Ctx;

impl MapBelief {
    /// Infer the selected opponent's capital from the map's placement rules and visible clues.
    pub(super) fn solve_capital(&mut self, ctx: &Ctx) {
        if let Some(seen) = ctx.sighted_capital {
            if ctx
                .observation
                .tile(seen)
                .is_some_and(|tile| tile.owner == self.opponent)
            {
                self.confirm_capital(seen);
            }
            return;
        }

        let symmetry = ctx.observation.symmetric;
        let size = self.size;
        let tile_count = self.capital.len() as i32;
        let mirrored = ctx.own_capital.map(|own| tile_count - 1 - own);
        if ctx.player_count == 2
            && symmetry == Some(true)
            && let Some(mirrored) = mirrored
        {
            if !ctx.explored(mirrored) {
                self.confirm_capital(mirrored);
            }
            return;
        }

        let quadrant_map = crate::mapgen::uses_capital_quadrants(ctx.observation.map_type);
        let mut cells: Vec<i32> = if quadrant_map {
            let support = capital_support_by_quad(size, ctx.player_count);
            let own_quad = ctx.own_capital.and_then(|c| quad_of(c, &support));
            support
                .into_iter()
                .enumerate()
                .filter(|(q, _)| Some(*q) != own_quad)
                .flat_map(|(_, cells)| cells)
                .collect()
        } else {
            // Pangea and Continents choose a site on their landmasses, within a two-tile margin.
            (2..size - 2)
                .flat_map(|y| (2..size - 2).map(move |x| y * size + x))
                .collect()
        };
        // Old saves may predate the symmetry flag. Keep both placement paths possible.
        if ctx.player_count == 2 && symmetry != Some(false) && quadrant_map {
            if let Some(mirrored) = mirrored {
                cells.push(mirrored);
            } else {
                let reflected: Vec<_> = cells.iter().map(|&cell| tile_count - 1 - cell).collect();
                cells.extend(reflected);
            }
            cells.sort_unstable();
            cells.dedup();
        }
        let cells: Vec<_> = cells
            .into_iter()
            .filter(|&cell| (0..tile_count).contains(&cell) && !ctx.explored(cell))
            .collect();
        if cells.is_empty() {
            return;
        }

        // C3: reweight the surviving hypotheses by how well each explains the
        // climate actually observed on explored land tiles.
        let mut log_w: Vec<f32> = cells
            .iter()
            .map(|&k| ctx.climate_log_likelihood(k))
            .collect();
        let max = log_w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            log_w.iter_mut().for_each(|w| *w = 0.0);
        }
        let mut total = 0.0f32;
        let mut w: Vec<f32> = log_w
            .iter()
            .map(|&l| {
                let v = (l - max).exp();
                total += v;
                v
            })
            .collect();
        if total <= 0.0 || !total.is_finite() {
            let u = 1.0 / cells.len() as f32;
            w = vec![u; cells.len()];
            total = 1.0;
        }
        for (&c, wi) in cells.iter().zip(w.iter()) {
            if let Some(slot) = self.capital.get_mut(c.max(0) as usize) {
                *slot = wi / total;
            }
        }
    }

    fn confirm_capital(&mut self, index: i32) {
        if let Some(slot) = self.capital.get_mut(index as usize) {
            *slot = 1.0;
            self.capital_confirmed = Some(index);
        }
    }

    /// P(tile is in the opponent's generator region), inferred from the original capitals and climate.
    pub(super) fn fill_affinity(&mut self, ctx: &Ctx) {
        let capitals: Vec<_> = if let Some(index) = ctx.sighted_capital {
            vec![(index, 1.0)]
        } else {
            self.capital
                .iter()
                .enumerate()
                .filter_map(|(index, &p)| (p > 0.0).then_some((index as i32, p)))
                .collect()
        };
        let mass: f32 = capitals.iter().map(|&(_, p)| p).sum();
        for (index, affinity) in self.affinity.iter_mut().enumerate() {
            let index = index as i32;
            *affinity = if ctx.own_climate != ctx.opp_climate
                && let Some(climate) = ctx.climate_of(index)
            {
                if climate == ctx.opp_climate { 1.0 } else { 0.0 }
            } else if mass > 0.0 {
                capitals
                    .iter()
                    .map(|&(capital, p)| p * ctx.p_opponent_climate(index, capital))
                    .sum::<f32>()
                    / mass
            } else {
                0.0
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::game::Game;
    use crate::mapgen::{self, MapGenSettings};
    use crate::settlement::Observation;
    use crate::{GameState, MapSize, MapType, TribeType};

    use super::*;

    fn open(settings: MapGenSettings) -> GameState {
        let mut game = Game {
            state: mapgen::generate(settings),
        };
        game.post_load();
        game.state
    }

    #[test]
    fn symmetric_tiny_board_reflects_the_capital_and_legacy_saves_keep_support() {
        let state = (0..16)
            .map(|seed| {
                open(MapGenSettings {
                    size: MapSize::Tiny,
                    map_type: MapType::Drylands,
                    symmetric: true,
                    seed,
                    ..MapGenSettings::default()
                })
            })
            .find(|state| state.tribes[&1].starting_tile_coords.idx == 24)
            .expect("at least one seed places the near capital at 24");
        assert_eq!(state.tribes[&2].starting_tile_coords.idx, 96);
        assert_eq!(
            MapBelief::observe(&state, 1).capital_top(3),
            vec![(96, 1.0)]
        );
        assert_eq!(
            MapBelief::observe(&state, 2).capital_top(3),
            vec![(24, 1.0)]
        );

        let mut saved = serde_json::to_value(state).unwrap();
        assert_eq!(saved["settings"]["symmetric"], true);
        saved["settings"]
            .as_object_mut()
            .unwrap()
            .remove("symmetric");
        let legacy = serde_json::from_value(saved).unwrap();
        let belief = MapBelief::observe(&legacy, 1);
        assert!(belief.p_capital(96) > 0.0);
        assert!(belief.capital_live() > 1);
    }

    #[test]
    fn landmass_capitals_outside_quadrants_have_prior_support() {
        for map_type in [MapType::Continents, MapType::Pangea] {
            let mut outside_quadrants = false;
            for seed in 0..8 {
                let state = open(MapGenSettings {
                    size: MapSize::Tiny,
                    map_type,
                    seed,
                    ..MapGenSettings::default()
                });
                let capital = state.tribes[&2].starting_tile_coords.idx;
                outside_quadrants |= mapgen::capital_spawn_quadrant(capital, 11, 2).is_none();
                assert!(
                    MapBelief::observe(&state, 1).p_capital(capital) > 0.0,
                    "{map_type:?}, seed {seed}, capital {capital}"
                );
            }
            assert!(outside_quadrants, "{map_type:?}");
        }
    }

    #[test]
    fn mirror_match_climate_tags_do_not_change_inferences() {
        let state = open(MapGenSettings {
            size: MapSize::Tiny,
            map_type: MapType::Drylands,
            tribes: vec![TribeType::Imperius; 2],
            ..MapGenSettings::default()
        });
        let mut observation = Observation::capture(&state, 1);
        assert!(
            observation
                .tiles
                .iter()
                .flatten()
                .any(|tile| tile.climate != 0)
        );
        let tagged = MapBelief::from_observation(&observation);
        for tile in observation.tiles.iter_mut().flatten() {
            tile.climate = 0;
        }
        let untagged = MapBelief::from_observation(&observation);
        assert!(tagged.capital_live() > 1);
        assert_eq!(tagged.capital, untagged.capital);
        assert_eq!(tagged.affinity, untagged.affinity);
    }

    #[test]
    fn a_unique_opponent_crown_can_restore_a_missing_legacy_start_coordinate() {
        let mut state = open(MapGenSettings {
            size: MapSize::Tiny,
            map_type: MapType::Drylands,
            ..MapGenSettings::default()
        });
        let opponent_capital = state.tribes[&2].starting_tile_coords.idx;
        state.tribes[&2].starting_tile_coords = Default::default();
        assert_eq!(Observation::capture(&state, 1).opponent_capital, None);

        state.tiles[&opponent_capital].explorers.insert(1);
        assert_eq!(
            MapBelief::observe(&state, 1).capital_top(2),
            vec![(opponent_capital, 1.0)]
        );
        let view = crate::research::observation(
            &Game {
                state: state.clone(),
            },
            1,
        );
        assert_eq!(
            MapBelief::observe(&view.state, 1).capital_top(2),
            vec![(opponent_capital, 1.0)]
        );

        state.tribes[&1].starting_tile_coords = Default::default();
        assert_eq!(Observation::capture(&state, 1).opponent_capital, None);
    }

    #[test]
    fn selected_opponents_original_capital_is_distinct_from_current_city_ownership() {
        let mut state = open(MapGenSettings {
            size: MapSize::Small,
            map_type: MapType::Drylands,
            tribes: vec![TribeType::Imperius, TribeType::Bardur, TribeType::Oumaji],
            ..MapGenSettings::default()
        });
        let opponent_capital = state.tribes[&2].starting_tile_coords.idx;
        let third_capital = state.tribes[&3].starting_tile_coords.idx;
        state.settings.current_player_turn_id = 2;
        let _ = crate::actions::city::capture_city(&mut state, third_capital).unwrap();
        state.settings.current_player_turn_id = 1;
        state.tiles[&third_capital].explorers.insert(1);
        let before = MapBelief::observe(&state, 1);
        assert_eq!(before.opponent, 2);
        assert_eq!(before.p_capital(third_capital), 0.0);
        assert_eq!(before.p_enemy_city(third_capital), 1.0);
        assert!(before.p_capital(opponent_capital) > 0.0);

        state.tiles[&opponent_capital].explorers.insert(1);
        assert_eq!(
            MapBelief::observe(&state, 1).capital_top(2),
            vec![(opponent_capital, 1.0)]
        );
        let _ = crate::actions::city::capture_city(&mut state, opponent_capital).unwrap();
        let game = Game { state };
        let restricted = crate::research::observation(&game, 1);
        for state in [&game.state, &restricted.state] {
            let after = MapBelief::observe(state, 1);
            assert_eq!(after.capital_live(), 0);
            assert_eq!(after.p_enemy_city(opponent_capital), 0.0);
            assert_eq!(after.p_enemy_city(third_capital), 1.0);
        }
    }
}
