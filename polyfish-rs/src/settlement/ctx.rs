use crate::functions::get_chebyshev_distance;
use crate::{MapType, TerrainType};

use super::Fidelity;
use super::observation::{Observation, Site, climate_id};
use super::params::{LIKELIHOOD_FLOOR, c3_evidence, climate_p_seat2};

pub(super) struct Ctx<'a> {
    pub(super) observation: &'a Observation,
    pub(super) player_count: usize,
    pub(super) own_capital: Option<i32>,
    pub(super) sighted_capital: Option<i32>,
    pub(super) own_climate: i32,
    pub(super) opp_climate: i32,
    pub(super) has_opponent: bool,
    pub(super) fidelity: Fidelity,
    land_rate: f32,
    own_mountain: f32,
    opp_mountain: f32,
}

impl<'a> Ctx<'a> {
    pub(super) fn new(observation: &'a Observation, fidelity: Fidelity) -> Self {
        let sighted_capital = observation
            .tiles
            .iter()
            .enumerate()
            .find_map(|(index, tile)| {
                (matches!(
                    tile.map(|tile| tile.site),
                    Some(Site::City { capital: true })
                ) && observation.own_capital != Some(index as i32))
                .then_some(index as i32)
            });
        let mut land = 0;
        let mut seen = 0;
        for tile in observation.tiles.iter().flatten() {
            seen += 1;
            land += usize::from(!matches!(
                tile.terrain,
                TerrainType::Water | TerrainType::Ocean
            ));
        }
        Self {
            observation,
            player_count: observation.player_count.max(2),
            own_capital: observation.own_capital,
            sighted_capital,
            own_climate: climate_id(observation.own_tribe),
            opp_climate: climate_id(observation.opponent_tribe),
            has_opponent: observation.opponent != observation.observer,
            fidelity,
            land_rate: if seen == 0 {
                1.0
            } else {
                (land as f32 / seen as f32).clamp(0.05, 1.0)
            },
            own_mountain: crate::mapgen::get_tribe_biome_rates(observation.own_tribe).mountain,
            opp_mountain: crate::mapgen::get_tribe_biome_rates(observation.opponent_tribe).mountain,
        }
    }

    pub(super) fn explored(&self, index: i32) -> bool {
        self.observation.tile(index).is_some()
    }

    pub(super) fn climate_of(&self, index: i32) -> Option<i32> {
        self.observation
            .tile(index)
            .map(|tile| tile.climate)
            .filter(|&climate| climate != 0)
    }

    pub(super) fn p_opponent_climate(&self, index: i32, opponent: i32) -> f32 {
        let Some(own) = self.own_capital else {
            return 0.5;
        };
        let delta = get_chebyshev_distance(index, own, self.observation.width)
            - get_chebyshev_distance(index, opponent, self.observation.width);
        if self.observation.observer < self.observation.opponent {
            climate_p_seat2(delta)
        } else {
            1.0 - climate_p_seat2(-delta)
        }
    }

    pub(super) fn climate_log_likelihood(&self, capital: i32) -> f32 {
        let weight = c3_evidence();
        if weight <= 0.0 {
            return 0.0;
        }
        let mut total = 0.0;
        let mut count = 0;
        for (index, tile) in self.observation.tiles.iter().enumerate() {
            let Some(tile) = tile else { continue };
            let likelihood = if tile.climate != 0 && tile.climate == self.opp_climate {
                self.p_opponent_climate(index as i32, capital)
            } else if tile.climate != 0 && tile.climate == self.own_climate {
                1.0 - self.p_opponent_climate(index as i32, capital)
            } else {
                continue;
            };
            total += likelihood
                .clamp(LIKELIHOOD_FLOOR, 1.0 - LIKELIHOOD_FLOOR)
                .ln();
            count += 1;
        }
        total / count.max(1) as f32 * weight
    }

    pub(super) fn mountain_rate(&self, affinity: f32) -> f32 {
        self.own_mountain * (1.0 - affinity) + self.opp_mountain * affinity
    }

    pub(super) fn p_land(&self) -> f32 {
        if self.observation.map_type == MapType::Drylands {
            1.0
        } else {
            self.land_rate
        }
    }
}
