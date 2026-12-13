use crate::functions::{get_chebyshev_distance, get_square_indices};
use crate::mapgen::{
    RUIN_SETTLEMENT_CLEARANCE, packs_post_terrain_villages, uses_shaped_water,
    village_terrain_allows,
};
use crate::{MapType, ResourceType, TerrainType};

use super::params::{IPF_SWEEPS, RESOURCE_INNER_OUTER_RATIO};
use super::{Ctx, Evidence, Fidelity, MapBelief, Site};

struct Constraint {
    source: Evidence,
    support: Vec<(usize, f32)>,
}

impl MapBelief {
    pub(super) fn solve_villages(&mut self, ctx: &Ctx) {
        let obs = ctx.observation;
        let width = self.size;
        let count = self.village.len();
        let radius = obs.profile.settlement_spacing(false) - 1;
        let capital_radius = obs.profile.settlement_spacing(true) - 1;
        let prior = obs.profile.village_base_rate(width);
        let legacy = ctx.fidelity == Fidelity::LegacyBugs;
        let mut known = Vec::new();
        let mut exclusions = vec![None; count];

        for index in 0..count {
            if let Some(tile) = obs.tiles[index] {
                match tile.site {
                    Site::Village => {
                        self.village[index] = 1.0;
                        self.why[index] = Some(Evidence::Sighted);
                        known.push((index as i32, false));
                    }
                    Site::City { capital } => {
                        self.why[index] = Some(Evidence::Sighted);
                        known.push((index as i32, capital));
                    }
                    _ => {}
                }
            } else if self.p_enemy_city(index as i32) == 1.0 {
                known.push((index as i32, self.p_capital(index as i32) == 1.0));
            }
        }
        for &(site, is_capital) in &known {
            let radius = if is_capital { capital_radius } else { radius };
            for index in get_square_indices(site, radius, width) {
                exclusions[index as usize] = Some(Evidence::Spacing(site));
            }
        }
        for &ruin in &obs.history.ruins {
            for index in get_square_indices(ruin, RUIN_SETTLEMENT_CLEARANCE, width) {
                exclusions[index as usize] = Some(Evidence::Ruin(ruin));
            }
        }

        let mut legal = vec![false; count];
        let mut capacity = vec![0.0f32; count];
        let pre_terrain_villages = matches!(
            obs.map_type,
            MapType::Lakes | MapType::Archipelago | MapType::WaterWorld
        );
        for index in 0..count {
            let index_i32 = index as i32;
            let (x, y) = (index_i32 % width, index_i32 / width);
            let inside_water_map_edge =
                pre_terrain_villages && (1..width - 1).contains(&x) && (1..width - 1).contains(&y);
            if !inside_water_map_edge
                && !obs.profile.village_edge_allows(index_i32, width)
                && (legacy
                    || !crate::mapgen::offshore_site(
                        obs.map_type,
                        width,
                        obs.player_count,
                        obs.symmetric == Some(true),
                        x,
                        y,
                    ))
            {
                continue;
            }
            if legacy
                && crate::functions::get_plus_sign_indices(index as i32, width)
                    .into_iter()
                    .any(|site| {
                        obs.tile(site)
                            .is_some_and(|tile| tile.terrain == TerrainType::Ocean)
                    })
            {
                continue;
            }
            if let Some(tile) = obs.tiles[index] {
                legal[index] = if legacy {
                    !matches!(tile.terrain, TerrainType::Water | TerrainType::Ocean)
                } else {
                    village_terrain_allows(tile.terrain)
                };
            } else if let Some(evidence) = exclusions[index] {
                if self.why[index].is_none() {
                    self.why[index] = Some(evidence);
                }
            } else {
                capacity[index] = 1.0 - self.enemy_city[index];
                let land = ctx.p_land();
                let mountain = if legacy {
                    0.0
                } else {
                    ctx.mountain_rate(self.affinity[index])
                };
                self.village[index] = prior * land * (1.0 - mountain) * capacity[index];
                legal[index] = self.village[index] > 0.0;
            }
        }

        let shape_water =
            uses_shaped_water(obs.map_type, obs.player_count, obs.symmetric == Some(true));
        let packing_applies = packs_post_terrain_villages(obs.map_type, shape_water);
        let mut constraints = Vec::new();
        for (index, tile) in obs.tiles.iter().enumerate() {
            let Some(tile) = tile else { continue };
            if !matches!(tile.site, Site::Empty | Site::Ruin) {
                continue;
            }
            let site = index as i32;
            let known_within = |r| {
                known.iter().any(|&(other, capital)| {
                    get_chebyshev_distance(site, other, width)
                        <= if capital && r == radius {
                            capital_radius
                        } else {
                            r
                        }
                })
            };
            let resource = obs
                .history
                .resources
                .get(&site)
                .copied()
                .filter(|resource| {
                    matches!(
                        resource,
                        ResourceType::Fruit
                            | ResourceType::Crop
                            | ResourceType::Metal
                            | ResourceType::Game
                            | ResourceType::Spores
                    )
                });
            let resource_radius = if legacy { 1 } else { 2 };
            let resource = resource.filter(|_| {
                !known_within(resource_radius)
                    && get_square_indices(site, 1, width)
                        .iter()
                        .any(|&tile| self.village[tile as usize] > 0.0 && obs.tile(tile).is_none())
            });
            let c1 = packing_applies
                && obs.profile.village_edge_allows(site, width)
                && legal[index]
                && !known_within(radius);
            if !c1 && resource.is_none() {
                continue;
            }
            let range = if resource.is_some() { 2 } else { radius };
            if get_square_indices(site, capital_radius.max(range), width)
                .into_iter()
                .any(|possible| {
                    let i = possible as usize;
                    obs.tiles[i].is_none()
                        && (self.capital[i] > 0.0
                            || (get_chebyshev_distance(site, possible, width) <= range
                                && self.enemy_city[i] > self.capital[i]))
                })
            {
                continue;
            }
            let support: Vec<_> = get_square_indices(site, range, width)
                .into_iter()
                .filter(|&candidate| {
                    self.village[candidate as usize] > 0.0 && obs.tile(candidate).is_none()
                })
                .map(|candidate| {
                    let weight = if resource.is_some()
                        && get_chebyshev_distance(site, candidate, width) <= 1
                    {
                        RESOURCE_INNER_OUTER_RATIO
                    } else {
                        1.0
                    };
                    (candidate as usize, weight)
                })
                .collect();
            if !support.is_empty() {
                constraints.push(Constraint {
                    source: if resource.is_some() {
                        Evidence::ResourceZone(site)
                    } else {
                        Evidence::Packing(site)
                    },
                    support,
                });
            }
        }

        // A singleton with full capacity occupies its tile and excludes its neighbors.
        loop {
            let mut changed = false;
            for constraint in &mut constraints {
                constraint.support.retain(|&(i, _)| capacity[i] > 0.0);
                let &[(index, _)] = constraint.support.as_slice() else {
                    continue;
                };
                if capacity[index] != 1.0 || self.village[index] == 1.0 {
                    continue;
                }
                self.village[index] = 1.0;
                self.why[index] = Some(constraint.source);
                for site in get_square_indices(index as i32, radius, width) {
                    let site = site as usize;
                    if site != index && obs.tiles[site].is_none() {
                        capacity[site] = 0.0;
                        self.village[site] = 0.0;
                        self.why[site] = Some(Evidence::Spacing(index as i32));
                    }
                }
                changed = true;
            }
            if !changed {
                break;
            }
        }

        for _ in 0..IPF_SWEEPS {
            for constraint in &constraints {
                let held: f32 = constraint
                    .support
                    .iter()
                    .map(|&(i, _)| self.village[i])
                    .sum();
                if held >= 1.0 {
                    continue;
                }
                let room: f32 = constraint
                    .support
                    .iter()
                    .map(|&(i, weight)| weight * (capacity[i] - self.village[i]))
                    .sum();
                if room <= 1e-9 {
                    continue;
                }
                for &(i, weight) in &constraint.support {
                    let delta = (1.0 - held) * weight * (capacity[i] - self.village[i]) / room;
                    self.village[i] = (self.village[i] + delta).min(capacity[i]);
                    if self.village[i] > prior && self.why[i].is_none() {
                        self.why[i] = Some(constraint.source);
                    }
                }
            }
        }
    }
}
