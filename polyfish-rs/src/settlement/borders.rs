use crate::MapType;
use crate::functions::{get_chebyshev_distance, get_square_indices};

use super::{BORDER_DIRECTIONS, Ctx, Evidence, MapBelief, Observation, Site};

const INITIAL_RADIUS: i32 = 1;
const EXPANDED_RADIUS: i32 = 2;

impl MapBelief {
    pub(super) fn solve_borders(&mut self, ctx: &Ctx) {
        let observation = ctx.observation;
        let width = self.size;
        for (index, tile) in observation.tiles.iter().enumerate() {
            let Some(tile) = tile else { continue };
            if matches!(tile.site, Site::City { .. }) {
                if tile.owner == self.observer {
                    self.own_city[index] = true;
                    self.capital[index] = 0.0;
                } else if tile.owner > 0 {
                    self.enemy_city[index] = 1.0;
                }
            }
        }
        if !ctx.has_opponent
            || observation.player_count != 2
            || observation.map_type != MapType::Drylands
            || ctx.fidelity == super::Fidelity::LegacyBugs
        {
            self.include_capital();
            return;
        }

        let ruins = |center| {
            observation.history.ruins.iter().any(|&ruin| {
                get_chebyshev_distance(ruin, center, width)
                    <= crate::mapgen::RUIN_SETTLEMENT_CLEARANCE
            })
        };
        let mut known: Vec<_> = observation
            .tiles
            .iter()
            .enumerate()
            .filter_map(|(index, tile)| match tile.map(|tile| tile.site) {
                Some(Site::City { capital }) => Some((index as i32, capital)),
                Some(Site::Village) => Some((index as i32, false)),
                _ => None,
            })
            .collect();
        if let Some(capital) = self.capital_confirmed
            && observation.tile(capital).is_none()
        {
            known.push((capital, true));
        }
        if self.capital_confirmed.is_none() {
            for index in 0..self.capital.len() {
                if self.capital[index] > 0.0 {
                    let center = index as i32;
                    if ruins(center)
                        || get_square_indices(center, INITIAL_RADIUS, width)
                            .iter()
                            .any(|site| observation.history.neutral.contains(site))
                        || known.iter().any(|&(site, _)| {
                            get_chebyshev_distance(center, site, width)
                                < observation.profile.settlement_spacing(true)
                        })
                    {
                        self.capital[index] = 0.0;
                    }
                }
            }
        }

        let mut weights = vec![0.0f32; self.capital.len()];
        let mut forced = Vec::new();
        for (index, tile) in observation.tiles.iter().enumerate() {
            let Some(tile) = tile else { continue };
            if tile.owner != self.opponent
                || tile.ruling_city.is_some()
                || matches!(tile.site, Site::City { .. })
            {
                continue;
            }

            let index = index as i32;
            let mut options = Vec::new();
            for center in get_square_indices(index, EXPANDED_RADIUS, width) {
                let i = center as usize;
                if let Some(visible) = observation.tile(center) {
                    if !tile.ruling_city_hidden
                        && visible.owner == self.opponent
                        && matches!(visible.site, Site::City { .. })
                    {
                        let normal = footprint_weight(observation, center, index, INITIAL_RADIUS);
                        let expanded =
                            footprint_weight(observation, center, index, EXPANDED_RADIUS);
                        let weight = normal.max(expanded);
                        if weight > 0.0 {
                            options.push((center, weight, true));
                        }
                    }
                    continue;
                }
                let city_site = observation.profile.village_edge_allows(center, width)
                    && !known.iter().any(|&(site, capital)| {
                        observation
                            .profile
                            .blocks_village(center, site, width, capital)
                    });
                if (!city_site && self.capital[i] == 0.0) || ruins(center) {
                    continue;
                }
                let normal = footprint_weight(observation, center, index, INITIAL_RADIUS);
                let expanded = footprint_weight(observation, center, index, EXPANDED_RADIUS);
                let weight = normal.max(expanded);
                if weight > 0.0 {
                    options.push((center, weight, false));
                }
            }

            let total: f32 = options.iter().map(|&(_, weight, _)| weight).sum();
            for &(center, weight, visible) in &options {
                if !visible {
                    let i = center as usize;
                    weights[i] += weight;
                    let share = weight / total;
                    self.enemy_city[i] = self.enemy_city[i].max(share * 0.9);
                    if self.why[i].is_none() {
                        self.why[i] = Some(Evidence::Border(index));
                    }
                }
            }
            if let &[(center, _, false)] = options.as_slice()
                && tile.border.edges != 0
            {
                forced.push((center, index));
            }
        }
        // Different clues may come from different cities. Commit only compatible forced sites.
        let consistent = forced.iter().all(|&(center, _)| {
            forced.iter().all(|&(other, _)| {
                center == other
                    || get_chebyshev_distance(center, other, width)
                        >= observation.profile.settlement_spacing(false)
            })
        });
        if consistent {
            for &(center, evidence) in &forced {
                self.enemy_city[center as usize] = 1.0;
                self.why[center as usize] = Some(Evidence::Border(evidence));
            }
            for &(center, _) in &forced {
                let capital_radius = observation.profile.settlement_spacing(true) - 1;
                let village_radius = observation.profile.settlement_spacing(false) - 1;
                for other in get_square_indices(center, capital_radius, width) {
                    if other == center
                        || self.capital_confirmed == Some(other)
                        || observation.tile(other).is_some()
                    {
                        continue;
                    }
                    self.capital[other as usize] = 0.0;
                    if get_chebyshev_distance(center, other, width) <= village_radius {
                        self.enemy_city[other as usize] = 0.0;
                        self.why[other as usize] = Some(Evidence::Spacing(center));
                    }
                }
            }
        }
        if self.capital_confirmed.is_none() {
            let evidence_total: f32 = weights.iter().sum();
            for (prior, weight) in self.capital.iter_mut().zip(weights) {
                if evidence_total > 0.0 {
                    *prior *= 1.0 + 16.0 * weight;
                }
            }
            let total: f32 = self.capital.iter().sum();
            if total > 0.0 {
                self.capital.iter_mut().for_each(|p| *p /= total);
            }
        }
        self.include_capital();
    }

    fn include_capital(&mut self) {
        for (city, &capital) in self.enemy_city.iter_mut().zip(&self.capital) {
            *city = city.max(capital);
        }
    }
}

pub(super) fn footprint_weight(
    observation: &Observation,
    center: i32,
    index: i32,
    radius: i32,
) -> f32 {
    let width = observation.width;
    if get_chebyshev_distance(center, index, width) > radius {
        return 0.0;
    }
    let Some(tile) = observation.tile(index) else {
        return 0.0;
    };
    if get_square_indices(center, radius, width)
        .iter()
        .any(|&site| {
            observation
                .tile(site)
                .is_some_and(|tile| tile.owner == 0 && tile.site != Site::Village)
        })
    {
        return 0.0;
    }

    let mut weight = 1.0;
    for (direction, (dx, dy)) in BORDER_DIRECTIONS.into_iter().enumerate() {
        let bit = 1 << direction;
        if tile.border.known & bit == 0 {
            continue;
        }
        let x = index % width + dx;
        let y = index / width + dy;
        let ends_here = !(0..width).contains(&x)
            || !(0..width).contains(&y)
            || get_chebyshev_distance(center, y * width + x, width) > radius
            || observation
                .tile(y * width + x)
                .is_some_and(|other| other.owner != tile.owner);
        match (tile.border.edges & bit != 0, ends_here) {
            (true, true) => weight *= 4.0,
            // A hidden competing city can clip the footprint.
            (true, false) => weight *= 0.06,
            // Another city of the same tribe can cover this side.
            (false, true) => weight *= 0.45,
            _ => {}
        }
    }
    weight
}
