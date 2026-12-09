use crate::functions::{get_chebyshev_distance, get_square_indices};
use crate::mapgen::get_resource_prob;
use crate::{ResourceType, TribeType};

use super::{Ctx, Evidence, MapBelief, Site};

fn resource_key(resource: ResourceType) -> Option<&'static str> {
    match resource {
        ResourceType::Fruit => Some("fruit"),
        ResourceType::Crop => Some("crop"),
        ResourceType::Game => Some("game"),
        ResourceType::Metal => Some("metal"),
        ResourceType::Spores => Some("spores"),
        _ => None,
    }
}

fn spawn_rate(key: &str, tribe: TribeType, distance: i32) -> f32 {
    let crop = if tribe == TribeType::Cymanti {
        "spores"
    } else {
        "crop"
    };
    if matches!(key, "crop" | "spores") && key != crop {
        return 0.0;
    }
    let outer = get_resource_prob(key, tribe, false);
    if distance > 1 {
        return outer;
    }
    let inner = get_resource_prob(key, tribe, true);
    let competition = match key {
        "fruit" => get_resource_prob(crop, tribe, true),
        "crop" | "spores" => get_resource_prob("fruit", tribe, true),
        _ => 0.0,
    };
    inner + (1.0 - inner - competition).max(0.0) * outer
}

impl MapBelief {
    pub(super) fn apply_resource_likelihood(&mut self, ctx: &Ctx) {
        let obs = ctx.observation;
        for (&index, &resource) in &obs.history.resources {
            let Some(key) = resource_key(resource) else {
                continue;
            };
            if !obs.tile(index).is_some_and(|tile| tile.site == Site::Empty) {
                continue;
            }
            let adjacent = get_square_indices(index, 1, self.size);
            if adjacent.iter().any(|&site| self.p_settlement(site) == 1.0)
                || !adjacent.iter().any(|&site| self.p_village(site) > 0.0)
            {
                continue;
            }

            let mut no_source = 1.0;
            let mut candidates = Vec::new();
            for site in get_square_indices(index, 2, self.size) {
                let presence = self.p_settlement(site);
                if presence == 0.0 {
                    continue;
                }
                let distance = get_chebyshev_distance(index, site, self.size);
                let affinity = self.p_opponent_affinity(site);
                let chance = spawn_rate(key, obs.own_tribe, distance) * (1.0 - affinity)
                    + spawn_rate(key, obs.opponent_tribe, distance) * affinity;
                no_source *= 1.0 - presence * chance;
                if self.p_village(site) > 0.0 && presence < 1.0 && chance > 0.0 {
                    candidates.push((site as usize, presence, chance));
                }
            }
            for (site, presence, chance) in candidates {
                let without_source = no_source / (1.0 - presence * chance);
                let without = (1.0 - without_source).max(0.01);
                let with = 1.0 - without_source * (1.0 - chance);
                let likelihood = (with / without).max(1.0);
                let capacity = 1.0 - self.enemy_city[site];
                let prior = self.village[site];
                self.village[site] =
                    capacity * prior * likelihood / (capacity + prior * (likelihood - 1.0));
                if self.village[site] > prior && self.why[site].is_none() {
                    self.why[site] = Some(Evidence::ResourceZone(index));
                }
            }
        }
    }
}
