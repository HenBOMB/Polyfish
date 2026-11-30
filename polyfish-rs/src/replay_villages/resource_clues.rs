use super::{Estimate, Knowledge};
use polyfish::{
    PlayerId, ResourceType, TribeType,
    functions::{get_chebyshev_distance, get_square_indices},
    mapgen::get_resource_prob,
    states::GameState,
};

const LIKELIHOOD_FLOOR: f32 = 0.01;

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
    // The radius-two pass retries radius-one tiles that stayed empty.
    inner + (1.0 - inner - competition).max(0.0) * outer
}

pub(super) fn apply_resource_clues(board: &GameState, observer: PlayerId, tiles: &mut [Estimate]) {
    let width = board.settings.size;
    let visible_climates: Vec<_> = board
        .tiles
        .iter()
        .filter_map(|(&index, tile)| {
            (tile.explorers.contains(&observer) && tile.climate != TribeType::Nature)
                .then_some((index, tile.climate))
        })
        .collect();
    let fallback = board
        .tribes
        .get(&observer)
        .map_or(TribeType::Nature, |tribe| tribe.tribe_type);
    let climates: Vec<_> = tiles
        .iter()
        .enumerate()
        .map(|(index, tile)| {
            if tile.knowledge != Knowledge::Fog {
                if let Some(tile) = board
                    .tiles
                    .get(&(index as i32))
                    .filter(|tile| tile.climate != TribeType::Nature)
                {
                    return tile.climate;
                }
            }
            visible_climates
                .iter()
                .min_by_key(|&&(known, _)| get_chebyshev_distance(index as i32, known, width))
                .map_or(fallback, |&(_, climate)| climate)
        })
        .collect();
    let mut log_boosts = vec![0.0f32; tiles.len()];
    for (&index, resource) in &board.resources {
        let Some(key) = resource
            .as_ref()
            .and_then(|r| resource_key(r.resource_type))
        else {
            continue;
        };
        if tiles[index as usize].knowledge != Knowledge::Explored {
            continue;
        }
        if get_square_indices(index, 1, width).iter().any(|&neighbor| {
            matches!(
                tiles[neighbor as usize].knowledge,
                Knowledge::City | Knowledge::Village
            )
        }) {
            continue;
        }
        let mut sources = Vec::new();
        let mut no_spawn = 1.0f32;
        let mut has_adjacent_candidate = false;
        for tile in get_square_indices(index, 2, width) {
            let estimate = &tiles[tile as usize];
            let presence = match estimate.knowledge {
                Knowledge::City | Knowledge::Village => 1.0,
                Knowledge::Fog => estimate.probability.unwrap_or_default(),
                _ => continue,
            };
            let distance = get_chebyshev_distance(index, tile, width);
            let chance = spawn_rate(key, climates[tile as usize], distance);
            no_spawn *= 1.0 - presence * chance;
            if estimate.knowledge == Knowledge::Fog
                && presence > 0.0
                && presence < 1.0
                && chance > 0.0
            {
                sources.push((tile as usize, presence, chance));
                has_adjacent_candidate |= distance == 1;
            }
        }
        if !has_adjacent_candidate {
            continue;
        }
        for (tile, presence, chance) in sources {
            // Compare this candidate against known and other plausible sources.
            let no_spawn_elsewhere = no_spawn / (1.0 - presence * chance);
            let without = (1.0 - no_spawn_elsewhere).max(LIKELIHOOD_FLOOR);
            let with = 1.0 - no_spawn_elsewhere * (1.0 - chance);
            let boost = (with / without).max(1.0);
            log_boosts[tile] += boost.ln();
        }
    }
    for (tile, log_boost) in tiles.iter_mut().zip(log_boosts) {
        if log_boost > 0.0 {
            let p = tile.probability.unwrap();
            tile.probability = Some(p / (p + (1.0 - p) * (-log_boost).exp()));
        }
    }
}
