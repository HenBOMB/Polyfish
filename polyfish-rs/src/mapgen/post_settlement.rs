use super::{
    GenTile, RUIN_SETTLEMENT_CLEARANCE, fairness, late_features, primary_resource,
    settlement_resources, trim_resources,
};
use crate::dotnet_rng::DotNetRandom;
use crate::functions::get_square_indices as get_square;
use crate::types::{MapSize, MapType, TerrainType, TribeType};

pub(super) fn run(
    map: &mut [GenTile],
    village_map: &[i32],
    capital_cells: &[i32],
    is_land: &[bool],
    tile_count: i32,
    size: i32,
    map_size: MapSize,
    map_type: MapType,
    version: i32,
    shape_water: bool,
    mut rng: DotNetRandom,
) -> DotNetRandom {
    settlement_resources::visit_all(map, village_map, tile_count, size, &mut rng);
    let draw = |mut state: DotNetRandom, len| {
        let pick = state.next_index(len);
        (state, pick)
    };
    let rng = apply_fairness(map, capital_cells, size, rng, &draw);
    let mut rng = trim_all(map, capital_cells, size, rng, &draw);
    place_features(
        map,
        village_map,
        is_land,
        tile_count,
        size,
        map_size,
        map_type,
        version,
        shape_water,
        &mut rng,
    );
    rng
}

fn place_features(
    map: &mut [GenTile],
    village_map: &[i32],
    is_land: &[bool],
    tile_count: i32,
    size: i32,
    map_size: MapSize,
    map_type: MapType,
    version: i32,
    shape_water: bool,
    rng: &mut DotNetRandom,
) {
    // Ruins & Starfish
    let ruin_count = match map_size {
        MapSize::Tiny => 4,
        MapSize::Small => 5,
        MapSize::Normal => 7,
        MapSize::Large => 9,
        MapSize::Huge => 11,
        MapSize::Massive => 23,
    };
    // On non-Drylands maps, a maximum of one third of these ruins are allowed to spawn on water.
    let max_water_ruins = if map_type != MapType::Drylands {
        ruin_count / 3
    } else {
        0
    };
    late_features::place(
        map,
        village_map,
        late_features::Settings {
            width: size,
            version: version,
            tile_count,
            ruin_count,
            max_water_ruins,
        },
        &|| {
            if shape_water {
                is_land.iter().filter(|&&land| !land).count() as i32 / 25
            } else {
                tile_count / 25
            }
        },
        &mut |count| rng.next_range(0, count),
        &|map, settlements, index| {
            get_square(index, RUIN_SETTLEMENT_CLEARANCE, size)
                .into_iter()
                .all(|n| {
                    map[n as usize].above.as_deref() != Some("ruin") && settlements[n as usize] <= 0
                })
        },
        &|map, idx| {
            get_square(idx, 1, size).iter().all(|&n| {
                let above = map[n as usize].above.as_deref();
                above != Some("starfish")
                    && above != Some("lighthouse")
                    && above != Some("capital")
                    && above != Some("village")
            })
        },
        &|| "ruin".to_string(),
        &|| "starfish".to_string(),
        &|| "lighthouse".to_string(),
    );
}

fn tag_score(tag: &str) -> i32 {
    match tag {
        "fruit" | "game" | "crop" | "fish" | "spores" => 2,
        "metal" => 3,
        _ => 0,
    }
}

fn score_capital(map: &[GenTile], center: i32, width: i32) -> i32 {
    let sites = get_square(center, 2, width);
    let mut slot = 0;
    let mut score = 0;
    while slot < sites.len() {
        let tile = &map[sites[slot] as usize];
        if let Some(tag) = &tile.above {
            score += tag_score(tag.as_str());
        }
        if tile.terrain_type == TerrainType::Forest {
            score += 1;
        }
        slot += 1;
    }
    score
}

fn fairness_fallback(tribe: TribeType) -> (&'static str, TerrainType) {
    match tribe {
        TribeType::Bardur | TribeType::Elyrion | TribeType::Hoodrick => {
            ("game", TerrainType::Forest)
        }
        TribeType::Zebasi => ("crop", TerrainType::Field),
        TribeType::Kickoo | TribeType::Aquarion => ("fish", TerrainType::Water),
        TribeType::Cymanti => ("spores", TerrainType::Field),
        _ => ("fruit", TerrainType::Field),
    }
}

fn apply_fairness<S>(
    map: &mut [GenTile],
    capital_cells: &[i32],
    width: i32,
    mut state: S,
    draw: &impl Fn(S, usize) -> (S, usize),
) -> S {
    if capital_cells.len() <= 1 {
        return state;
    }
    let mut scores = Vec::new();
    let mut slot = 0;
    while slot < capital_cells.len() {
        let center = capital_cells[slot];
        scores.push((center, score_capital(map, center, width)));
        slot += 1;
    }
    let mut max_score = scores[0].1;
    slot = 1;
    while slot < scores.len() {
        let score = scores[slot].1;
        if score > max_score {
            max_score = score;
        }
        slot += 1;
    }
    slot = 0;
    while slot < scores.len() {
        let (center, score) = scores[slot];
        if score + 4 < max_score {
            let tribe = map[center as usize]
                .tribe_affinity
                .unwrap_or(TribeType::Imperius);
            let (tag, terrain) = fairness_fallback(tribe);
            state = fairness::inject(
                map,
                center,
                width,
                score,
                max_score,
                terrain,
                state,
                draw,
                &|| String::from(tag),
            );
        }
        slot += 1;
    }
    state
}

fn matches_primary(tag: &Option<String>, primary: &str) -> bool {
    match tag {
        Some(value) => value.as_str() == primary,
        None => false,
    }
}

fn trim_all<S>(
    map: &mut [GenTile],
    capital_cells: &[i32],
    width: i32,
    mut state: S,
    draw: &impl Fn(S, usize) -> (S, usize),
) -> S {
    let mut slot = 0;
    while slot < capital_cells.len() {
        let center = capital_cells[slot];
        let tribe = map[center as usize]
            .tribe_affinity
            .unwrap_or(TribeType::Imperius);
        let resource = primary_resource(tribe);
        state = trim_resources::trim_primary(
            map,
            center,
            width,
            &|tag| matches_primary(tag, resource),
            state,
            draw,
        );
        slot += 1;
    }
    state
}
