//! Constructive map generation.

use crate::functions::idx_to_coords as get_coords;
use crate::states::GameState;
use crate::types::{MapSize, MapType, ResourceType, TribeType};

mod board;
mod capital_geometry;
mod final_structure_frame;
mod placement;
mod players;
mod quadrants;
mod quota;
mod resource_probability;
mod start_board;
mod v2;

pub use placement::{MapgenProfile, village_terrain_allows};
pub(crate) use v2::offshore_site;
use quadrants::quadrants_per_side;

fn tribe_to_climate(tribe: TribeType) -> TribeType {
    match tribe {
        TribeType::AiMo => TribeType::AiMo,
        TribeType::Aquarion => TribeType::Aquarion,
        TribeType::Bardur => TribeType::Bardur,
        TribeType::Elyrion => TribeType::Elyrion,
        TribeType::Hoodrick => TribeType::Hoodrick,
        TribeType::Imperius => TribeType::Imperius,
        TribeType::Kickoo => TribeType::Kickoo,
        TribeType::Luxidoor => TribeType::Luxidoor,
        TribeType::Oumaji => TribeType::Oumaji,
        TribeType::Quetzali => TribeType::Quetzali,
        TribeType::Vengir => TribeType::Vengir,
        TribeType::XinXi => TribeType::XinXi,
        TribeType::Yadakk => TribeType::Yadakk,
        TribeType::Zebasi => TribeType::Zebasi,
        TribeType::Polaris => TribeType::Polaris,
        TribeType::Cymanti => TribeType::Cymanti,
        _ => TribeType::Nature,
    }
}

#[derive(Debug, Clone)]
pub struct MapGenSettings {
    pub size: MapSize,
    pub map_type: MapType,
    pub tribes: Vec<TribeType>,
    pub seed: i64,
    pub version: i32,
    pub symmetric: bool,
}

impl Default for MapGenSettings {
    fn default() -> Self {
        Self {
            size: MapSize::Normal,
            map_type: MapType::Continents,
            tribes: vec![TribeType::Imperius, TribeType::Bardur],
            seed: 0,
            version: 115,
            symmetric: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BiomeRates {
    pub mountain: f32,
    pub forest: f32,
    pub field: f32,
}

pub fn get_tribe_biome_rates(tribe: TribeType) -> BiomeRates {
    let mut rates = BiomeRates {
        mountain: 0.14,
        forest: 0.38,
        field: 0.48,
    };

    let m_mult = match tribe {
        TribeType::XinXi | TribeType::AiMo => 1.5,
        TribeType::Oumaji
        | TribeType::Kickoo
        | TribeType::Zebasi
        | TribeType::Hoodrick
        | TribeType::Yadakk
        | TribeType::Elyrion => 0.5,
        TribeType::Cymanti => 1.2,
        _ => 1.0,
    };

    if m_mult != 1.0 {
        let old_m = rates.mountain;
        rates.mountain *= m_mult;
        let diff = rates.mountain - old_m;
        let non_m_total = rates.forest + rates.field;
        if non_m_total > 0.0 {
            rates.forest -= diff * (rates.forest / non_m_total);
            rates.field -= diff * (rates.field / non_m_total);
        }
    }

    let f_mult = match tribe {
        TribeType::Hoodrick => 1.5,
        TribeType::Bardur => 0.8,
        TribeType::Oumaji => 0.2,
        TribeType::Zebasi | TribeType::Yadakk | TribeType::Aquarion => 0.5,
        _ => 1.0,
    };

    if f_mult != 1.0 {
        let old_f = rates.forest;
        rates.forest *= f_mult;
        let diff = rates.forest - old_f;
        rates.field -= diff;
    }

    rates.mountain = rates.mountain.clamp(0.0, 1.0);
    rates.forest = rates.forest.clamp(0.0, 1.0);
    rates.field = rates.field.clamp(0.0, 1.0);

    rates
}

pub fn get_resource_prob(key: &str, tribe: TribeType, inner: bool) -> f32 {
    let resource = match key {
        "fruit" => ResourceType::Fruit,
        "crop" => ResourceType::Crop,
        "spores" => ResourceType::Spores,
        "game" => ResourceType::Game,
        "metal" => ResourceType::Metal,
        "fish" => ResourceType::Fish,
        _ => ResourceType::None,
    };
    resource_probability::chance(resource, tribe, inner)
}

const PRIMARY_RESOURCE_CAP: usize = 3;
pub const RUIN_SETTLEMENT_CLEARANCE: i32 = 1;

pub(crate) fn uses_capital_quadrants(map_type: MapType) -> bool {
    matches!(
        map_type,
        MapType::Drylands | MapType::Lakes | MapType::Archipelago | MapType::WaterWorld
    )
}

pub(crate) fn uses_shaped_water(map_type: MapType, player_count: usize, symmetric: bool) -> bool {
    player_count == 2
        && !symmetric
        && matches!(
            map_type,
            MapType::Lakes | MapType::Continents | MapType::Pangea | MapType::Archipelago | MapType::WaterWorld
        )
}

pub(crate) fn packs_post_terrain_villages(map_type: MapType, shape_water: bool) -> bool {
    uses_capital_quadrants(map_type) && (!shape_water || map_type == MapType::Lakes)
}

fn capital_axis_range(quadrant: i32, quad_size: i32, size: i32) -> std::ops::Range<i32> {
    let start = capital_geometry::capital_axis_start(quadrant, quad_size, size);
    let end = capital_geometry::capital_axis_end(quadrant, quad_size, size, start);
    start..end
}

fn capital_axis_for_coordinate(
    coordinate: i32,
    quads_per_side: i32,
    quad_size: i32,
    size: i32,
) -> Option<i32> {
    let mut quadrant = 0;
    while quadrant < quads_per_side {
        let range = capital_axis_range(quadrant, quad_size, size);
        if range.start <= coordinate && coordinate < range.end {
            return Some(quadrant);
        }
        quadrant += 1;
    }
    None
}

/// The quadrant that could place a capital on this tile, if any.
pub fn capital_spawn_quadrant(index: i32, size: i32, player_count: usize) -> Option<i32> {
    let quads_per_side = quadrants_per_side(player_count);
    let quad_size = size / quads_per_side;
    let (x, y) = get_coords(index, size);
    let Some(qy) = capital_axis_for_coordinate(y, quads_per_side, quad_size, size) else {
        return None;
    };
    let Some(qx) = capital_axis_for_coordinate(x, quads_per_side, quad_size, size) else {
        return None;
    };
    Some(qy * quads_per_side + qx)
}

/// The main generation function
pub fn generate(settings: MapGenSettings) -> GameState {
    if let Err(error) = validate_player_count(&settings) {
        panic!("{error}");
    }
    accepted(&settings, MapgenProfile::Legacy)
}

pub fn generate_for_simulator(settings: MapGenSettings) -> GameState {
    if let Err(error) = validate_player_count(&settings) {
        panic!("{error}");
    }
    let profile = MapgenProfile::DenseDrylands;
    if profile.supports(
        settings.size.get_size(),
        settings.map_type,
        settings.tribes.len(),
        settings.symmetric,
    ) {
        accepted(&settings, profile)
    } else {
        generate(settings)
    }
}

pub fn generate_with_profile(
    settings: MapGenSettings,
    profile: MapgenProfile,
) -> Result<GameState, &'static str> {
    validate_player_count(&settings)?;
    if !profile.supports(
        settings.size.get_size(),
        settings.map_type,
        settings.tribes.len(),
        settings.symmetric,
    ) {
        return Err("Village placement profiles require asymmetric Drylands 1v1");
    }
    Ok(accepted(&settings, profile))
}

fn validate_player_count(settings: &MapGenSettings) -> Result<(), &'static str> {
    if settings.tribes.len() > 6 {
        return Err("Maps support at most 6 players");
    }
    Ok(())
}

fn accepted(settings: &MapGenSettings, profile: MapgenProfile) -> GameState {
    match v2::generate(settings, profile) {
        Some(state) => state,
        None => unreachable!("validated generation settings"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::states::PlayerId;
    use std::collections::HashSet;
    use crate::types::{MapSize, MapType, StructureType};

    /// Exactly the map self_play generates, so the seat-fairness invariant
    /// below is measured on the training distribution.
    fn selfplay_map(seed: i64, symmetric: bool) -> crate::game::Game {
        let mut game = crate::game::Game::new();
        game.state = generate(MapGenSettings {
            size: MapSize::Tiny,
            map_type: MapType::Drylands,
            tribes: vec![TribeType::Imperius, TribeType::Imperius],
            seed,
            symmetric,
            ..Default::default()
        });
        game.post_load();
        game
    }

    /// (land tiles, resource tiles, neutral villages) within `range` of the
    /// seat's capital.
    fn seat_start_quality(
        game: &crate::game::Game,
        id: PlayerId,
        range: i32,
    ) -> (usize, usize, usize) {
        let cap = game.state.tribes[&id].cities[0].idx;
        let near = crate::functions::get_adjacent_indices(&game.state, cap, range);
        let land = near
            .iter()
            .filter(|i| {
                game.state.tiles.get(*i).map_or(false, |t| {
                    t.terrain_type != crate::types::TerrainType::Water
                        && t.terrain_type != crate::types::TerrainType::Ocean
                })
            })
            .count();
        let resources = near
            .iter()
            .filter(|i| game.state.resources.get(*i).map_or(false, |r| r.is_some()))
            .count();
        let villages = near
            .iter()
            .filter(|i| {
                game.state.structures.get(*i).map_or(false, |st| {
                    st.as_ref().map(|st| st.structure_type) == Some(StructureType::Village)
                }) && game.state.tiles.get(*i).map_or(false, |t| t.owner == 0)
            })
            .count();
        (land, resources, villages)
    }

    /// `symmetric: true` must make the two seats interchangeable. Training
    /// relies on this: an uncompensated seat advantage puts a seat term in
    /// every value label, which the network can only fit as noise.
    #[test]
    fn symmetric_maps_give_both_seats_the_same_start() {
        for seed in 0..120 {
            let game = selfplay_map(seed, true);
            for range in [1, 2, 3] {
                assert_eq!(
                    seat_start_quality(&game, 1, range),
                    seat_start_quality(&game, 2, range),
                    "seed {seed} range {range}: symmetric map has unequal seats"
                );
            }
        }
    }

    /// The measurement behind that invariant: asymmetric Tiny/Drylands maroons
    /// seat 2. Diagnostic, not an assertion — run with --ignored --nocapture.
    #[test]
    #[ignore]
    fn report_drylands_seat_imbalance() {
        for symmetric in [false, true] {
            let n = 500i64;
            let (mut l1, mut l2, mut r1, mut r2, mut v1, mut v2) = (0, 0, 0, 0, 0, 0);
            let (mut iso1, mut iso2, mut differ) = (0, 0, 0);
            for seed in 0..n {
                let game = selfplay_map(seed, symmetric);
                let a = seat_start_quality(&game, 1, 2);
                let b = seat_start_quality(&game, 2, 2);
                l1 += a.0;
                r1 += a.1;
                v1 += a.2;
                l2 += b.0;
                r2 += b.1;
                v2 += b.2;
                if a != b {
                    differ += 1;
                }
                if seat_start_quality(&game, 1, 1).0 <= 2 {
                    iso1 += 1;
                }
                if seat_start_quality(&game, 2, 1).0 <= 2 {
                    iso2 += 1;
                }
            }
            let d = n as f64;
            println!(
                "symmetric={symmetric} over {n} Tiny/Drylands seeds: land_r2 P1 {:.2} P2 {:.2} | \
                 resources_r2 P1 {:.2} P2 {:.2} | villages_r2 P1 {:.2} P2 {:.2} | \
                 island starts P1 {iso1}/{n} P2 {iso2}/{n} | seeds differing {differ}/{n}",
                l1 as f64 / d,
                l2 as f64 / d,
                r1 as f64 / d,
                r2 as f64 / d,
                v1 as f64 / d,
                v2 as f64 / d,
            );
        }
    }

    #[test]
    fn test_no_edge_spawns() {
        let map_types = [
            MapType::Drylands,
            MapType::Lakes,
            MapType::Continents,
            MapType::Pangea,
            MapType::Archipelago,
            MapType::WaterWorld,
        ];
        let map_sizes = [MapSize::Tiny, MapSize::Normal];

        for &map_type in &map_types {
            for &size in &map_sizes {
                let settings = MapGenSettings {
                    size,
                    map_type,
                    tribes: vec![TribeType::Imperius, TribeType::Bardur],
                    seed: 42, // Fixed seed for reproducibility
                    version: 115,
                    ..Default::default()
                };
                let state = generate(settings);
                let side_size = size.get_size();

                for (idx, tile) in &state.tiles {
                    let (x, y) = (tile.coords.x, tile.coords.y);

                    if let Some(Some(structure)) = state.structures.get(idx) {
                        match structure.structure_type {
                            StructureType::Village => {
                                assert!(
                                    x > 0 && x < side_size - 1 && y > 0 && y < side_size - 1,
                                    "Found Village at ({}, {}) on map type {:?} size {:?}",
                                    x,
                                    y,
                                    map_type,
                                    side_size
                                );
                            }
                            _ => {}
                        }
                    }
                    if tile.capital_of > 0 {
                        assert!(
                            x > 1 && x < side_size - 2 && y > 1 && y < side_size - 2,
                            "Found Capital at ({}, {}) on map type {:?} size {:?}",
                            x,
                            y,
                            map_type,
                            side_size
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn test_min_capital_distance_1v1() {
        let map_types = [
            MapType::Drylands,
            MapType::Lakes,
            MapType::Continents,
            MapType::Pangea,
            MapType::Archipelago,
            MapType::WaterWorld,
        ];
        let map_sizes = [MapSize::Tiny, MapSize::Small, MapSize::Normal];

        for &map_type in &map_types {
            for &size in &map_sizes {
                let mut min_dist = 100;
                for seed in 0..2000 {
                    let settings = MapGenSettings {
                        size,
                        map_type,
                        tribes: vec![TribeType::Imperius, TribeType::Bardur],
                        seed,
                        version: 115,
                        ..Default::default()
                    };
                    let state = generate(settings);
                    let mut capitals = Vec::new();
                    // Scan all tribes for their starting cities (capitals)
                    for tribe in state.tribes.values() {
                        for city in &tribe.cities {
                            // In this engine, the first city added is the capital
                            let (x, y) = get_coords(city.idx, size.get_size());
                            capitals.push((x, y));
                        }
                    }

                    if capitals.len() == 2 {
                        let d = (capitals[0].0 - capitals[1].0)
                            .abs()
                            .max((capitals[0].1 - capitals[1].1).abs());
                        if d < min_dist {
                            min_dist = d;
                        }
                        if d <= 3 {
                            println!(
                                "Found capitals too close (dist {}) on map type {:?} size {:?} seed {}",
                                d, map_type, size, seed
                            );
                        }
                    }
                }
                println!("Min distance for {:?} {:?}: {}", map_type, size, min_dist);
            }
        }
    }

    #[test]
    fn test_duplicate_tribes_ownership() {
        let settings = MapGenSettings {
            size: MapSize::Tiny,
            map_type: MapType::Drylands,
            tribes: vec![TribeType::Imperius, TribeType::Imperius],
            seed: 123,
            version: 115,
            ..Default::default()
        };
        let state = generate(settings);

        // Check that we have 2 tribes
        assert_eq!(state.tribes.len(), 2);

        // Check that each tribe has exactly one city and one unit
        for (id, tribe) in &state.tribes {
            assert_eq!(tribe.cities.len(), 1, "Tribe {} should have 1 city", id);
            assert_eq!(tribe.units.len(), 1, "Tribe {} should have 1 unit", id);
        }

        // Check that the cities have different owners
        let owners: HashSet<PlayerId> = state
            .tribes
            .values()
            .flat_map(|t| t.cities.iter().map(|c| c.owner))
            .collect();
        assert_eq!(owners.len(), 2, "There should be 2 unique city owners");

        // Check that units have different owners
        let unit_owners: HashSet<PlayerId> = state
            .tribes
            .values()
            .flat_map(|t| t.units.iter().map(|u| u.owner))
            .collect();
        assert_eq!(unit_owners.len(), 2, "There should be 2 unique unit owners");
    }

    #[test]
    fn test_map_is_perfect_square() {
        let map_types = [
            MapType::Drylands,
            MapType::Lakes,
            MapType::Continents,
            MapType::Pangea,
            MapType::Archipelago,
            MapType::WaterWorld,
        ];
        let map_sizes = [
            MapSize::Tiny,
            MapSize::Small,
            MapSize::Normal,
            MapSize::Large,
            MapSize::Huge,
            MapSize::Massive,
        ];

        for &map_type in &map_types {
            for &size in &map_sizes {
                for seed in 0..10 {
                    let settings = MapGenSettings {
                        size,
                        map_type,
                        tribes: vec![TribeType::Imperius, TribeType::Bardur],
                        seed,
                        version: 115,
                        ..Default::default()
                    };
                    let state = generate(settings);
                    let side = size.get_size();
                    let tc = side * side;

                    assert_eq!(
                        state.tiles.len() as i32,
                        tc,
                        "tile count mismatch: map={:?} size={:?} seed={} got={} want={}",
                        map_type,
                        size,
                        seed,
                        state.tiles.len(),
                        tc
                    );

                    let mut seen = std::collections::HashSet::new();
                    for (idx, tile) in &state.tiles {
                        let (x, y) = (tile.coords.x, tile.coords.y);
                        assert!(
                            x >= 0 && x < side && y >= 0 && y < side,
                            "out-of-range coord ({},{}) idx={} map={:?} size={:?} seed={}",
                            x,
                            y,
                            idx,
                            map_type,
                            size,
                            seed
                        );
                        assert_eq!(
                            *idx, tile.coords.idx,
                            "map key idx != coords.idx map={:?} seed={}",
                            map_type, seed
                        );
                        assert_eq!(
                            (x, y),
                            crate::functions::idx_to_coords(*idx, side),
                            "coords <-> idx mismatch map={:?} seed={}",
                            map_type,
                            seed
                        );
                        assert!(
                            seen.insert((x, y)),
                            "duplicate coord ({},{}) map={:?} size={:?} seed={}",
                            x,
                            y,
                            map_type,
                            size,
                            seed
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_resource_density() {
        use crate::types::{ResourceType, TribeType};
        let mut settings = MapGenSettings::default();
        settings.tribes = vec![TribeType::Imperius];

        for i in 0..50 {
            settings.seed = i as i64;
            let gamestate = generate(settings.clone());

            let cap_tile = gamestate
                .tiles
                .values()
                .find(|t| t.capital_of == 1) // Imperius is player 1
                .unwrap();

            let size = gamestate.settings.size;
            let mut fruit_count = 0;

            use crate::functions::get_square_indices;
            for idx in get_square_indices(cap_tile.coords.idx, 1, size) {
                if let Some(res) = gamestate.resources.get(&idx).unwrap_or(&None) {
                    if res.resource_type == ResourceType::Fruit {
                        fruit_count += 1;
                    }
                }
            }
            assert!(
                fruit_count <= 3,
                "Seed {}: Found {} fruits, expected <= 3",
                i,
                fruit_count
            );
        }
    }
}
