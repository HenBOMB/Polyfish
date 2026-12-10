use super::{GenTile, resource_preparation, resource_probability, resource_rolls};
use crate::dotnet_rng::DotNetRandom;
use crate::functions::get_square_indices;
use crate::types::{ResourceType, TerrainType, TribeType};

enum RollPlan {
    Field(ResourceType, bool, bool),
    Game(bool),
    Metal,
    Fish(bool),
    Skip,
}

fn farm_key(farm: ResourceType) -> &'static str {
    match farm {
        ResourceType::Spores => "spores",
        _ => "crop",
    }
}

fn counted(primary: &str, tag: &str, inner: bool) -> bool {
    primary == tag && inner
}

fn plan(tribe: TribeType, primary: &str, inner: bool, terrain: TerrainType) -> RollPlan {
    match terrain {
        TerrainType::Field => {
            let farm = match tribe {
                TribeType::Cymanti => ResourceType::Spores,
                _ => ResourceType::Crop,
            };
            RollPlan::Field(
                farm,
                counted(primary, "fruit", inner),
                counted(primary, farm_key(farm), inner),
            )
        }
        TerrainType::Forest => RollPlan::Game(counted(primary, "game", inner)),
        TerrainType::Mountain => RollPlan::Metal,
        TerrainType::Water => RollPlan::Fish(counted(primary, "fish", inner)),
        _ => RollPlan::Skip,
    }
}

fn matches_primary(tag: &Option<String>, primary: &str) -> bool {
    match tag {
        Some(value) => value.as_str() == primary,
        None => false,
    }
}

pub(super) fn prepare(map: &[GenTile], center: i32, width: i32, primary: &str) -> usize {
    if primary.is_empty() {
        return 0;
    }
    let sites = get_square_indices(center, 1, width);
    resource_preparation::count_matching(map, &sites, &|tag| matches_primary(tag, primary))
}

fn own(tag: Option<&str>) -> Option<String> {
    match tag {
        Some(value) => Some(String::from(value)),
        None => None,
    }
}

pub(super) fn choose(
    rng: &mut DotNetRandom,
    count: &mut usize,
    tribe: TribeType,
    primary: &str,
    inner: bool,
    terrain: TerrainType,
) -> Option<String> {
    let (tag, next_count) = match plan(tribe, primary, inner, terrain) {
        RollPlan::Field(farm, count_fruit, count_farm) => {
            let fruit = resource_probability::chance(ResourceType::Fruit, tribe, inner);
            let fruit = resource_probability::capped(fruit, *count, count_fruit);
            let farm_probability = resource_probability::chance(farm, tribe, inner);
            let farm_probability =
                resource_probability::capped(farm_probability, *count, count_farm);
            resource_rolls::field(
                rng.next_float(),
                fruit,
                farm_probability,
                farm_key(farm),
                *count,
                count_fruit,
                count_farm,
            )
        }
        RollPlan::Game(count_game) => {
            let chance = resource_probability::chance(ResourceType::Game, tribe, inner);
            let threshold = resource_probability::capped(chance, *count, count_game);
            resource_rolls::single(rng.next_float(), threshold, "game", *count, count_game)
        }
        RollPlan::Metal => {
            let (tag, _) = resource_rolls::single(
                rng.next_float(),
                resource_probability::chance(ResourceType::Metal, tribe, inner),
                "metal",
                *count,
                false,
            );
            return own(tag);
        }
        RollPlan::Fish(count_fish) => {
            let chance = resource_probability::chance(ResourceType::Fish, tribe, inner);
            let threshold = resource_probability::capped(chance, *count, count_fish);
            resource_rolls::single(rng.next_float(), threshold, "fish", *count, count_fish)
        }
        RollPlan::Skip => return None,
    };
    *count = next_count;
    own(tag)
}

#[cfg(test)]
#[path = "resource_chooser_tests.rs"]
mod tests;
