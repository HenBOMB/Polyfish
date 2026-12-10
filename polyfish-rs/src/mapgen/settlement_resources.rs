use super::{GenTile, primary_resource, resource_chooser, resources, settlement_centers};
use crate::dotnet_rng::DotNetRandom;
use crate::types::TribeType;

fn prepare_center(map: &[GenTile], center: i32, width: i32) -> (TribeType, &'static str, usize) {
    let tribe = map[center as usize]
        .tribe_affinity
        .unwrap_or(TribeType::Luxidoor);
    let primary = primary_resource(tribe);
    let count = resource_chooser::prepare(map, center, width, primary);
    (tribe, primary, count)
}

fn visit_center(map: &mut [GenTile], center: i32, width: i32, rng: &mut DotNetRandom) {
    let (tribe, primary, mut count) = prepare_center(map, center, width);
    resources::visit_settlement(map, center, width, &mut |inner, terrain| {
        resource_chooser::choose(rng, &mut count, tribe, primary, inner, terrain)
    });
}

pub(super) fn visit_all(
    map: &mut [GenTile],
    settlements: &[i32],
    tile_count: i32,
    width: i32,
    rng: &mut DotNetRandom,
) {
    let centers = settlement_centers::collect(tile_count, settlements);
    let mut slot = 0;
    while slot < centers.len() {
        visit_center(map, centers[slot], width, rng);
        slot += 1;
    }
}

#[cfg(test)]
#[path = "settlement_resources_tests.rs"]
mod tests;
