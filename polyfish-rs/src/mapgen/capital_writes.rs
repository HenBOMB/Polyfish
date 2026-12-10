use crate::types::{TerrainType, TribeType};

use super::GenTile;

pub(super) fn stamp_capitals(
    capitals: &[i32],
    tribes: &[TribeType],
    map: &mut [GenTile],
    land: &mut [bool],
    make_tag: &impl Fn() -> String,
) {
    let mut i = 0;
    while i < capitals.len() {
        let index = capitals[i] as usize;
        let tribe = tribes[i];
        let tag = make_tag();
        let tile = &mut map[index];
        tile.above = Some(tag);
        tile.tribe_affinity = Some(tribe);
        tile.orig_tribe_affinity = Some(tribe);
        tile.terrain_type = TerrainType::Field;
        land[index] = true;
        i += 1;
    }
}

pub(super) fn mark_capitals(capitals: &[i32], settlements: &mut [i32]) {
    let mut i = 0;
    while i < capitals.len() {
        settlements[capitals[i] as usize] = 2;
        i += 1;
    }
}
