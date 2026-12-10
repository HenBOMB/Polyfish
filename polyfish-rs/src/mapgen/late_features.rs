use super::{GenTile, lighthouses, ruins, starfish};

pub(super) struct Settings {
    pub width: i32,
    pub version: i32,
    pub tile_count: i32,
    pub ruin_count: i32,
    pub max_water_ruins: i32,
}

pub(super) fn place(
    map: &mut [GenTile],
    settlements: &[i32],
    settings: Settings,
    starfish_count: &impl Fn() -> i32,
    draw: &mut impl FnMut(i32) -> i32,
    ruin_neighbors: &impl Fn(&[GenTile], &[i32], i32) -> bool,
    starfish_neighbors: &impl Fn(&[GenTile], i32) -> bool,
    ruin_tag: &impl Fn() -> String,
    starfish_tag: &impl Fn() -> String,
    lighthouse_tag: &impl Fn() -> String,
) {
    ruins::place(
        map,
        settlements,
        settings.tile_count,
        settings.ruin_count,
        settings.max_water_ruins,
        draw,
        ruin_neighbors,
        ruin_tag,
    );
    starfish::place(
        map,
        settings.tile_count,
        starfish_count(),
        draw,
        starfish_neighbors,
        starfish_tag,
    );
    lighthouses::place(map, settings.width, settings.version, lighthouse_tag);
}

#[cfg(test)]
#[path = "late_features_tests.rs"]
mod tests;
