use std::cell::RefCell;

use super::*;
use crate::dotnet_rng::DotNetRandom;
use crate::functions::get_square_indices;
use crate::mapgen::RUIN_SETTLEMENT_CLEARANCE;
use crate::types::{TerrainType, TribeType};

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Draw(i32, i32),
    RuinCheck(i32),
    StarfishCount(i32),
    StarfishCheck(i32),
    Tag(&'static str),
}

fn run(
    width: i32,
    version: i32,
    ruin_count: i32,
    shape_water: bool,
    allow_water_ruins: bool,
    seed: i32,
    use_wrapper: bool,
) -> (Vec<GenTile>, DotNetRandom, Vec<Event>) {
    let tile_count = width * width;
    let max_water_ruins = if allow_water_ruins { ruin_count / 3 } else { 0 };
    let mut map: Vec<_> = (0..tile_count)
        .map(|index| {
            let mut tile = GenTile::new(index);
            tile.terrain_type = match index % 7 {
                0 => TerrainType::Ocean,
                1 | 2 => TerrainType::Water,
                3 => TerrainType::Forest,
                _ => TerrainType::Field,
            };
            tile.tribe_affinity = Some(if index % 2 == 0 {
                TribeType::Kickoo
            } else {
                TribeType::Aquarion
            });
            tile.orig_tribe_affinity = Some(TribeType::Imperius);
            tile
        })
        .collect();
    let mut settlements = vec![0; tile_count as usize];
    for (index, tag, status) in [(width + 2, "capital", 2), (tile_count / 2, "village", 1)] {
        map[index as usize].above = Some(tag.to_string());
        settlements[index as usize] = status;
    }
    let land: Vec<_> = map
        .iter()
        .map(|tile| {
            !shape_water || !matches!(tile.terrain_type, TerrainType::Water | TerrainType::Ocean)
        })
        .collect();
    let mut rng = DotNetRandom::new(seed);
    let events = RefCell::new(Vec::new());
    let mut draw = |count| {
        let picked = rng.next_range(0, count);
        events.borrow_mut().push(Event::Draw(count, picked));
        picked
    };
    let ruin_neighbors = |map: &[GenTile], settlements: &[i32], index| {
        events.borrow_mut().push(Event::RuinCheck(index));
        get_square_indices(index, RUIN_SETTLEMENT_CLEARANCE, width)
            .into_iter()
            .all(|n| {
                map[n as usize].above.as_deref() != Some("ruin") && settlements[n as usize] <= 0
            })
    };
    let starfish_count = || {
        let count = if shape_water {
            land.iter().filter(|&&is_land| !is_land).count() as i32 / 25
        } else {
            tile_count / 25
        };
        events.borrow_mut().push(Event::StarfishCount(count));
        count
    };
    let starfish_neighbors = |map: &[GenTile], index| {
        events.borrow_mut().push(Event::StarfishCheck(index));
        get_square_indices(index, 1, width).iter().all(|&n| {
            !matches!(
                map[n as usize].above.as_deref(),
                Some("starfish" | "lighthouse" | "capital" | "village")
            )
        })
    };
    let tag = |name| {
        events.borrow_mut().push(Event::Tag(name));
        String::from(name)
    };
    let ruin_tag = || tag("ruin");
    let starfish_tag = || tag("starfish");
    let lighthouse_tag = || tag("lighthouse");

    if use_wrapper {
        place(
            &mut map,
            &settlements,
            Settings {
                width,
                version,
                tile_count,
                ruin_count,
                max_water_ruins,
            },
            &starfish_count,
            &mut draw,
            &ruin_neighbors,
            &starfish_neighbors,
            &ruin_tag,
            &starfish_tag,
            &lighthouse_tag,
        );
    } else {
        ruins::place(
            &mut map,
            &settlements,
            tile_count,
            ruin_count,
            max_water_ruins,
            &mut draw,
            &ruin_neighbors,
            &ruin_tag,
        );
        let count = starfish_count();
        starfish::place(
            &mut map,
            tile_count,
            count,
            &mut draw,
            &starfish_neighbors,
            &starfish_tag,
        );
        lighthouses::place(&mut map, width, version, &lighthouse_tag);
    }
    (map, rng, events.into_inner())
}

#[test]
fn late_features_keep_callback_order_tiles_and_rng() {
    for (width, ruin_count) in [(11, 4), (14, 5), (16, 7), (18, 9), (20, 11), (30, 23)] {
        for version in [113, 114, 115] {
            for (shape_water, allow_water_ruins) in [(false, false), (false, true), (true, true)] {
                for seed in [i32::MIN, -1, 0, 42, i32::MAX] {
                    let (before, before_rng, before_events) = run(
                        width,
                        version,
                        ruin_count,
                        shape_water,
                        allow_water_ruins,
                        seed,
                        false,
                    );
                    let (after, after_rng, after_events) = run(
                        width,
                        version,
                        ruin_count,
                        shape_water,
                        allow_water_ruins,
                        seed,
                        true,
                    );
                    assert_eq!(
                        before_events, after_events,
                        "width {width}, version {version}, seed {seed}"
                    );
                    assert_eq!(before_rng, after_rng);
                    assert_eq!(before.len(), after.len());
                    for (left, right) in before.iter().zip(&after) {
                        assert_eq!(left.idx, right.idx);
                        assert_eq!(left.terrain_type, right.terrain_type);
                        assert_eq!(left.above, right.above);
                        assert_eq!(left.tribe_affinity, right.tribe_affinity);
                        assert_eq!(left.orig_tribe_affinity, right.orig_tribe_affinity);
                    }
                }
            }
        }
    }
}
