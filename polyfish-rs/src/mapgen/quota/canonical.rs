use super::super::{GenTile, finish_map, lighthouses};
use super::{MapGenSettings, MapgenProfile, ResourceType, TerrainType, players, reserve::Start};
use crate::{MapType, functions::get_plus_sign_indices};

fn reserve_tiles(map: &mut [GenTile], starts: &[Start], symmetric: bool) {
    for (seat, start) in starts.iter().enumerate() {
        let cap = &mut map[start.capital as usize];
        cap.above = Some("capital".into());
        cap.terrain_type = TerrainType::Field;
        // Matching quotas share the first seat's reflected sites.
        if symmetric && seat == 1 && starts[0].resource == start.resource {
            continue;
        }
        let tag = match start.resource {
            ResourceType::Fruit => "fruit",
            ResourceType::Game => "game",
            ResourceType::Crop => "crop",
            ResourceType::Fish => "fish",
            ResourceType::Spores => "spores",
            _ => continue,
        };
        for site in [start.first, start.second]
            .into_iter()
            .take(start.count as usize)
        {
            let tile = &mut map[site as usize];
            tile.terrain_type = start.terrain;
            tile.above = Some(tag.into());
            if symmetric {
                let mirror = map.len() - 1 - site as usize;
                map[mirror].terrain_type = start.terrain;
                map[mirror].above = Some(tag.into());
            }
        }
    }
}

fn land(kind: MapType, w: i32, x: i32, y: i32) -> bool {
    let dx = x.min(w - 1 - x);
    let dy = y.min(w - 1 - y);
    match kind {
        MapType::Drylands | MapType::None => true,
        MapType::Continents => dx > 0 && dx <= (w / 4).max(3),
        MapType::Pangea => dx > 0 && dy > 0,
        MapType::Lakes => dx < w / 4 || dy < w / 4,
        MapType::Archipelago => dx % 4 != 0 && dy % 4 != 0,
        MapType::WaterWorld => dx % 3 == 2 && dy % 3 == 2,
    }
}

fn continents(map: &mut [GenTile], w: i32, symmetric: bool) {
    let last = w * w - 1;
    for y in (5..=w - 3).step_by(3) {
        let site = y * w + 2;
        for idx in [site, last - site] {
            map[idx as usize].above = Some("village".into());
        }
    }
    let islands = if w == 11 { 0 } else { w * w / 100 };
    for i in 0..if symmetric { islands / 2 } else { islands } {
        let site = (1 + 3 * i) * w + w / 2;
        for idx in [site, last - site]
            .into_iter()
            .take(if symmetric { 2 } else { 1 })
        {
            let tile = &mut map[idx as usize];
            tile.terrain_type = TerrainType::Field;
            tile.above = Some("village".into());
        }
    }
}

fn villages(map: &mut [GenTile], w: i32, profile: MapgenProfile, caps: &[i32], symmetric: bool) {
    let last = w * w - 1;
    let mut status = vec![0; map.len()];
    for &cap in caps {
        status[cap as usize] = 2;
    }
    for i in 0..=if symmetric { last / 2 } else { last } {
        let other = last - i;
        if symmetric && i != other && profile.blocks_village(i, other, w, false) {
            continue;
        }
        let tile = &map[i as usize];
        if tile.above.is_none()
            && tile.terrain_type == TerrainType::Field
            && profile.village_candidate_allows(i, w, tile.terrain_type, true, &status)
        {
            status[i as usize] = 1;
            map[i as usize].above = Some("village".into());
            if symmetric {
                status[other as usize] = 1;
                map[other as usize].above = Some("village".into());
            }
        }
    }
}

pub(super) fn construct(
    settings: &MapGenSettings,
    profile: MapgenProfile,
    starts: Vec<Start>,
) -> players::Prepared {
    let w = settings.size.get_size();
    let symmetric = settings.symmetric && starts.len() == 2;
    let mut map: Vec<_> = (0..w * w).map(GenTile::new).collect();
    let caps: Vec<_> = starts.iter().map(|s| s.capital).collect();
    reserve_tiles(&mut map, &starts, symmetric);
    for tile in &mut map {
        if tile.terrain_type == TerrainType::Ocean
            && land(settings.map_type, w, tile.idx % w, tile.idx / w)
        {
            tile.terrain_type = TerrainType::Field;
        }
    }
    if settings.map_type == MapType::Continents && starts.len() == 2 {
        continents(&mut map, w, symmetric);
    } else {
        villages(&mut map, w, profile, &caps, symmetric);
    }
    for i in 0..w * w {
        if map[i as usize].terrain_type == TerrainType::Ocean
            && get_plus_sign_indices(i, w).iter().any(|&j| {
                !matches!(
                    map[j as usize].terrain_type,
                    TerrainType::Water | TerrainType::Ocean
                )
            })
        {
            map[i as usize].terrain_type = TerrainType::Water;
        }
    }
    lighthouses::place(&mut map, w, settings.version, &|| "lighthouse".into());
    finish_map(settings, profile, map, caps, symmetric)
}
