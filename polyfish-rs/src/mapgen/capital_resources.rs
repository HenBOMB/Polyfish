use super::{GenTile, starting_resources};
use crate::functions::get_square_indices;
use crate::{MapType, TerrainType, TribeType};

pub(super) fn fill_missing_capitals(
    map: &mut [GenTile],
    capitals: &mut Vec<i32>,
    tribes: &[TribeType],
    width: i32,
) {
    for &tribe in tribes.iter().skip(capitals.len()) {
        // A crowded multiplayer map may have no remaining eligible land site.
        let allow_water = tribes.len() > 2;
        let candidate = map
            .iter()
            .filter(|tile| {
                let (x, y) = super::get_coords(tile.idx, width);
                x >= 2
                    && x < width - 2
                    && y >= 2
                    && y < width - 2
                    && (!water(tile) || allow_water)
                    && (replaceable(tile.above.as_deref())
                        || tile.above.as_deref() == Some("village"))
                    && capitals
                        .iter()
                        .all(|&cap| separation(tile.idx, cap, width) >= 3)
            })
            .max_by_key(|tile| {
                let distance = capitals
                    .iter()
                    .map(|&cap| separation(tile.idx, cap, width))
                    .min()
                    .unwrap_or(width);
                let available = get_square_indices(tile.idx, 1, width)
                    .into_iter()
                    .filter(|&idx| {
                        idx != tile.idx && replaceable(map[idx as usize].above.as_deref())
                    })
                    .count();
                (
                    !water(tile),
                    available >= 2,
                    tile.above.as_deref() == Some("village"),
                    distance,
                    available,
                )
            })
            .map(|tile| tile.idx);
        let Some(index) = candidate else {
            break;
        };
        let tile = &mut map[index as usize];
        tile.terrain_type = TerrainType::Field;
        tile.above = Some("capital".to_string());
        tile.tribe_affinity = Some(tribe);
        tile.orig_tribe_affinity = Some(tribe);
        capitals.push(index);
    }
}

fn separation(left: i32, right: i32, width: i32) -> i32 {
    let (lx, ly) = super::get_coords(left, width);
    let (rx, ry) = super::get_coords(right, width);
    (lx - rx).abs().max((ly - ry).abs())
}

fn water(tile: &GenTile) -> bool {
    matches!(tile.terrain_type, TerrainType::Water | TerrainType::Ocean)
}

fn land_components(map: &[GenTile], width: i32) -> usize {
    let mut seen = vec![false; map.len()];
    let mut components = 0;
    for start in 0..map.len() {
        if seen[start] || water(&map[start]) {
            continue;
        }
        components += 1;
        seen[start] = true;
        let mut pending = vec![start as i32];
        while let Some(index) = pending.pop() {
            for next in get_square_indices(index, 1, width) {
                if !seen[next as usize] && !water(&map[next as usize]) {
                    seen[next as usize] = true;
                    pending.push(next);
                }
            }
        }
    }
    components
}

fn replaceable(tag: Option<&str>) -> bool {
    matches!(
        tag,
        None | Some("fruit" | "game" | "crop" | "spores" | "metal" | "fish")
    )
}

fn resource_fits(tag: Option<&str>, terrain: TerrainType) -> bool {
    match tag {
        None => true,
        Some("fruit" | "crop" | "spores") => terrain == TerrainType::Field,
        Some("game") => terrain == TerrainType::Forest,
        Some("fish") => terrain == TerrainType::Water,
        Some("metal") => terrain == TerrainType::Mountain,
        _ => false,
    }
}

type Requirement = (&'static str, TerrainType, i32);

fn matches_requirement(tile: &GenTile, (tag, terrain, _): Requirement) -> bool {
    tile.terrain_type == terrain && tile.above.as_deref() == Some(tag)
}

fn owned_count(map: &[GenTile], sites: &[usize], requirement: Requirement) -> usize {
    sites
        .iter()
        .filter(|&&site| matches_requirement(&map[site], requirement))
        .count()
}

// Each start and its two resource tiles fit inside one disjoint 3x3 square.
pub(super) fn reserved_start(width: i32, seat: i32) -> (i32, i32, i32) {
    let x = 2 + 3 * (seat % 3);
    let y = 2 + 3 * (seat / 3);
    let capital = y * width + x;
    (capital, capital - 1, capital + 1)
}

pub(super) fn ensure_multiplayer_starts(
    map: &mut [GenTile],
    capitals: &mut Vec<i32>,
    tribes: &[TribeType],
    width: i32,
) {
    if tribes.len() < 3 || has_starts(map, capitals, tribes, width) {
        return;
    }
    for &index in capitals.iter() {
        map[index as usize].above = None;
    }
    capitals.clear();
    for (seat, &tribe) in tribes.iter().enumerate() {
        let (capital, left, right) = reserved_start(width, seat as i32);
        let tile = &mut map[capital as usize];
        tile.terrain_type = TerrainType::Field;
        tile.above = Some("capital".to_string());
        tile.tribe_affinity = Some(tribe);
        tile.orig_tribe_affinity = Some(tribe);
        capitals.push(capital);
        let (tag, terrain, minimum) = starting_resources::requirement(tribe);
        for index in [left, right].into_iter().take(minimum as usize) {
            let tile = &mut map[index as usize];
            tile.terrain_type = terrain;
            tile.above = Some(tag.to_string());
        }
    }
}

fn has_starts(map: &[GenTile], capitals: &[i32], tribes: &[TribeType], width: i32) -> bool {
    capitals.len() == tribes.len()
        && capitals.iter().enumerate().all(|(seat, &capital)| {
            let later = &capitals[seat + 1..];
            if water(&map[capital as usize])
                || later
                    .iter()
                    .any(|&other| separation(capital, other, width) <= 1)
            {
                return false;
            }
            let quota = starting_resources::requirement(tribes[seat]);
            quota.2 == 0
                || get_square_indices(capital, 1, width)
                    .into_iter()
                    .filter(|&index| {
                        index != capital
                            && !capitals.contains(&index)
                            && later
                                .iter()
                                .all(|&other| separation(index, other, width) > 1)
                            && matches_requirement(&map[index as usize], quota)
                    })
                    .count()
                    >= quota.2 as usize
        })
}

pub(super) fn repair(
    map: &mut [GenTile],
    capitals: &[i32],
    tribes: &[TribeType],
    width: i32,
    map_type: MapType,
    symmetric: bool,
) {
    let requirements: Vec<_> = tribes
        .iter()
        .copied()
        .map(starting_resources::requirement)
        .collect();
    let island_duel = matches!(map_type, MapType::Archipelago | MapType::WaterWorld)
        && super::uses_shaped_water(map_type, tribes.len(), symmetric);
    // Starting-board ownership is written in player order.
    let mut owners = vec![None; map.len()];
    for (seat, &capital) in capitals.iter().enumerate() {
        for tile in get_square_indices(capital, 1, width) {
            owners[tile as usize] = Some(seat);
        }
    }
    let sites: Vec<Vec<usize>> = capitals
        .iter()
        .enumerate()
        .map(|(seat, &capital)| {
            get_square_indices(capital, 1, width)
                .into_iter()
                .filter(|idx| !capitals.contains(idx) && owners[*idx as usize] == Some(seat))
                .map(|idx| idx as usize)
                .collect()
        })
        .collect();
    for (seat, square) in sites.iter().enumerate() {
        let (tag, terrain, minimum) = requirements[seat];
        if minimum == 0 {
            continue;
        }
        for priority in 0..4 {
            for &index in square {
                if owned_count(map, square, requirements[seat]) >= minimum as usize {
                    break;
                }
                let tile = &map[index];
                if !replaceable(tile.above.as_deref())
                    || matches_requirement(tile, requirements[seat])
                {
                    continue;
                }
                let target_water = terrain == TerrainType::Water;
                let changes_coast = water(tile) != target_water;
                if changes_coast && island_duel {
                    continue;
                }
                let rank = 2 * usize::from(tile.above.is_some()) + usize::from(changes_coast);
                if rank != priority {
                    continue;
                }
                let mirror = map.len() - 1 - index;
                let mut mirror_tag = None;
                if symmetric && mirror != index {
                    let opposite = &map[mirror];
                    if !replaceable(opposite.above.as_deref()) {
                        continue;
                    }
                    let old_tag = opposite.above.as_deref();
                    mirror_tag = opposite
                        .above
                        .clone()
                        .filter(|_| resource_fits(old_tag, terrain));
                    if let Some(other) = owners[mirror] {
                        let (other_tag, other_terrain, other_minimum) = requirements[other];
                        let other_count = owned_count(map, &sites[other], requirements[other]);
                        if other_terrain == terrain
                            && other_minimum > 0
                            && (tribes[other] == tribes[seat]
                                || other_count < other_minimum as usize)
                        {
                            mirror_tag = Some(other_tag.to_string());
                        }
                        if matches_requirement(opposite, requirements[other])
                            && (terrain != other_terrain
                                || mirror_tag.as_deref() != Some(other_tag))
                            && other_count <= other_minimum as usize
                        {
                            continue;
                        }
                    }
                }
                let changes_coast =
                    changes_coast || (symmetric && water(&map[mirror]) != target_water);
                let keep_continents =
                    map_type == MapType::Continents && tribes.len() == 2 && changes_coast;
                if keep_continents && target_water {
                    continue;
                }
                let components = keep_continents.then(|| land_components(map, width));
                let old = map[index].terrain_type;
                let mirror_old = map[mirror].terrain_type;
                map[index].terrain_type = terrain;
                if symmetric {
                    map[mirror].terrain_type = terrain;
                }
                if components.is_some_and(|before| land_components(map, width) < before) {
                    map[index].terrain_type = old;
                    if symmetric {
                        map[mirror].terrain_type = mirror_old;
                    }
                    continue;
                }
                map[index].above = Some(tag.to_string());
                if symmetric && mirror != index {
                    map[mirror].above = mirror_tag;
                }
            }
        }
    }
}
