use super::{GenTile, starting_resources};
use crate::functions::get_square_indices;
use crate::{MapType, TerrainType, TribeType};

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

fn field_compatible(tag: Option<&str>) -> bool {
    matches!(tag, None | Some("fruit" | "crop" | "spores"))
}

fn can_clear_mirror(
    map: &[GenTile],
    index: i32,
    capitals: &[i32],
    tribes: &[TribeType],
    width: i32,
) -> bool {
    let Some(tag) = map[index as usize].above.as_deref() else {
        return true;
    };
    if !replaceable(Some(tag)) {
        return false;
    }
    let squares: Vec<_> = capitals
        .iter()
        .map(|&cap| get_square_indices(cap, 1, width))
        .collect();
    let Some(owner) = (0..capitals.len())
        .rev()
        .find(|&seat| squares[seat].contains(&index))
    else {
        return true;
    };
    let (required, terrain, quantity) = starting_resources::requirement(tribes[owner]);
    if tag != required || map[index as usize].terrain_type != terrain {
        return true;
    }
    let count = squares[owner]
        .iter()
        .filter(|&&site| {
            !squares
                .iter()
                .skip(owner + 1)
                .any(|square| square.contains(&site))
                && map[site as usize].terrain_type == terrain
                && map[site as usize].above.as_deref() == Some(required)
        })
        .count();
    count > quantity as usize
}

pub(super) fn repair_duel(
    map: &mut [GenTile],
    capitals: &[i32],
    tribes: &[TribeType],
    width: i32,
    map_type: MapType,
    symmetric: bool,
) {
    if capitals.len() != 2 || tribes.len() != 2 {
        return;
    }
    for seat in 0..2 {
        if tribes[seat] != TribeType::Imperius {
            continue;
        }
        let square = get_square_indices(capitals[seat], 1, width);
        let later_square = (seat == 0).then(|| get_square_indices(capitals[1], 1, width));
        let owned = |idx: &i32| {
            *idx != capitals[seat] && !later_square.as_ref().is_some_and(|s| s.contains(idx))
        };
        let mut count = square
            .iter()
            .filter(|idx| {
                owned(idx)
                    && map[**idx as usize].terrain_type == TerrainType::Field
                    && map[**idx as usize].above.as_deref() == Some("fruit")
            })
            .count();
        for priority in 0..5 {
            for &index in &square {
                if count >= 2 {
                    break;
                }
                if !owned(&index) || capitals.contains(&index) {
                    continue;
                }
                let tile = &map[index as usize];
                if !replaceable(tile.above.as_deref())
                    || (tile.terrain_type == TerrainType::Field
                        && tile.above.as_deref() == Some("fruit"))
                {
                    continue;
                }
                let rank = match (
                    water(tile),
                    tile.terrain_type == TerrainType::Field,
                    tile.above.is_some(),
                ) {
                    (false, true, false) => 0,
                    (false, _, false) => 1,
                    (true, _, false) => 2,
                    (false, _, true) => 3,
                    (true, _, true) => 4,
                };
                if rank != priority {
                    continue;
                }
                let mirror = map.len() - 1 - index as usize;
                if symmetric
                    && (capitals.contains(&(mirror as i32))
                        || !(field_compatible(map[mirror].above.as_deref())
                            || (tribes[1 - seat] == TribeType::Imperius
                                && replaceable(map[mirror].above.as_deref()))
                            || can_clear_mirror(map, mirror as i32, capitals, tribes, width)))
                {
                    continue;
                }
                let components = (map_type == MapType::Continents
                    && (water(&map[index as usize]) || (symmetric && water(&map[mirror]))))
                .then(|| land_components(map, width));
                let old = map[index as usize].terrain_type;
                let mirror_old = map[mirror].terrain_type;
                map[index as usize].terrain_type = TerrainType::Field;
                if symmetric {
                    map[mirror].terrain_type = TerrainType::Field;
                }
                if components.is_some_and(|before| land_components(map, width) < before) {
                    map[index as usize].terrain_type = old;
                    if symmetric {
                        map[mirror].terrain_type = mirror_old;
                    }
                    continue;
                }
                map[index as usize].above = Some("fruit".to_string());
                if symmetric && tribes[1 - seat] == TribeType::Imperius {
                    map[mirror].above = Some("fruit".to_string());
                } else if symmetric && !field_compatible(map[mirror].above.as_deref()) {
                    map[mirror].above = None;
                }
                count = square
                    .iter()
                    .filter(|idx| {
                        owned(idx)
                            && map[**idx as usize].terrain_type == TerrainType::Field
                            && map[**idx as usize].above.as_deref() == Some("fruit")
                    })
                    .count();
            }
        }
    }
}
