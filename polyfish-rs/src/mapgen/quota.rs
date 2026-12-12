use super::{MapGenSettings, MapgenProfile, generate_map};
use crate::functions::{adjacent_indices, get_chebyshev_distance};
use crate::{GameState, ResourceType, TerrainType, TribeType};

fn draft(settings: &MapGenSettings, profile: MapgenProfile) -> GameState {
    generate_map(settings.clone(), profile)
}

fn locate(state: &GameState, pid: i32, tribe: TribeType, cap: i32) -> (i32, i32) {
    let mut sites = adjacent_indices(state.settings.size, cap, 1)
        .filter(|&index| matches_site(state, index, pid, tribe));
    (sites.next().unwrap_or(-1), sites.next().unwrap_or(-1))
}

fn matches_site(state: &GameState, index: i32, pid: i32, tribe: TribeType) -> bool {
    let Some(tile) = state.tiles.get(&index) else {
        return false;
    };
    if tile.owner != pid || tile.capital_of != 0 {
        return false;
    }
    let Some(Some(item)) = state.resources.get(&index) else {
        return false;
    };
    compatible(tribe, tile.terrain_type, item.resource_type)
}

fn compatible(tribe: TribeType, terrain: TerrainType, resource: ResourceType) -> bool {
    use ResourceType::*;
    use TerrainType::{Field, Forest, Water};
    use TribeType::*;
    match tribe {
        Imperius => matches!(terrain, Field) && matches!(resource, Fruit),
        Bardur | Elyrion => matches!(terrain, Forest) && matches!(resource, Game),
        Zebasi => matches!(terrain, Field) && matches!(resource, Crop),
        Kickoo | Aquarion => matches!(terrain, Water) && matches!(resource, Fish),
        Cymanti => matches!(terrain, Field) && matches!(resource, Spores),
        _ => false,
    }
}

fn neighbor(state: &GameState, cap: i32, index: i32, pid: i32, tribe: TribeType) -> bool {
    let width = state.settings.size;
    index >= 0
        && index < width * width
        && get_chebyshev_distance(cap, index, width) == 1
        && matches_site(state, index, pid, tribe)
}

fn player(state: &GameState, pid: i32) -> Option<&crate::states::TribeState> {
    state.tribes.get(&pid)
}

fn seat_ok(state: &GameState, pid: i32, tribe: TribeType) -> bool {
    let Some(record) = player(state, pid) else {
        return false;
    };
    let cap = record.starting_tile_coords.idx;
    if record.id != pid || record.tribe_type != tribe || record.cities.len() != 1 {
        return false;
    }
    let city = &record.cities[0];
    if city.idx != cap || city.owner != pid {
        return false;
    }
    let (first, second) = locate(state, pid, tribe, cap);
    let width = state.settings.size;
    if cap < 0 || cap >= width * width {
        return false;
    }
    let Some(tile) = state.tiles.get(&cap) else {
        return false;
    };
    if tile.capital_of != pid || tile.owner != pid {
        return false;
    }
    use TribeType::*;
    match tribe {
        Zebasi => neighbor(state, cap, first, pid, tribe),
        Imperius | Bardur | Elyrion | Kickoo | Aquarion | Cymanti => {
            first != second
                && neighbor(state, cap, first, pid, tribe)
                && neighbor(state, cap, second, pid, tribe)
        }
        _ => true,
    }
}

fn valid(settings: &MapGenSettings, state: &GameState) -> bool {
    if state.settings.size != settings.size.get_size() {
        return false;
    }
    all_seats(&settings.tribes, state)
}

fn all_seats(tribes: &[TribeType], state: &GameState) -> bool {
    let mut seat = 0;
    while seat < tribes.len() {
        if !seat_ok(state, seat as i32 + 1, tribes[seat]) {
            return false;
        }
        seat += 1;
    }
    true
}

fn fallback(settings: &MapGenSettings, mut state: GameState) -> GameState {
    use super::{capital_resources::reserved_start, final_structure_frame, structure_tag};
    use crate::states::ResourceState;
    let width = settings.size.get_size();
    let last = width * width - 1;
    let duel = settings.tribes.len() == 2;
    let mirrored = settings.symmetric && duel;
    let mut caps = Vec::with_capacity(settings.tribes.len());
    for seat in 0..settings.tribes.len() {
        let pid = seat as i32 + 1;
        let Some(player) = state.tribes.get(&pid) else {
            break;
        };
        let cap = player.starting_tile_coords.idx;
        if !state.tiles.get(&cap).is_some_and(|t| t.capital_of == pid)
            || cap % width < 1
            || cap % width >= width - 1
            || cap / width < 1
            || cap / width >= width - 1
            || caps
                .iter()
                .any(|&other| get_chebyshev_distance(cap, other, width) < 3)
        {
            break;
        }
        caps.push(cap);
    }
    let relocate = caps.len() != settings.tribes.len() || (mirrored && caps[0] + caps[1] != last);
    if relocate {
        caps = (0..settings.tribes.len())
            .map(|seat| {
                if duel && seat == 1 {
                    last - reserved_start(width, 0).0
                } else {
                    reserved_start(width, seat as i32).0
                }
            })
            .collect();
    }
    let mut index = 0;
    while index <= last {
        let tile = &mut state.tiles[&index];
        if relocate && tile.capital_of != 0 {
            state.structures.shift_remove(&index);
        }
        tile.capital_of = 0;
        tile.owner = 0;
        tile.ruling_city_coords = None;
        tile._unit_owner_id = None;
        index += 1;
    }
    for (seat, &tribe) in settings.tribes.iter().enumerate() {
        let pid = seat as i32 + 1;
        let player = state.tribes.entry(pid).or_default();
        player.id = pid;
        player.tribe_type = tribe;
        player.cities.clear();
        player.units.clear();
    }
    for (seat, &cap) in caps.iter().enumerate() {
        state.tiles[&cap].terrain_type = TerrainType::Field;
        state
            .structures
            .insert(cap, structure_tag::from_tag("capital"));
        state.resources.shift_remove(&cap);
        let tribe = settings.tribes[seat];
        let (tag, terrain, minimum) = super::starting_resources::requirement(tribe);
        let resource_type = match tag {
            "fruit" => ResourceType::Fruit,
            "game" => ResourceType::Game,
            "fish" => ResourceType::Fish,
            "crop" => ResourceType::Crop,
            "spores" => ResourceType::Spores,
            _ => continue,
        };
        // Different axes keep the mirrored pair clear of the other player's quota.
        let step = if mirrored && seat == 1 { width } else { 1 };
        for index in [cap - step, cap + step].into_iter().take(minimum as usize) {
            state.structures.shift_remove(&index);
            state.tiles[&index].terrain_type = terrain;
            if terrain == TerrainType::Water {
                state.tiles[&index].climate = TribeType::Nature;
            }
            state
                .resources
                .insert(index, Some(ResourceState { resource_type }));
            if mirrored {
                let opposite = last - index;
                state.structures.shift_remove(&opposite);
                if state.tiles[&opposite].terrain_type != terrain {
                    state.resources.shift_remove(&opposite);
                    state.tiles[&opposite].terrain_type = terrain;
                    if terrain == TerrainType::Water {
                        state.tiles[&opposite].climate = TribeType::Nature;
                    }
                }
            }
        }
    }
    final_structure_frame::populate_starting_board(
        &mut state.tiles,
        &mut state.tribes,
        &settings.tribes,
        &caps,
        width,
    );
    state
}

pub(super) fn generate(settings: &MapGenSettings, profile: MapgenProfile) -> GameState {
    let state = draft(settings, profile);
    if valid(settings, &state) {
        return state;
    }
    let repaired = fallback(settings, state);
    assert!(valid(settings, &repaired));
    repaired
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MapSize, MapType, StructureType};

    #[test]
    fn reject_each_broken_witness_and_repair() {
        let cfg = MapGenSettings {
            tribes: vec![TribeType::Imperius, TribeType::Kickoo],
            size: MapSize::Small,
            seed: 32,
            ..Default::default()
        };
        let mut board = draft(&cfg, MapgenProfile::Legacy);
        let cap = board.tribes[&1].starting_tile_coords.idx;
        let (a, b) = locate(&board, 1, TribeType::Imperius, cap);
        assert!(valid(&cfg, &board));
        assert_ne!(a, b);
        for idx in adjacent_indices(board.settings.size, cap, 1) {
            if idx != a && idx != b {
                board.resources.shift_remove(&idx);
            }
        }
        for damage in 0..7 {
            let mut bad = board.clone();
            match damage {
                0 => {
                    bad.resources.shift_remove(&b);
                }
                1 => bad.tiles[&a].owner = 2,
                2 => bad.tiles[&a].terrain_type = TerrainType::Forest,
                3 => bad.tiles[&cap].capital_of = 0,
                4 => bad.tribes[&1].cities[0].owner = 2,
                5 => bad.tribes[&1].starting_tile_coords.idx = a,
                _ => bad.tribes[&1].tribe_type = TribeType::Kickoo,
            }
            assert!(!valid(&cfg, &bad), "damage {damage}");
            let fixed = fallback(&cfg, bad);
            assert!(valid(&cfg, &fixed), "damage {damage}");
        }
    }

    #[test]
    fn rebuild_missing_starts_for_every_roster_length() {
        use TribeType::*;
        for n in 1..=6 {
            for first in [
                Imperius, Bardur, Kickoo, Aquarion, Cymanti, Elyrion, Zebasi, Oumaji,
            ] {
                let mut tribes = vec![first, Kickoo, Imperius, Bardur, Zebasi, Cymanti];
                tribes.truncate(n);
                let cfg = MapGenSettings {
                    size: MapSize::Tiny,
                    map_type: MapType::Drylands,
                    symmetric: n == 2,
                    tribes,
                    seed: 80,
                    ..Default::default()
                };
                let mut board = draft(&cfg, MapgenProfile::Legacy);
                board.resources.clear();
                for tile in board.tiles.values_mut() {
                    tile.capital_of = 0;
                }
                assert!(!valid(&cfg, &board));
                let fixed = fallback(&cfg, board);
                assert!(valid(&cfg, &fixed), "{n} {first:?}");
                for id in 1..=n as i32 {
                    let player = &fixed.tribes[&id];
                    let cap = player.starting_tile_coords.idx;
                    assert_eq!(player.cities.len(), 1);
                    assert_eq!(player.cities[0].idx, cap);
                    assert_eq!(player.units.len(), 1);
                    assert_eq!(player.units[0].coords.idx, cap);
                    assert_eq!(fixed.tiles[&cap].capital_of, id);
                    assert_eq!(
                        fixed.structures[&cap].as_ref().unwrap().structure_type,
                        StructureType::Village
                    );
                }
            }
        }
    }
}
