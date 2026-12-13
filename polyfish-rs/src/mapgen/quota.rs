use super::{MapGenSettings, MapgenProfile, generate_map, players};
use crate::functions::get_chebyshev_distance;
use crate::{GameState, ResourceType, TerrainType, TribeType};

mod canonical;
pub(super) mod reserve;

fn prepare_draft(settings: &MapGenSettings, profile: MapgenProfile) -> Option<players::Prepared> {
    if settings.tribes.is_empty() {
        return None;
    }
    generate_map(settings.clone(), profile)
}

fn draft(settings: &MapGenSettings, profile: MapgenProfile) -> Option<GameState> {
    match prepare_draft(settings, profile) {
        Some(prepared) => Some(players::finish(prepared, &settings.tribes)),
        None => None,
    }
}

fn locate(
    state: &GameState,
    pid: i32,
    tribe: TribeType,
    cap: i32,
    territory: &[i32],
) -> (i32, i32) {
    let mut first = -1;
    let mut i = 0;
    while i < territory.len() {
        let index = territory[i];
        if neighbor(state, cap, index, pid, tribe) {
            if first == -1 {
                first = index;
            } else if first != index {
                return (first, index);
            }
        }
        i += 1;
    }
    (first, -1)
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
    let (first, second) = locate(state, pid, tribe, cap, &city._territory);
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

fn fallback(
    settings: &MapGenSettings,
    profile: MapgenProfile,
    starts: Vec<reserve::Start>,
) -> GameState {
    let prepared = canonical::construct(settings, profile, starts);
    players::finish(prepared, &settings.tribes)
}

fn select(
    settings: &MapGenSettings,
    profile: MapgenProfile,
    starts: Vec<reserve::Start>,
    candidate: Option<GameState>,
) -> GameState {
    if let Some(board) = candidate {
        if valid(settings, &board) {
            return board;
        }
    }
    let board = fallback(settings, profile, starts);
    assert!(valid(settings, &board));
    board
}

pub(super) fn generate(settings: &MapGenSettings, profile: MapgenProfile) -> GameState {
    let starts = reserve::build(settings.size.get_size(), &settings.tribes);
    select(settings, profile, starts, draft(settings, profile))
}

#[cfg(test)]
mod construction_tests;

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
        let mut board = draft(&cfg, MapgenProfile::Legacy).unwrap();
        let cap = board.tribes[&1].starting_tile_coords.idx;
        let territory = &board.tribes[&1].cities[0]._territory;
        let (a, b) = locate(&board, 1, TribeType::Imperius, cap, territory);
        assert!(valid(&cfg, &board));
        assert_ne!(a, b);
        for idx in crate::functions::adjacent_indices(board.settings.size, cap, 1) {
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
            let fixed = select(
                &cfg,
                MapgenProfile::Legacy,
                reserve::build(cfg.size.get_size(), &cfg.tribes),
                Some(bad),
            );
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
                let mut board = draft(&cfg, MapgenProfile::Legacy).unwrap();
                board.resources.clear();
                for tile in board.tiles.values_mut() {
                    tile.capital_of = 0;
                }
                assert!(!valid(&cfg, &board));
                let fixed = select(
                    &cfg,
                    MapgenProfile::Legacy,
                    reserve::build(cfg.size.get_size(), &cfg.tribes),
                    Some(board),
                );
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
