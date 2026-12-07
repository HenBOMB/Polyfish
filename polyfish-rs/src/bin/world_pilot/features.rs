use polyfish::ai::features::*;
use polyfish::states::GameState;
use polyfish::types::{StructureType, TechnologyType};
use strum::IntoEnumIterator;

pub const BOARD: usize = MAP_SIZE * MAP_SIZE;

/// Fixed, observation-only channels; goals and execution context are separate.
pub fn observation(state: &GameState, pov: i32) -> Option<Vec<f32>> {
    if state.settings.size != MAP_SIZE as i32 {
        return None;
    }
    let raw = state_to_cpu_features(state, pov).ok()?;
    let mut channels: Vec<_> = (0..CH_TILE_AT_PEACE)
        .chain(CH_RESOURCE_START..CH_RESOURCE_END)
        .map(Some)
        .collect();
    channels.extend([
        Some(CH_UNIT_OWNER),
        Some(CH_UNIT_HP),
        Some(CH_UNIT_MAX_HP),
        Some(CH_UNIT_MOVED),
        Some(CH_UNIT_ATTACKED),
        Some(CH_CITY_PRESENT),
        Some(CH_CITY_OWNER),
        Some(CH_CITY_LEVEL),
        Some(CH_CITY_PRODUCTION),
        Some(CH_CITY_IS_CAPITAL),
        Some(CH_CITY_HAS_WALLS),
        Some(CH_CITY_HAS_RIOT),
        Some(CH_CITY_PROGRESS),
        Some(CH_TILE_VISIBILITY),
        // The production engine has no equivalent ghost or pursuit planes.
        None,
        None,
        None,
        None,
    ]);
    for kind in [StructureType::Village, StructureType::Ruin] {
        channels.push(Some(
            CH_STRUCTURE_START + StructureType::iter().position(|k| k == kind)?,
        ));
    }
    channels.extend([
        Some(CH_UNIT_VETERAN),
        Some(CH_UNIT_KILLS),
        Some(CH_UNIT_EFFECT_POISON),
        Some(CH_UNIT_EFFECT_BOOST),
        Some(CH_UNIT_EFFECT_INVISIBLE),
        Some(CH_UNIT_EFFECT_FROZEN),
        Some(CH_UNIT_HAS_PASSENGER),
        Some(CH_UNIT_PASSENGER_TYPE),
        Some(CH_UNIT_CONVERTED),
        Some(CH_UNIT_ATTACKS_PERFORMED),
        Some(CH_CITY_CONNECTED),
        Some(CH_CITY_PENDING_REWARD),
        Some(CH_CITY_BORDER_SIZE),
    ]);
    let mut out = Vec::with_capacity(channels.len() * BOARD + 200);
    for ch in channels {
        if let Some(ch) = ch {
            out.extend_from_slice(&raw.spatial[ch * BOARD..(ch + 1) * BOARD]);
        } else {
            out.resize(out.len() + BOARD, 0.0);
        }
    }
    for bit in 0..6 {
        for tile in 0..BOARD {
            let code = (0..STRUCTURE_COUNT)
                .find(|&s| raw.spatial[(CH_STRUCTURE_START + s) * BOARD + tile] > 0.0)
                .map_or(0, |s| s + 1);
            out.push(((code >> bit) & 1) as f32);
        }
    }
    // Six binary planes retain unit identity at its exact square.
    for bit in 0..6 {
        for tile in 0..BOARD {
            let code: usize = (0..UNIT_COUNT)
                .find(|&u| raw.spatial[(CH_UNIT_START + u) * BOARD + tile] > 0.0)
                .map_or(0, |u| u + 1);
            out.push(((code >> bit) & 1) as f32);
        }
    }
    // Retain the world model's scalar layout and use observed production features.
    out.push(state.tribes.contains_key(&pov) as u8 as f32);
    for tribe in polyfish::TribeType::iter().take(16) {
        out.push(
            state
                .tribes
                .get(&pov)
                .is_some_and(|t| t.tribe_type == tribe) as u8 as f32,
        );
    }
    for tribe in polyfish::TribeType::iter().take(6) {
        out.push(
            state
                .tribes
                .get(&(3 - pov))
                .is_some_and(|t| t.tribe_type == tribe) as u8 as f32,
        );
    }
    out.push(state.settings.turn as f32 / 30.0);
    out.extend([0, 2, 3, 5, 9, 10, 4, 12, 13, 15].map(|i| raw.player[i]));
    for tech in TechnologyType::iter() {
        out.push(state.tribes.get(&pov).is_some_and(|t| {
            t.tech_vanilla
                .iter()
                .any(|x| x.tech_type == tech && x.discovered)
        }) as u8 as f32);
    }
    out.push((state.settings.current_player_turn_id == pov) as u8 as f32);
    out.iter().all(|x| x.is_finite()).then_some(out)
}

pub fn outcomes(state: &GameState, pov: i32) -> Vec<f32> {
    let mut x = Vec::new();
    for p in [pov, if pov == 1 { 2 } else { 1 }] {
        if let Some(t) = state.tribes.get(&p) {
            x.extend([
                t.cities.len() as f32 / 5.0,
                t.units.len() as f32 / 10.0,
                t.stars as f32 / 30.0,
                polyfish::functions::get_tribe_spt(state, t) as f32 / 20.0,
                t.units.iter().map(|u| u.health as f32).sum::<f32>() / 100.0,
                state.tiles.values().filter(|v| v.owner == p).count() as f32 / BOARD as f32,
            ]);
        } else {
            x.extend([0.0; 6]);
        }
    }
    x
}
