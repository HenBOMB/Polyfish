use crate::coords::Coords;
use crate::functions::{
    calculate_combat_preview, get_adjacent_indices, get_city_at, get_structure_at,
};
use crate::game::Game;
use crate::moves::Move;
use crate::settings::get_structure_setting;
use crate::types::{
    AbilityType, CityRewardType, ModeType, MoveType, SkillType, StructureType, TechnologyType,
    TerrainType, UnitType,
};

/// Combat role used for army-composition scoring: a Frontline screen absorbs
/// hits, Ranged deals damage from behind it, Mobile units hit and run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitRole {
    Frontline,
    Ranged,
    Mobile,
    Other,
}

fn unit_role(unit_type: UnitType) -> UnitRole {
    match unit_type {
        UnitType::Warrior
        | UnitType::Defender
        | UnitType::Swordsman
        | UnitType::Giant
        | UnitType::Juggernaut
        | UnitType::Crab
        | UnitType::Kiton
        | UnitType::Polytaur
        | UnitType::Mantis
        | UnitType::Doomux
        | UnitType::Segment => UnitRole::Frontline,

        UnitType::Archer
        | UnitType::Catapult
        | UnitType::Tridention
        | UnitType::Exida
        | UnitType::Bomber
        | UnitType::Scoutship
        | UnitType::FireDragon => UnitRole::Ranged,

        UnitType::Rider
        | UnitType::Knight
        | UnitType::Amphibian
        | UnitType::Hexapod
        | UnitType::Rammership
        | UnitType::BabyDragon
        | UnitType::Raychi
        | UnitType::Moth => UnitRole::Mobile,

        _ => UnitRole::Other,
    }
}

/// Summon: weight on the unit's meta value, plus the composition bonuses that
/// pair a screen with ranged damage and reward mobility once roads exist.
const SUMMON_QUALITY_W: f32 = 10.0;
const SUMMON_SCREEN_BONUS: f32 = 8.0;
const SUMMON_RANGED_BONUS: f32 = 6.0;
const SUMMON_MOBILITY_BONUS: f32 = 5.0;

/// Score a move based on heuristics
pub fn score_move(game: &Game, mv: &dyn Move) -> f32 {
    let state = &game.state;
    let move_type = mv.move_type();
    let tribe_id = state.settings.current_player_turn_id;
    let tribe = match state.tribes.get(&tribe_id) {
        Some(t) => t,
        None => return 0.0,
    };

    match move_type {
        MoveType::Reward => score_reward(state, mv),

        MoveType::Capture => {
            // Above the max Attack score (kill + territory = 110): standing on
            // a capturable, banking it beats any trade — measured on replays,
            // units in contested-village fights attacked every turn instead of
            // capturing, costing 2-3 turns on the first city.
            if let Ok(idx) = mv.source_idx() {
                if let Some(s) = get_structure_at(state, idx as i32) {
                    match s.structure_type {
                        StructureType::Ruin => 115.2,
                        StructureType::Village => 115.0,
                        _ => 115.5, // Capital or City
                    }
                } else {
                    // Likely starfish
                    80.0
                }
            } else {
                80.0
            }
        }

        MoveType::Attack => {
            // Fighting should serve territory (take/hold ground, or deny the
            // opponent that), not be picked for its own sake — so a kill/chip
            // scores meaningfully higher when it's on/near contested or
            // capturable ground than when it's a lone skirmish in the open.
            let territory_bonus = if let Ok(target) = mv.target_idx() {
                if is_territory_relevant(state, target as i32, tribe_id) {
                    15.0
                } else {
                    0.0
                }
            } else {
                0.0
            };

            if let (Ok(src), Ok(target)) = (mv.source_idx(), mv.target_idx()) {
                if let Some(preview) = calculate_combat_preview(state, src as i32, target as i32) {
                    if preview.defender_dies {
                        // Must stay below both an actual Capture (100.1) and
                        // stepping onto an enemy city (96.0): killing a defender
                        // helps take/hold ground but must never outrank seizing
                        // the objective itself. Max here is 75 + 15 = 90.
                        75.0 + territory_bonus
                    } else if preview.attacker_dies {
                        // Unforced suicide: attacker perishes without killing the defender.
                        // Strictly penalized below EndTurn (0.0) so the unit holds position,
                        // forces the opponent to spend an attack, and allows allies to assist.
                        -15.0
                    } else if preview.damage_to_defender > 5.0 {
                        50.0 + territory_bonus
                    } else {
                        30.0 + territory_bonus
                    }
                } else {
                    // Infiltration or other special attack
                    30.0 + territory_bonus
                }
            } else {
                30.0 + territory_bonus
            }
        }

        MoveType::Ability => {
            if let Ok(ability) = mv.ability_type() {
                match ability {
                    AbilityType::Promote => 35.0,

                    AbilityType::Explode
                    | AbilityType::Swarm
                    | AbilityType::FreezeArea
                    | AbilityType::Convert => 20.0,

                    AbilityType::Recover => {
                        if let Ok(unit_idx) = mv.source_idx() {
                            if let Some(unit) = state
                                .tribes
                                .get(&state.settings.current_player_turn_id)
                                .and_then(|t| {
                                    t.units.iter().find(|u| u.coords.idx == unit_idx as i32)
                                })
                            {
                                let max_hp = crate::functions::get_unit_max_health(unit) as f32;
                                let current_hp = unit.health as f32;
                                let hp_pct = current_hp / max_hp;

                                if hp_pct < 0.4 {
                                    40.0 // Critical heal
                                } else if hp_pct < 0.9 {
                                    // Safe to heal?
                                    // If in city or mountain (defense bonus), encourages healing
                                    let def_bonus =
                                        crate::functions::get_defense_bonus(state, unit);
                                    if def_bonus > 1.0 { 30.0 } else { 20.0 }
                                } else {
                                    5.0 // Waste of a turn if almost full
                                }
                            } else {
                                20.0
                            }
                        } else {
                            20.0
                        }
                    }

                    AbilityType::Disband => -50.0, // Generally avoid unless desperate

                    AbilityType::BurnForest => 5.0, // Low priority unless contextual

                    AbilityType::Destroy => -10.0, // Risky

                    AbilityType::GrowForest => -5.0, // Generally a waste unless for adjacency

                    AbilityType::ClearForest => {
                        let mut score = -2.0; // Very low base score (lower than EndTurn)
                        let stars = tribe.stars;
                        let has_forestry = crate::settings::technology::has_technology(
                            &tribe.tech_vanilla,
                            crate::types::TechnologyType::Forestry,
                        );

                        if let Ok(target) = mv.target_idx() {
                            // 1. Penalty for destroying resource
                            if let Some(Some(_res)) = state.resources.get(&(target as i32)) {
                                score -= 50.0; // Heavy penalty
                            }

                            // 2. Penalty for wasting potential Lumber Hut site (if we have the tech)
                            // Skip penalty if city is already max targeted level (5)
                            let mut growth_useful = true;
                            if let Some(city) = tribe
                                .cities
                                .iter()
                                .find(|c| c._territory.contains(&(target as i32)))
                            {
                                if city.level >= 5 {
                                    growth_useful = false;
                                }
                            }

                            if has_forestry && growth_useful {
                                score -= 10.0;
                            }

                            // 3. Clustering Penalty: Don't remove forests near potential hub-spots (Sawmills)
                            // If this forest borders an empty tile, see how many other forests/huts also border it.
                            let adj = get_adjacent_indices(state, target as i32, 1);
                            for empty_idx in adj
                                .iter()
                                .filter(|&&idx| get_structure_at(state, idx).is_none())
                            {
                                let neighbors_of_empty = get_adjacent_indices(state, *empty_idx, 1);
                                let existing_prereqs = neighbors_of_empty
                                    .iter()
                                    .filter(|&&n| {
                                        if n == target as i32 {
                                            return false;
                                        } // Don't count ourselves
                                        if crate::functions::get_structure_type_at(state, n)
                                            == Some(StructureType::LumberHut)
                                        {
                                            return true;
                                        }
                                        if let Some(tile) = state.tiles.get(&n) {
                                            if tile.terrain_type
                                                == crate::types::TerrainType::Forest
                                            {
                                                return true;
                                            }
                                        }
                                        false
                                    })
                                    .count();

                                // Penalty per hub-spot we "weaken"
                                score -= (existing_prereqs as f32 + 1.0) * 2.5;
                            }

                            // 4. Strategic bonus: extra star needed for a level-up
                            // ONLY if we are critically short on stars.
                            if stars < 2 {
                                let mut enables_level_up = false;
                                for city in &tribe.cities {
                                    // If clearing gets us to the cost of a Road (2) or Harvest (2)
                                    if stars <= 1 {
                                        let pop_needed =
                                            (city.level + 1).saturating_sub(city.population);

                                        // Scenario A: Enables a 2-star building/harvest
                                        if pop_needed <= 2 {
                                            enables_level_up = true;
                                            break;
                                        }

                                        // Scenario B: Enables a 2-star Road to connect capital (+1 pop)
                                        if pop_needed == 1 && !city.connected_to_capital {
                                            enables_level_up = true;
                                            break;
                                        }
                                    }
                                }
                                if enables_level_up {
                                    score += 10.0; // Moderate priority to enable growth
                                } else {
                                    score += 2.0; // Small desperation boost
                                }
                            } else if stars >= 5 {
                                score -= 10.0; // Don't decimate if we have money
                            }
                        }
                        score
                    }

                    _ => 10.0,
                }
            } else {
                10.0
            }
        }

        MoveType::Summon => {
            if state.settings.turn < 2 {
                return -10.0; // Favor development on turn 1
            }

            // Bumped from 10: capturing 2-3 villages in a game needs more
            // than one warrior, and the army-size rule below (unit_count <
            // city_count + 1) underestimated how army-hungry expansion is.
            let mut score = 15.0;

            // 1. Enemy Proximity: High priority if threatened
            let mut threatened = false;
            for city in &tribe.cities {
                let adj = crate::functions::get_adjacent_indices(state, city.idx, 3);
                if adj
                    .iter()
                    .any(|&idx| crate::functions::get_enemy_at(state, idx, tribe_id).is_some())
                {
                    threatened = true;
                    break;
                }
            }
            if threatened {
                score += 15.0;
            }

            // 2. Army Size relative to territory
            let unit_count = tribe.units.len();
            let city_count = tribe.cities.len();
            if unit_count < city_count + 1 {
                score += 8.0; // Need at least one unit per city + explorer (Total 18.0 < 22.0)
            } else if unit_count > city_count * 2 && !threatened {
                score -= 15.0; // Avoid bloat if safe
            }

            // 3. Unit quality and composition. Without this every affordable
            // unit scores identically: an army wants a screen for its ranged
            // units, ranged behind that screen, and mobility once roads exist.
            if let Ok(u_type) = mv.unit_type() {
                if u_type == UnitType::Giant {
                    score += 15.0;
                }
                score += crate::ai::evaluator::army::UNIT_VALUES.get(u_type) * SUMMON_QUALITY_W;

                let (mut frontline, mut ranged) = (0, 0);
                for u in &tribe.units {
                    match unit_role(u.unit_type) {
                        UnitRole::Frontline => frontline += 1,
                        UnitRole::Ranged => ranged += 1,
                        _ => {}
                    }
                }
                let has_roads = crate::settings::technology::has_technology(
                    &tribe.tech_vanilla,
                    crate::settings::technology::resolve_tech_for_tribe(
                        TechnologyType::Roads,
                        tribe.tribe_type,
                    ),
                );

                match unit_role(u_type) {
                    UnitRole::Frontline if ranged > frontline => score += SUMMON_SCREEN_BONUS,
                    UnitRole::Ranged if frontline > ranged => score += SUMMON_RANGED_BONUS,
                    UnitRole::Mobile if has_roads => score += SUMMON_MOBILITY_BONUS,
                    _ => {}
                }
            }

            score
        }

        MoveType::Build | MoveType::Harvest => {
            let mut score = 22.0;
            let player_id = state.settings.current_player_turn_id;

            // 1. Structure specific logic (Temples, Adjacency, Roads, Clustering)
            if let Ok(s_type) = mv.structure_type() {
                // Temple timing bonus in Perfection mode
                if state.settings.mode == ModeType::Perfection {
                    match s_type {
                        StructureType::Temple
                        | StructureType::ForestTemple
                        | StructureType::MountainTemple
                        | StructureType::WaterTemple => {
                            let turn = state.settings.turn;
                            if turn <= 19 {
                                score += 15.0 + (19 - turn) as f32;
                            } else if turn <= 25 {
                                score += 8.0;
                            }
                        }
                        _ => {}
                    }
                }

                // Adjacency and Roads
                if let Ok(target) = mv.target_idx() {
                    let prereqs: &[StructureType] = match s_type {
                        StructureType::Sawmill => &[StructureType::LumberHut],
                        StructureType::Forge => &[StructureType::Mine],
                        StructureType::Windmill => &[StructureType::Farm],
                        StructureType::Market => &[
                            StructureType::Sawmill,
                            StructureType::Windmill,
                            StructureType::Forge,
                        ],
                        _ => &[],
                    };

                    // Future Adjacency Prediction (Clustering Potential)
                    // If building a prereq, value empty tiles that could host the Hub.
                    // If multiple existing prereqs surround the same empty tile, reward it more.
                    let matching_hub = match s_type {
                        StructureType::LumberHut => Some(StructureType::Sawmill),
                        StructureType::Mine => Some(StructureType::Forge),
                        StructureType::Farm => Some(StructureType::Windmill),
                        _ => None,
                    };

                    if let Some(_hub) = matching_hub {
                        let adj = get_adjacent_indices(state, target as i32, 1);
                        for empty_idx in adj
                            .iter()
                            .filter(|&&idx| get_structure_at(state, idx).is_none())
                        {
                            // How many other prereqs of this type border this empty tile?
                            let neighbors_of_empty = get_adjacent_indices(state, *empty_idx, 1);
                            let existing_prereqs = neighbors_of_empty
                                .iter()
                                .filter(|&&n| {
                                    if n == target as i32 {
                                        return false;
                                    } // Don't count ourselves (we are about to build there)
                                    crate::functions::get_structure_type_at(state, n)
                                        == Some(s_type)
                                })
                                .count();

                            // (Self + others) * weight.
                            // 1 prereq = 2.5 bonus, 2 prereqs = 5.0 bonus, etc.
                            score += (existing_prereqs + 1) as f32 * 2.5;
                        }
                    }

                    if !prereqs.is_empty() {
                        let adj = get_adjacent_indices(state, target as i32, 1);
                        let adj_count = adj
                            .iter()
                            .filter(|&&idx| {
                                if let Some(tile) = state.tiles.get(&idx) {
                                    if tile.owner == player_id {
                                        if let Some(s) = get_structure_at(state, idx) {
                                            return prereqs.contains(&s.structure_type);
                                        }
                                    }
                                }
                                false
                            })
                            .count();

                        match adj_count {
                            0 => {}
                            1 => score -= 2.0,
                            2 => score += 5.0,
                            3 => score += 12.0,
                            _ => score += 18.0,
                        }
                    }

                    if s_type == StructureType::Road {
                        score += score_road(state, target as i32);
                    }
                }
            }

            // 2. Population efficiency scoring (Unified for Build and Harvest)
            if let Ok(target) = mv.target_idx() {
                let mut pop_gain = 0;

                // Determine pop gain for both MoveTypes
                if move_type == MoveType::Harvest {
                    if let Some(Some(res)) = state.resources.get(&(target as i32)) {
                        pop_gain =
                            crate::settings::resources::get_resource_setting(res.resource_type)
                                .reward_pop;
                    } else {
                        pop_gain = 1; // Fallback
                    }
                } else if let Ok(s_type) = mv.structure_type() {
                    pop_gain = get_structure_setting(s_type).reward_pop;

                    match s_type {
                        // Adjacency structures can give population if clustered
                        StructureType::Sawmill
                        | StructureType::Forge
                        | StructureType::Windmill
                        | StructureType::Market => {
                            // Re-calculate adj_count for pop estimation
                            let prereqs: &[StructureType] = match s_type {
                                StructureType::Sawmill => &[StructureType::LumberHut],
                                StructureType::Forge => &[StructureType::Mine],
                                StructureType::Windmill => &[StructureType::Farm],
                                StructureType::Market => &[
                                    StructureType::Sawmill,
                                    StructureType::Windmill,
                                    StructureType::Forge,
                                ],
                                _ => &[],
                            };
                            let adj = get_adjacent_indices(state, target as i32, 1);
                            let adj_count = adj
                                .iter()
                                .filter(|&&idx| {
                                    if let Some(tile) = state.tiles.get(&idx) {
                                        if tile.owner == player_id {
                                            if let Some(s) = get_structure_at(state, idx) {
                                                return prereqs.contains(&s.structure_type);
                                            }
                                        }
                                    }
                                    false
                                })
                                .count();

                            pop_gain = match s_type {
                                StructureType::Forge => adj_count as i32 * 2,
                                _ => adj_count as i32,
                            };
                        }
                        _ => {}
                    }
                }

                if pop_gain > 0 {
                    if let Some(tribe) = state.tribes.get(&player_id) {
                        if let Some(city) = tribe
                            .cities
                            .iter()
                            .find(|c| c._territory.contains(&(target as i32)))
                        {
                            let needed = city.level + 1;
                            let current = city.population;

                            if current + pop_gain < needed {
                                score -= 4.0; // Doesn't finish level
                            } else {
                                // Instant level-up: decisive so completing growth
                                // beats summons/idle steps, scaled by what the new
                                // level unlocks (2: Workshop/Explorer, 3: Walls/
                                // Resources, 4: Pop/Border, 5+: Park/SuperUnit).
                                let milestone = match city.level + 1 {
                                    2 => 4.0,
                                    3 => 3.0,
                                    4 => 3.0,
                                    _ => 6.0,
                                };
                                score += 15.0 + milestone;
                            }
                        }
                    }
                }
            }

            score
        }

        MoveType::Step => {
            // Lowered from 50: a bare step used to outscore even a killing
            // blow (45) and had no pull toward a visible-but-distant village,
            // so wandering toward unexplored (often peripheral) fog was the
            // only differentiated signal. The gradients below give steps a
            // reason to move purposefully instead.
            let mut score = 35.0;
            if let Ok(target_idx) = mv.target_idx() {
                let player_id = state.settings.current_player_turn_id;

                // Prioritize stepping onto capture targets
                if let Some(_tile) = state.tiles.get(&(target_idx as i32)) {
                    if let Some(s) = get_structure_at(state, target_idx as i32) {
                        match s.structure_type {
                            // Lighthouse deliberately excluded: it's permanent and never owned/consumed,
                            // so its actual value (revealing fog) is already priced below via
                            // openness/newly_revealed, which correctly decay once already explored.
                            StructureType::Ruin | StructureType::Village => {
                                // Village becomes a permanent city on capture, and its structure record
                                // is never cleared afterward -- get_city_at is the precise check.
                                if get_city_at(state, target_idx as i32).is_none() {
                                    let only_capital = state
                                        .tribes
                                        .get(&player_id)
                                        .map_or(false, |t| t.cities.len() < 2);
                                    if s.structure_type == StructureType::Ruin && only_capital {
                                        // Ruin discounted before first village is found (commit f39707f9)
                                        score += 43.0 * 0.35;
                                    } else {
                                        score += 43.0;
                                    }
                                }
                            }
                            _ => {
                                // Enemy city/capital: stepping here is the
                                // capture setup for the win-condition tile.
                                // Fixed priority just under an actual Capture
                                // (100.1) and above any attack (<=90), so the
                                // agent seizes the objective instead of
                                if crate::functions::is_enemy_capital(
                                    state,
                                    target_idx as i32,
                                    player_id,
                                ) {
                                    return 99.0;
                                }
                                if crate::functions::is_enemy_city(
                                    state,
                                    target_idx as i32,
                                    player_id,
                                ) {
                                    return 96.0;
                                }
                            }
                        }
                    }

                    let adj = crate::functions::get_adjacent_indices(state, target_idx as i32, 1);

                    // `openness` = fraction of a wider (radius-3) window around
                    // the destination that's still unexplored. Off-map tiles
                    // don't count, so a map corner or a dead-end pocket scores
                    // low here even before it's been visited — there's
                    // fundamentally less left to discover there than in an
                    // open interior region.
                    let openness = regional_openness(state, target_idx as i32, player_id, 3);

                    // Exploration still matters (lighthouses, edge ruins), but
                    // scaled by openness rather than a flat per-tile count —
                    // previously uncapped (up to +16) and reliably pulled units
                    // toward unexplored map edges over contested ground.
                    score += openness * 6.0;

                    // Resources on open, unowned ground are a proxy for a
                    // nearby village — pulls movement toward likely villages
                    // even under FOW, where the explicit gradient below can't
                    // see anything yet. Also scaled by `openness`: a resource
                    // sitting in an already-fully-explored dead end (e.g. a
                    // corner near a lighthouse) has nothing left to discover by
                    // chasing it and shouldn't keep exerting a pull once the
                    // fog around it is gone — otherwise, since Harvest usually
                    // isn't legal there (out of any city's territory), the unit
                    // can perceive the resource forever without ever being able
                    // to resolve it, and ends up oscillating between the 2-3
                    // tiles adjacent to it.
                    let mut resource_bonus = 0.0f32;
                    for &n_idx in &adj {
                        if let Some(tile) = state.tiles.get(&n_idx) {
                            if tile.owner == 0
                                && crate::functions::get_resource_at(state, n_idx).is_some()
                            {
                                resource_bonus += 2.0;
                            }
                        }
                    }
                    score += resource_bonus.min(6.0) * openness;

                    let map_size = state.map_size();
                    let target_coords = Coords::from_index(target_idx as i32, map_size);
                    if let Ok(src_idx) = mv.source_idx() {
                        let src_coords = Coords::from_index(src_idx as i32, map_size);

                        // Prefer steps that actually reveal fog over sidesteps that
                        // make equal progress toward a village or resource.
                        let newly_revealed = count_newly_revealed_by_step(
                            state,
                            player_id,
                            src_idx as i32,
                            target_idx as i32,
                        );
                        score += newly_revealed as f32 * 4.0;

                        // Bonus for moving closer to the nearest explored, uncaptured village/ruin.
                        // Flat bonus if closing distance; additional urgency as target is approached.
                        if let Some((nearest_coords, src_dist)) =
                            nearest_visible_capturable(state, player_id, src_coords)
                        {
                            let dest_dist = nearest_coords.distance_to(&target_coords);
                            if dest_dist < src_dist {
                                score += 20.0;
                            }
                            score += (12.0 - 2.0 * dest_dist as f32).max(0.0);
                        }
                    }

                    // Mild center-of-map pull — controlling the center
                    // controls tempo, and this stops wandering from
                    // defaulting toward the (often less contested) edges.
                    let center_dist = map_center_distance(state, target_coords);
                    score += (6.0 - center_dist as f32).max(0.0);
                }
            }
            score
        }

        MoveType::Research => {
            if let Ok(tech) = mv.tech_type() {
                let player_id = state.settings.current_player_turn_id;
                let utility =
                    crate::ai::evaluator::research::evaluate_tech_utility(state, player_id, tech);

                if utility == f32::NEG_INFINITY {
                    return f32::NEG_INFINITY;
                }
                if utility < 0.0 {
                    return utility;
                }

                // Map utility into 8-18 range:
                //   utility of 0 -> 10.0
                //   utility of +8 or more -> 18.0 (above build/harvest at 22 is too aggressive)
                let base = 8.0 + (utility.min(8.0) + 2.0);

                // "Buy before capture" bonus:
                // If any of our units are sitting on an uncaptured village,
                // tech cost will go up after we capture. Research now!
                let has_village_opportunity = if let Some(tribe) = state.tribes.get(&player_id) {
                    tribe.units.iter().any(|unit| {
                        let idx = unit.coords.idx;
                        if let Some(tile) = state.tiles.get(&idx) {
                            if tile.owner != player_id {
                                if let Some(s) = get_structure_at(state, idx) {
                                    return s.structure_type == StructureType::Village;
                                }
                            }
                        }
                        false
                    })
                } else {
                    false
                };

                if has_village_opportunity {
                    base + 5.0 // Push above build/harvest (22.0) to encourage buying first
                } else {
                    base
                }
            } else {
                5.0
            }
        }

        MoveType::EndTurn => 0.0,
        MoveType::Resign => -100.0,
        _ => 5.0,
    }
}

/// Score reward moves contextually based on game situation.
/// Rewards are always highest priority (200+ range), but this
/// differentiates WHICH reward to prefer per slot.
fn score_reward(state: &crate::states::GameState, mv: &dyn Move) -> f32 {
    let base = 200.0;
    let reward = match mv.reward_type() {
        Ok(r) => r,
        Err(_) => return base,
    };

    let player_id = state.settings.current_player_turn_id;
    let is_perfection = state.settings.mode == ModeType::Perfection;

    match reward {
        // --- Slot 1: Explorer vs Workshop ---
        CityRewardType::Workshop => {
            // Safe best: +1 SPT is always valuable
            base + 10.0
        }
        CityRewardType::Explorer => {
            if state.settings.turn <= 1 {
                // Not best on first turn — little fog to clear
                base + 3.0
            } else {
                // Decent for multi-tribe maps (discovery stars)
                let tribe_count = state.tribes.len() as f32;
                base + 5.0 + tribe_count // More tribes = more discovery bonus
            }
        }

        // --- Slot 2: Walls vs Resources ---
        CityRewardType::CityWall => {
            // Preferred if enemies are nearby
            let city_idx = mv.target_idx().unwrap_or(0) as i32;
            let adj = get_adjacent_indices(state, city_idx, 1);
            let enemies_nearby = adj
                .iter()
                .any(|&idx| crate::functions::get_enemy_at(state, idx, player_id).is_some());

            if enemies_nearby {
                base + 12.0 // Strong preference when threatened
            } else {
                base + 4.0 // Low priority if safe
            }
        }
        CityRewardType::Resources => {
            // +5 stars is great early game when economy is tight
            if state.settings.turn <= 5 {
                base + 9.0
            } else {
                base + 6.0
            }
        }

        // --- Slot 3: PopGrowth vs BorderGrowth ---
        CityRewardType::PopGrowth => {
            // Consistent fallback: +3 population advances city toward next level
            base + 8.0
        }
        CityRewardType::BorderGrowth => {
            // Border growth expands territory from 3x3 (radius 1) to 5x5 (radius 2).
            // Value is determined by whether the expansion claims new, unowned land and resources.
            // Note: In Polytopia, claim_territory only claims unowned tiles (tile.owner == 0);
            // tiles owned by enemy players cannot be claimed by Border Growth.
            let city_idx = mv.target_idx().unwrap_or(0) as i32;
            let mut valuable_tiles = 0;
            let adj_ring = get_adjacent_indices(state, city_idx, 2);

            for &tile_idx in &adj_ring {
                if let Some(tile) = state.tiles.get(&tile_idx) {
                    if tile.owner == 0 {
                        valuable_tiles += 1;
                        if crate::functions::get_resource_at(state, tile_idx).is_some() {
                            valuable_tiles += 2;
                        }
                        if tile.terrain_type == TerrainType::Forest {
                            valuable_tiles += 1;
                        }
                    }
                }
            }

            // In competitive Polytopia, if expanding borders claims >= 3 productive/unowned tiles,
            // Border Growth is overwhelmingly preferred over a flat +3 population.
            if valuable_tiles >= 3 {
                base + 10.0 // Wins over PopGrowth (+8.0)
            } else {
                base + 5.0  // Hemmed in / empty: PopGrowth (+8.0) is superior
            }
        }

        // --- Slot 4+: Park vs SuperUnit ---
        CityRewardType::Park => {
            if is_perfection {
                // Always choose Park in Perfection — +250 score is massive
                base + 20.0
            } else {
                // In Domination, Park is +1 SPT but no tactical advantage
                base + 5.0
            }
        }
        CityRewardType::SuperUnit => {
            if is_perfection {
                // In Perfection, super unit matters less than score
                base + 8.0
            } else {
                // In Domination, super unit is game-changing
                base + 18.0
            }
        }

        _ => base,
    }
}

/// Score a road placement based on how well it connects cities.
/// Returns a bonus/penalty relative to the base Build score.
fn score_road(state: &crate::states::GameState, tile_idx: i32) -> f32 {
    let player_id = state.settings.current_player_turn_id;
    let map_size = state.map_size();
    let road_pos = Coords::from_index(tile_idx, map_size);

    // Gather our cities and their positions
    let tribe = match state.tribes.get(&player_id) {
        Some(t) => t,
        None => return 0.0,
    };

    let cities: Vec<(Coords, bool)> = tribe
        .cities
        .iter()
        .map(|c| (Coords::from_index(c.idx, map_size), c.connected_to_capital))
        .collect();

    if cities.len() < 2 {
        return -3.0; // Only 1 city — roads are not useful yet
    }

    let adj = get_adjacent_indices(state, tile_idx, 1);

    // Check adjacency context
    let adj_to_road = adj.iter().any(|&idx| {
        state
            .tiles
            .get(&idx)
            .map_or(false, |t| t.owner == player_id && t.has_road)
    });

    let adj_to_city = adj
        .iter()
        .any(|&idx| tribe.cities.iter().any(|c| c.idx == idx));

    // Find the best city pair this road could help connect
    let mut best_score: f32 = -3.0;

    for (i, (city_a, connected_a)) in cities.iter().enumerate() {
        for (city_b, connected_b) in cities.iter().skip(i + 1) {
            // Most valuable: connecting an unconnected city to the capital
            let connection_bonus = if *connected_a != *connected_b {
                8.0 // One connected, one not — this road helps connect them
            } else if !*connected_a && !*connected_b {
                4.0 // Neither connected — still useful
            } else {
                1.0 // Both already connected — lower priority
            };

            let city_dist = city_a.distance_to(city_b);
            if city_dist == 0 {
                continue;
            }

            // Check if this road tile lies roughly on the path between the two cities
            // If dist(A, road) + dist(road, B) is close to dist(A, B), it's on-path
            let dist_a = road_pos.distance_to(city_a);
            let dist_b = road_pos.distance_to(city_b);
            let detour = (dist_a + dist_b) - city_dist;

            if detour <= 1 {
                // On or very near the shortest path
                let path_score = connection_bonus + 5.0 - (city_dist as f32 * 0.2).min(4.0);
                best_score = best_score.max(path_score);
            } else if detour <= 3 {
                // Slightly off path but still reasonable
                let path_score = connection_bonus + 1.0;
                best_score = best_score.max(path_score);
            }
        }
    }

    // Bonus for extending an existing road chain
    if adj_to_road {
        best_score += 2.0;
    }
    // Bonus for being adjacent to a city (starting or ending a connection)
    if adj_to_city {
        best_score += 3.0;
    }

    best_score
}

/// True when fighting at `target_idx` serves territory — on/adjacent to an
/// uncaptured village/ruin, or on/adjacent to our own territory — rather than
/// being a skirmish for its own sake on open, uncontested ground.
fn is_territory_relevant(state: &crate::states::GameState, target_idx: i32, tribe_id: i32) -> bool {
    let adj = get_adjacent_indices(state, target_idx, 1);
    for idx in std::iter::once(target_idx).chain(adj) {
        if crate::functions::is_in_own_territory(state, idx, tribe_id) {
            return true;
        }
        if let Some(s) = get_structure_at(state, idx) {
            if matches!(
                s.structure_type,
                StructureType::Village | StructureType::Ruin
            ) {
                return true;
            }
        }
    }
    false
}

/// Returns (Coords, dist) to the nearest visible unclaimed Village/Ruin for `tribe_id`,
/// or None if none. Returns coordinates for progress comparison across positions.
/// Full scan; called once per Step at MCTS root.
fn nearest_visible_capturable(
    state: &crate::states::GameState,
    tribe_id: i32,
    from: Coords,
) -> Option<(Coords, i32)> {
    let map_size = state.map_size();
    let mut best: Option<(Coords, i32)> = None;
    let only_capital = state
        .tribes
        .get(&tribe_id)
        .map_or(false, |t| t.cities.len() < 2);

    for (&idx, structure) in state.structures.iter() {
        let Some(s) = structure else { continue };
        if !matches!(
            s.structure_type,
            StructureType::Village | StructureType::Ruin
        ) {
            continue;
        }
        let Some(tile) = state.tiles.get(&idx) else {
            continue;
        };
        if tile.owner != 0 || !tile.explorers.contains(&tribe_id) {
            continue;
        }
        // If a city exists here, it is already captured (founding Village record remains)
        if get_city_at(state, idx).is_some() {
            continue;
        }
        let coords = Coords::from_index(idx, map_size);
        let mut dist = coords.distance_to(&from);
        if only_capital && s.structure_type == StructureType::Ruin {
            // Before first village capture, penalize Ruin effective distance so
            // an uncaptured Village within reach is prioritized over a Ruin (commit f39707f9)
            dist = (dist as f32 / 0.35).round() as i32;
        }
        if best.map_or(true, |(_, b)| dist < b) {
            best = Some((coords, dist));
        }
    }
    best
}

/// Fraction (0.0-1.0) of a `radius`-tile window around `target_idx` that is
/// still unexplored by `player_id`. Off-map tiles are excluded from the
/// unexplored count but NOT from the denominator (a fixed `(2*radius+1)^2 -
/// 1`), so a map corner or dead-end pocket scores lower than an open interior
/// region even when 100% of its (smaller) on-map surroundings are unexplored
/// — there is fundamentally less of the map left to discover there.
fn regional_openness(
    state: &crate::states::GameState,
    target_idx: i32,
    player_id: i32,
    radius: i32,
) -> f32 {
    let map_size = state.map_size();
    let coords = Coords::from_index(target_idx, map_size);
    let window = (2 * radius + 1) * (2 * radius + 1) - 1;
    if window <= 0 {
        return 0.0;
    }
    let mut unexplored = 0;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = coords.x + dx;
            let ny = coords.y + dy;
            if nx < 0 || nx >= map_size || ny < 0 || ny >= map_size {
                continue; // Off-map: not discoverable, doesn't count toward openness.
            }
            let n_idx = ny * map_size + nx;
            if let Some(tile) = state.tiles.get(&n_idx) {
                if !tile.explorers.contains(&player_id) {
                    unexplored += 1;
                }
            }
        }
    }
    (unexplored as f32 / window as f32).clamp(0.0, 1.0)
}

fn unit_vision_range(
    state: &crate::states::GameState,
    unit: &crate::states::UnitState,
    at_idx: i32,
) -> i32 {
    if crate::functions::has_skill(unit, SkillType::Scout)
        || state
            .tiles
            .get(&at_idx)
            .map_or(false, |t| t.terrain_type == TerrainType::Mountain)
    {
        2
    } else {
        1
    }
}

/// How many unexplored tiles the unit would reveal by stepping to `dest_idx`:
/// unexplored tiles within its vision range at the destination. Exploration
/// (`tile.explorers`) is permanent, so anything currently seen by other units
/// is already explored — no full-map visibility diff needed. That matters
/// because heuristic MCTS runs this for every Step candidate at every node
/// expansion and rollout ply; the old two-full-visibility-set version
/// dominated the entire search's CPU profile.
fn count_newly_revealed_by_step(
    state: &crate::states::GameState,
    player_id: i32,
    src_idx: i32,
    dest_idx: i32,
) -> i32 {
    if !state.settings._fow {
        return 0;
    }
    let Some(tribe) = state.tribes.get(&player_id) else {
        return 0;
    };
    let Some(unit) = tribe.units.iter().find(|u| u.coords.idx == src_idx) else {
        return 0;
    };
    let range = unit_vision_range(state, unit, dest_idx);

    let mut revealed = 0;
    for idx in std::iter::once(dest_idx).chain(get_adjacent_indices(state, dest_idx, range)) {
        if let Some(tile) = state.tiles.get(&idx) {
            if !tile.explorers.contains(&player_id) {
                revealed += 1;
            }
        }
    }
    revealed
}

/// Manhattan distance from `from` to the map's center tile. Used to give a
/// mild pull toward contested/central ground rather than defaulting toward
/// the map edges (which is where the uncapped fog-reveal bonus used to push
/// units by itself).
fn map_center_distance(state: &crate::states::GameState, from: Coords) -> i32 {
    let map_size = state.map_size();
    let center = Coords::from_xy(map_size / 2, map_size / 2, map_size);
    center.distance_to(&from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::units::summon_unit;
    use crate::game::Game;
    use crate::moves::{EndTurnMove, StepMove};
    use crate::states::{ResourceState, TileState, TribeState};
    use crate::types::{ResourceType, TribeType, UnitType};

    #[test]
    fn test_basic_ordering() {
        let game = Game::new();
        let end_turn = EndTurnMove;

        // This is just a compilation test of the logic for now
        // Real testing would require a populated game state
        assert!(score_move(&game, &end_turn) == 0.0);
    }

    #[test]
    fn step_toward_fog_scores_above_sidestep_with_equal_resource_progress() {
        let mut state = crate::states::GameState::default();
        state.settings.size = 11;
        state.settings._fow = true;
        let player_id = 1;
        state.settings.current_player_turn_id = player_id;

        let mut tribe = TribeState::default();
        tribe.id = player_id;
        tribe.tribe_type = TribeType::Imperius;
        state.tribes.insert(player_id, tribe);

        for i in 0..121 {
            let mut tile = TileState::default();
            tile.terrain_type = TerrainType::Field;
            tile.explorers.insert(player_id);
            state.tiles.insert(i, tile);
        }

        // Hide a pocket west of (4,5) so stepping there reveals fog; (5,6) does not.
        for x in 0..3 {
            for y in 4..7 {
                let idx = y * 11 + x;
                state
                    .tiles
                    .get_mut(&idx)
                    .unwrap()
                    .explorers
                    .remove(&player_id);
            }
        }

        let unit_idx = 5 * 11 + 5;
        let toward_fog = 4 * 11 + 5;
        let sideways = 5 * 11 + 6;
        let fruit_idx = 4 * 11 + 6;

        state.resources.insert(
            fruit_idx,
            Some(ResourceState {
                resource_type: ResourceType::Fruit,
            }),
        );

        let _ = summon_unit(&mut state, UnitType::Warrior, unit_idx, false, false);
        let game = Game { state };

        let toward = StepMove::new(unit_idx, toward_fog);
        let side = StepMove::new(unit_idx, sideways);

        let src_coords = Coords::from_index(unit_idx, 11);
        let fruit_coords = Coords::from_index(fruit_idx, 11);
        let src_dist = src_coords.distance_to(&fruit_coords);
        let toward_dist = Coords::from_index(toward_fog, 11).distance_to(&fruit_coords);
        let side_dist = Coords::from_index(sideways, 11).distance_to(&fruit_coords);
        assert_eq!(src_dist - toward_dist, 1);
        assert_eq!(src_dist - side_dist, 1);

        let toward_score = score_move(&game, &toward);
        let side_score = score_move(&game, &side);

        assert!(
            toward_score > side_score,
            "toward fog ({toward_score}) should beat sidestep ({side_score})"
        );
    }

    /// Teacher behaviour probe: the zero-search greedy agent (the self-play
    /// teacher) against itself on fixed seeds, reporting the EXP_ELO_001
    /// metrics. Measurement tool, not an assertion — `--ignored`.
    #[test]
    #[ignore]
    fn greedy_teacher_behaviour_probe() {
        use crate::ai::evaluator::army::assess_unit_power;
        use crate::ai::heuristic_mcts::GreedyHeuristicAgent;
        use crate::mapgen::{MapGenSettings, generate};
        use crate::types::{MapSize, MapType, ModeType};

        const GAMES: i64 = 64;
        const MAX_TURNS: i32 = 30;
        const SAMPLE_TURN: i32 = 12;
        const CITY_TURN: i32 = 13;

        let agent = GreedyHeuristicAgent::new();
        let mut n = 0.0f32;
        let (mut cities12, mut units12, mut army12, mut techs12, mut spt12) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut front12, mut ranged12, mut mobile12, mut cover12) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut third_city = 0.0f32;
        let mut city_n = 0.0f32;
        let (mut techs_end, mut army_end, mut score_end, mut end_n) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        for seed in 0..GAMES {
            let mut game = Game::new();
            game.state = generate(MapGenSettings {
                size: MapSize::Tiny,
                map_type: MapType::Drylands,
                tribes: vec![TribeType::Imperius, TribeType::Bardur],
                seed,
                ..Default::default()
            });
            game.state.settings.mode = ModeType::Domination;
            game.state.settings.max_turns = MAX_TURNS;
            game.post_load();

            let mut done: std::collections::HashSet<i32> = std::collections::HashSet::new();
            let mut steps = 0;
            while !crate::functions::is_game_over(&game.state) && steps < 20000 {
                let turn = game.state.settings.turn;
                if (turn == SAMPLE_TURN || turn == CITY_TURN) && done.insert(turn) {
                    let ids: Vec<i32> = game.state.tribes.keys().copied().collect();
                    for id in ids {
                        let tribe = &game.state.tribes[&id];
                        if turn == CITY_TURN {
                            city_n += 1.0;
                            if tribe.cities.len() >= 3 {
                                third_city += 1.0;
                            }
                            continue;
                        }
                        n += 1.0;
                        cities12 += tribe.cities.len() as f32;
                        units12 += tribe.units.len() as f32;
                        techs12 +=
                            tribe.tech_vanilla.iter().filter(|t| t.discovered).count() as f32;
                        spt12 += crate::functions::get_tribe_spt(&game.state, tribe) as f32;
                        for u in &tribe.units {
                            army12 += assess_unit_power(&game.state, u);
                            if crate::functions::get_defense_bonus(&game.state, u) > 1.0 {
                                cover12 += 1.0;
                            }
                            match unit_role(u.unit_type) {
                                UnitRole::Frontline => front12 += 1.0,
                                UnitRole::Ranged => ranged12 += 1.0,
                                UnitRole::Mobile => mobile12 += 1.0,
                                UnitRole::Other => {}
                            }
                        }
                    }
                }
                let Some(mv) = agent.select_move(&mut game) else {
                    break;
                };
                game.play_generated(mv.as_ref());
                steps += 1;
            }

            let ids: Vec<i32> = game.state.tribes.keys().copied().collect();
            for id in ids {
                let tribe = &game.state.tribes[&id];
                end_n += 1.0;
                techs_end += tribe.tech_vanilla.iter().filter(|t| t.discovered).count() as f32;
                army_end += tribe
                    .units
                    .iter()
                    .map(|u| assess_unit_power(&game.state, u))
                    .sum::<f32>();
                score_end += tribe.score as f32;
            }
        }

        println!("PROBE games={GAMES} seats@t12={n} seats@t13={city_n}");
        println!(
            "t12: cities={:.2} units={:.2} army={:.2} techs={:.2} spt={:.2} cover_frac={:.3}",
            cities12 / n,
            units12 / n,
            army12 / n,
            techs12 / n,
            spt12 / n,
            cover12 / units12.max(1.0)
        );
        println!(
            "t12 roles: frontline={:.2} ranged={:.2} mobile={:.2}",
            front12 / n,
            ranged12 / n,
            mobile12 / n
        );
        println!("t13: third_city_rate={:.3}", third_city / city_n.max(1.0));
        println!(
            "end: techs={:.2} army={:.2} score={:.0}",
            techs_end / end_n,
            army_end / end_n,
            score_end / end_n
        );
    }

    fn explored_field_state(player_id: i32) -> crate::states::GameState {
        let mut state = crate::states::GameState::default();
        state.settings.size = 11;
        state.settings._fow = true;
        state.settings.current_player_turn_id = player_id;
        let mut tribe = TribeState::default();
        tribe.id = player_id;
        tribe.tribe_type = TribeType::Imperius;
        state.tribes.insert(player_id, tribe);
        for i in 0..121 {
            let mut tile = TileState::default();
            tile.terrain_type = TerrainType::Field;
            tile.explorers.insert(player_id);
            state.tiles.insert(i, tile);
        }
        state
    }

    /// Regression for the ownership-blind capture bonus: a city's tile
    /// permanently retains its founding `Village` structure record (never
    /// cleared by `capture_city`), so stepping onto an ALREADY-OWNED city
    /// must not collect the fresh-village +43.
    #[test]
    fn step_onto_own_city_does_not_repay_the_capture_bonus() {
        let player_id = 1;
        let mut state = explored_field_state(player_id);
        let capital_idx = 5 * 11 + 5;
        let unit_idx = 5 * 11 + 4;

        state.structures.insert(
            capital_idx,
            Some(crate::states::StructureState {
                structure_type: StructureType::Village,
                level: 1,
                founded: 0,
            }),
        );
        state.tiles.get_mut(&capital_idx).unwrap().owner = player_id;
        state.tiles.get_mut(&capital_idx).unwrap().capital_of = player_id;
        state.tribes.get_mut(&player_id).unwrap().cities.push(crate::states::CityState {
            idx: capital_idx,
            owner: player_id,
            ..Default::default()
        });
        let _ = summon_unit(&mut state, UnitType::Warrior, unit_idx, false, false);
        let game = Game { state };

        let onto_capital = StepMove::new(unit_idx, capital_idx);
        let score = score_move(&game, &onto_capital);

        // Sideways step onto a bare, structure-less field tile at the same
        // distance -- an exact same-terrain baseline with no capture bonus
        // in play, so the two should land within the small openness/center
        // wobble of each other, not 43 points apart.
        let sideways_idx = 4 * 11 + 4;
        let sideways = StepMove::new(unit_idx, sideways_idx);
        let baseline = score_move(&game, &sideways);

        assert!(
            (score - baseline).abs() < 10.0,
            "stepping onto an already-owned city ({score}) must not outscore a bare tile \
             ({baseline}) by anything close to the +43 capture bonus"
        );
    }

    /// The fix must not break the legitimate case: an unowned, uncaptured
    /// Village still pays the capture-approach bonus.
    #[test]
    fn step_onto_uncaptured_village_still_gets_the_capture_bonus() {
        let player_id = 1;
        let mut state = explored_field_state(player_id);
        let village_idx = 5 * 11 + 5;
        let unit_idx = 5 * 11 + 4;

        state.structures.insert(
            village_idx,
            Some(crate::states::StructureState {
                structure_type: StructureType::Village,
                level: 0,
                founded: 0,
            }),
        );
        let _ = summon_unit(&mut state, UnitType::Warrior, unit_idx, false, false);
        let game = Game { state };

        let onto_village = StepMove::new(unit_idx, village_idx);
        let score = score_move(&game, &onto_village);

        let sideways_idx = 4 * 11 + 4;
        let sideways = StepMove::new(unit_idx, sideways_idx);
        let baseline = score_move(&game, &sideways);

        assert!(
            score - baseline > 30.0,
            "stepping onto a real, uncaptured village ({score}) must still clear a bare tile \
             ({baseline}) by roughly the +43 capture bonus"
        );
    }

    /// The subtle case the fix targets specifically: border growth can set
    /// `tile.owner` on a village tile before the village is ever actually
    /// captured (capture_city is the only thing that creates the CityState).
    /// Gating on `tile.owner` alone would wrongly zero this out; get_city_at
    /// must not.
    #[test]
    fn step_onto_owned_but_uncaptured_village_still_gets_the_bonus() {
        let player_id = 1;
        let mut state = explored_field_state(player_id);
        let village_idx = 5 * 11 + 5;
        let unit_idx = 5 * 11 + 4;

        state.structures.insert(
            village_idx,
            Some(crate::states::StructureState {
                structure_type: StructureType::Village,
                level: 0,
                founded: 0,
            }),
        );
        // Border growth from a nearby city claimed this tile, but nobody
        // has captured the village sitting on it -- no CityState exists.
        state.tiles.get_mut(&village_idx).unwrap().owner = player_id;
        let _ = summon_unit(&mut state, UnitType::Warrior, unit_idx, false, false);
        let game = Game { state };

        let onto_village = StepMove::new(unit_idx, village_idx);
        let score = score_move(&game, &onto_village);

        let sideways_idx = 4 * 11 + 4;
        let sideways = StepMove::new(unit_idx, sideways_idx);
        let baseline = score_move(&game, &sideways);

        assert!(
            score - baseline > 30.0,
            "a village merely inside our border (not yet captured, no city) ({score}) must \
             still clear a bare tile ({baseline}) by roughly the +43 capture bonus"
        );
    }

    /// Lighthouse is permanent and never owned/consumed -- it must not pay
    /// the flat capture bonus at all (its value comes from openness/reveal
    /// terms only, which correctly decay once already explored).
    #[test]
    fn step_onto_lighthouse_does_not_get_the_flat_capture_bonus() {
        let player_id = 1;
        let mut state = explored_field_state(player_id);
        let lighthouse_idx = 5 * 11 + 5;
        let unit_idx = 5 * 11 + 4;

        state.structures.insert(
            lighthouse_idx,
            Some(crate::states::StructureState {
                structure_type: StructureType::Lighthouse,
                level: 0,
                founded: 0,
            }),
        );
        let _ = summon_unit(&mut state, UnitType::Warrior, unit_idx, false, false);
        let game = Game { state };

        let onto_lighthouse = StepMove::new(unit_idx, lighthouse_idx);
        let score = score_move(&game, &onto_lighthouse);

        let sideways_idx = 4 * 11 + 4;
        let sideways = StepMove::new(unit_idx, sideways_idx);
        let baseline = score_move(&game, &sideways);

        assert!(
            (score - baseline).abs() < 10.0,
            "stepping onto a Lighthouse in an already fully-explored map ({score}) must not \
             outscore a bare tile ({baseline}) by anything close to the +43 capture bonus"
        );
    }
}
