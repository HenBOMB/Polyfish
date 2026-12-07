use super::analysis::{Analysis, MISSING};
use crate::Game;
use crate::functions::{get_defense_bonus, get_unit_attack, get_unit_defense, get_unit_max_health};
use crate::moves::Move;
use crate::settings::{get_unit_setting, technology::has_technology};
use crate::states::UnitState;
use crate::types::{MoveType, SkillType, StructureType, TechnologyType, TerrainType, UnitType};

fn targets(analysis: &Analysis, source: usize) -> [usize; 8] {
    let mut result = [MISSING; 8];
    let size = analysis.size;
    if size == 0 || source >= analysis.cells.len() {
        return result;
    }
    let (x, y) = (source % size, source / size);
    for row in y.saturating_sub(4)..=(y + 4).min(size - 1) {
        for col in x.saturating_sub(4)..=(x + 4).min(size - 1) {
            let idx = row * size + col;
            let cell = analysis.cells[idx];
            if !cell.known || cell.unit.is_none_or(|u| u.owner == analysis.player) {
                continue;
            }
            let key = (analysis.distance(source, idx), idx);
            if let Some(slot) = result
                .iter()
                .position(|&old| old == MISSING || key < (analysis.distance(source, old), old))
            {
                for i in (slot + 1..8).rev() {
                    result[i] = result[i - 1];
                }
                result[slot] = idx;
            }
        }
    }
    result
}

fn projected_kill(analysis: &Analysis, idx: usize) -> bool {
    let enemy = analysis.cells[idx].unit.unwrap();
    let cell = analysis.cells[idx];
    if matches!(enemy.kind, UnitType::Centipede | UnitType::Segment) {
        return false;
    }
    let setting = get_unit_setting(enemy.kind);
    let bonus = if cell.structure == Some(StructureType::Village)
        && setting.skills.contains(&SkillType::Fortify)
    {
        4.0
    } else if matches!(cell.terrain, TerrainType::Forest | TerrainType::Mountain) {
        1.5
    } else {
        1.0
    };
    let knight = get_unit_setting(UnitType::Knight);
    crate::actions::units::calculate_combat(
        knight.attack,
        knight.health,
        knight.health,
        setting.defense,
        enemy.health,
        setting.health + if enemy.veteran { 5.0 } else { 0.0 },
        bonus,
    )
    .attack_damage
        >= enemy.health
}

pub(super) fn land(analysis: &Analysis, idx: usize) -> bool {
    analysis.cells[idx].known
        && matches!(
            analysis.cells[idx].terrain,
            TerrainType::Field | TerrainType::Forest
        )
        && analysis.cells[idx].structure != Some(StructureType::Port)
}

fn projected_chain(
    analysis: &Analysis,
    choices: &[usize; 8],
    killable: u8,
    from: usize,
    used: u8,
    depth: u8,
) -> u8 {
    if depth == 3 {
        return 0;
    }
    let mut best = 0;
    let mut branches = 0;
    for (slot, &idx) in choices.iter().enumerate() {
        if idx == MISSING
            || used & (1 << slot) != 0
            || analysis.distance(from, idx) != 1
            || !land(analysis, idx)
            || killable & (1 << slot) == 0
        {
            continue;
        }
        best = best.max(
            1 + projected_chain(
                analysis,
                choices,
                killable,
                idx,
                used | (1 << slot),
                depth + 1,
            ),
        );
        branches += 1;
        if branches == 2 || best == 3 - depth {
            break;
        }
    }
    best
}

pub(super) fn opportunity(analysis: &Analysis, source: usize) -> u8 {
    if source >= analysis.cells.len() || !land(analysis, source) {
        return 0;
    }
    let choices = targets(analysis, source);
    let mut killable = 0u8;
    for (slot, &idx) in choices.iter().enumerate() {
        if idx != MISSING && land(analysis, idx) && projected_kill(analysis, idx) {
            killable |= 1 << slot;
        }
    }
    if killable.count_ones() < 2 {
        return 0;
    }
    // Recruitment needs an accessible cluster, rather than a distance-only promise.
    let mut queue = [(MISSING, 0u8); 49];
    queue[0] = (source, 0);
    let (mut head, mut tail, mut best) = (0, 1, 0);
    while head < tail {
        let (from, distance) = queue[head];
        head += 1;
        best = best.max(projected_chain(analysis, &choices, killable, from, 0, 0));
        if best == 3 {
            return best;
        }
        let stopped = distance > 0
            && (analysis.cells[from].terrain == TerrainType::Forest
                || analysis.neighbors[from].iter().any(|&idx| {
                    idx != MISSING
                        && analysis.cells[idx]
                            .unit
                            .is_some_and(|u| u.owner != analysis.player)
                }));
        if distance == 3 || stopped {
            continue;
        }
        for idx in analysis.neighbors[from] {
            if idx == MISSING
                || !land(analysis, idx)
                || analysis.cells[idx].unit.is_some()
                || queue[..tail].iter().any(|&(old, _)| old == idx)
                || tail == queue.len()
            {
                continue;
            }
            queue[tail] = (idx, distance + 1);
            tail += 1;
        }
    }
    if best >= 2 { best } else { 0 }
}

fn exact_kill(view: &Game, attacker: &UnitState, target: usize) -> bool {
    let Some(defender) = crate::functions::get_enemy_at(&view.state, target as i32, attacker.owner)
    else {
        return false;
    };
    defender.child_unit_idx.is_none()
        && defender.parent_unit_idx.is_none()
        && !crate::functions::is_at_peace(&view.state, attacker.owner, defender.owner)
        && crate::actions::units::calculate_combat(
            get_unit_attack(&view.state, attacker),
            attacker.health,
            get_unit_max_health(attacker),
            get_unit_defense(defender),
            defender.health,
            get_unit_max_health(defender),
            get_defense_bonus(&view.state, defender),
        )
        .attack_damage
            >= defender.health
}

fn continuation_origin(
    view: &Game,
    attacker: &UnitState,
    target: usize,
    from: usize,
) -> Option<usize> {
    let tile = view.state.tiles.get(&(target as i32))?;
    let structure = crate::functions::get_structure_type_at(&view.state, target as i32);
    if structure == Some(StructureType::Port) && tile.owner == attacker.owner {
        return None;
    }
    let can_advance = match tile.terrain_type {
        TerrainType::Mountain => view.state.tribes.get(&attacker.owner).is_some_and(|tribe| {
            let tech = crate::settings::technology::resolve_tech_for_tribe(
                TechnologyType::Climbing,
                tribe.tribe_type,
            );
            has_technology(&tribe.tech_vanilla, tech)
        }),
        TerrainType::Water | TerrainType::Ocean => {
            tile.is_algae() || structure == Some(StructureType::Bridge)
        }
        TerrainType::Field | TerrainType::Forest => true,
        _ => return None,
    };
    Some(if can_advance { target } else { from })
}

fn chain(
    view: &Game,
    analysis: &Analysis,
    attacker: &UnitState,
    choices: &[usize; 8],
    killable: u8,
    from: usize,
    used: u8,
    depth: u8,
) -> u8 {
    if depth == 3 {
        return 0;
    }
    let mut best = 0;
    let mut branches = 0;
    for (slot, &idx) in choices.iter().enumerate() {
        if idx == MISSING
            || used & (1 << slot) != 0
            || analysis.distance(from, idx) != 1
            || killable & (1 << slot) == 0
        {
            continue;
        }
        let continuation = continuation_origin(view, attacker, idx, from).map_or(0, |next| {
            chain(
                view,
                analysis,
                attacker,
                choices,
                killable,
                next,
                used | (1 << slot),
                depth + 1,
            )
        });
        best = best.max(1 + continuation);
        branches += 1;
        if branches == 2 || best == 3 - depth {
            break;
        }
    }
    best
}

pub(super) fn score(view: &Game, analysis: &Analysis, action: &dyn Move, baseline: f32) -> f32 {
    if baseline >= 96.0 {
        return baseline;
    }
    let kills = projected(view, analysis, action);
    if kills >= 2 {
        baseline.max(90.0 + kills as f32)
    } else {
        baseline
    }
}

pub(super) fn projected(view: &Game, analysis: &Analysis, action: &dyn Move) -> u8 {
    if !matches!(action.move_type(), MoveType::Step | MoveType::Attack) {
        return 0;
    }
    let (Ok(source), Ok(target)) = (action.source_idx(), action.target_idx()) else {
        return 0;
    };
    if analysis
        .cells
        .get(source)
        .and_then(|cell| cell.unit)
        .is_none_or(|unit| unit.kind != UnitType::Knight || unit.owner != analysis.player)
        || target >= analysis.cells.len()
    {
        return 0;
    }
    let Some(attacker) = crate::functions::get_unit_at(&view.state, source as i32) else {
        return 0;
    };
    if attacker.attacked || attacker.health <= 0.0 {
        return 0;
    }
    let choices = targets(analysis, target);
    let mut killable = 0u8;
    for (slot, &idx) in choices.iter().enumerate() {
        if idx != MISSING && exact_kill(view, attacker, idx) {
            killable |= 1 << slot;
        }
    }
    if action.move_type() == MoveType::Attack {
        if analysis.distance(source, target) != 1
            || !exact_kill(view, attacker, target)
            || !crate::functions::calculate_combat_preview(
                &view.state,
                source as i32,
                target as i32,
            )
            .is_some_and(|preview| preview.defender_dies)
        {
            return 0;
        }
        let used = choices
            .iter()
            .position(|&idx| idx == target)
            .map_or(0, |slot| 1 << slot);
        1 + continuation_origin(view, attacker, target, source).map_or(0, |next| {
            chain(view, analysis, attacker, &choices, killable, next, used, 1)
        })
    } else {
        if attacker.moved || !land(analysis, target) || analysis.holds_defense(source) {
            return 0;
        }
        chain(view, analysis, attacker, &choices, killable, target, 0, 0)
    }
}

#[cfg(test)]
#[path = "knight_tests.rs"]
mod tests;
