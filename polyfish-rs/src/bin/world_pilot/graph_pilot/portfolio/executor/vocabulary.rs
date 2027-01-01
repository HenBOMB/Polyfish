use super::*;
use catalog::{Code, Input, Row};
use polyfish::functions::{
    get_adjacent_indices, get_city_at, get_structure_at, get_unit_at, get_unit_max_health,
    has_skill,
};
use polyfish::moves::{AttackMove, PromoteMove, RewardMove, StepMove};
use polyfish::settings::tasks::get_task_setting;
use polyfish::settings::{get_structure_setting, get_unit_setting};
use polyfish::types::{CityRewardType as Reward, SkillType, StructureType, TaskType, TribeType};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;
use strum::IntoEnumIterator;

static STRUCTURES: LazyLock<[Option<StructureType>; 193]> = LazyLock::new(|| {
    let mut list = [None; 193];
    for kind in StructureType::iter() {
        if let Some(i) = DecomposedMapper::map_structure(kind) {
            list[i] = Some(kind);
        }
    }
    list
});
static TASKS: LazyLock<BTreeSet<usize>> = LazyLock::new(|| {
    TaskType::iter()
        .filter_map(|t| DecomposedMapper::map_structure(get_task_setting(t).structure_type))
        .collect()
});

fn rewards(level: i32) -> [Reward; 2] {
    match level {
        1 => [Reward::Workshop, Reward::Explorer],
        2 => [Reward::Resources, Reward::CityWall],
        3 => [Reward::PopGrowth, Reward::BorderGrowth],
        _ => [Reward::Park, Reward::SuperUnit],
    }
}

fn slots(city: &polyfish::states::CityState, ctx: &Context) -> i32 {
    let t = &ctx.view.state.tribes[&ctx.seat];
    let offset = if t.tribe_type == TribeType::Luxidoor && city.idx == t.starting_tile_coords.idx {
        2
    } else {
        0
    };
    city.rewards.len() as i32 + 1 + offset
}

fn unit_fields(r: &mut Row, unit: &polyfish::states::UnitState) {
    let settings = get_unit_setting(unit.unit_type);
    r[34] = unit.health / get_unit_max_health(unit).max(1.);
    r[35] = settings.attack / 4.;
    r[36] = settings.defense / 4.;
}

pub(super) fn extend(
    ctx: &Context,
    input: &mut Input,
    known: &mut BTreeSet<Code>,
    empty: &mut polyfish::states::GameState,
    reach: bool,
) {
    let st = &ctx.view.state;
    let own = &st.tribes[&ctx.seat];
    let enemy = &st.tribes[&(3 - ctx.seat)];
    for c in &own.cities {
        let slot = slots(c, ctx);
        for reward in rewards(slot).into_iter().chain(rewards(slot + 1)) {
            let mv = RewardMove::new(c.idx, reward);
            if known.insert(move_code(&mv, 11)) {
                input.rows.push(catalog::describe(ctx, &mv));
            }
        }
    }
    // A landing site is shared by all eligible movers. Enumerate the union of their attacks.
    for i in input.original..input.rows.len() {
        let [kind, s, d, _] = input.code(i);
        if kind != 2 {
            continue;
        }
        let Some(u) = get_unit_at(st, s as i32) else {
            continue;
        };
        if u.attacked || !has_skill(u, SkillType::Dash) {
            continue;
        }
        let range = get_unit_setting(u.unit_type).range;
        for target in &enemy.units {
            let idx = target.coords.idx;
            if (d as i32 % 11 - idx % 11)
                .abs()
                .max((d as i32 / 11 - idx / 11).abs())
                > range
                || idx == d as i32
            {
                continue;
            }
            let mv = AttackMove::new(d as i32, idx);
            if !known.insert(move_code(&mv, 11)) {
                continue;
            }
            let mut r = catalog::describe(ctx, &mv);
            r[57] = s as f32;
            unit_fields(&mut r, u);
            input.rows.push(r);
        }
    }
    let mut sources = BTreeMap::new();
    for i in 0..input.rows.len() {
        let [kind, s, d, _] = input.code(i);
        if kind != 1 {
            continue;
        }
        let at = if input.rows[i][57] < 121. {
            input.rows[i][57] as i32
        } else {
            s as i32
        };
        let Some(u) = get_unit_at(st, at) else {
            continue;
        };
        for dest in [s as i32, d as i32] {
            if has_skill(u, SkillType::Escape) {
                sources.entry(dest).or_insert(u);
            }
            if u.kills >= 2 && !u.veteran && !has_skill(u, SkillType::Static) {
                let mv = PromoteMove::new(dest);
                if known.insert(move_code(&mv, 11)) {
                    let mut r = catalog::describe(ctx, &mv);
                    unit_fields(&mut r, u);
                    input.rows.push(r);
                }
            }
        }
    }
    for (&loc, &u) in &sources {
        let mut unit = u.clone();
        unit.coords = st.tiles[&loc].coords;
        unit.moved = false;
        for dest in polyfish::moves::legal_step_targets(empty, &unit) {
            let mv = StepMove::new(loc, dest);
            if !known.insert(move_code(&mv, 11)) {
                continue;
            }
            let mut r = catalog::describe(ctx, &mv);
            r[58] = if get_unit_at(st, dest).is_some() {
                2.
            } else {
                0.
            };
            r[37] = 0.;
            r[38] = 0.;
            unit_fields(&mut r, u);
            input.rows.push(r);
        }
    }
    input.facts = (0..input.rows.len())
        .map(|i| facts(ctx, input, i))
        .collect();
    if reach && !sources.is_empty() {
        // Pair permissive movement with a second footprint retaining visible enemy control.
        let opponent = 3 - ctx.seat;
        empty
            .tribes
            .get_mut(&opponent)
            .unwrap()
            .units
            .clone_from(&enemy.units);
        let mut safe = [0u128; 121];
        for (loc, u) in sources {
            let mut unit = u.clone();
            unit.coords = st.tiles[&loc].coords;
            unit.moved = false;
            let enemies = &mut empty.tribes.get_mut(&opponent).unwrap().units;
            let removed = enemies
                .iter()
                .position(|u| u.coords.idx == loc)
                .map(|pos| enemies.swap_remove(pos));
            for dest in polyfish::moves::legal_step_targets(empty, &unit) {
                safe[loc as usize] |= 1u128 << dest;
            }
            if let Some(other) = removed {
                empty.tribes.get_mut(&opponent).unwrap().units.push(other);
            }
        }
        for i in input.original..input.rows.len() {
            let [kind, s, d, _] = input.code(i);
            if kind == 2 {
                let far = (s % 11).abs_diff(d % 11).max((s / 11).abs_diff(d / 11)) > 1;
                input.facts[i] |=
                    u32::from(far) << 8 | u32::from(safe[s] & (1u128 << d) != 0) << 9 | 1024;
            }
        }
    }
}

// Per-slot facts only describe the root. The acting prefix determines which conditions hold.
fn facts(ctx: &Context, input: &Input, i: usize) -> u32 {
    let st = &ctx.view.state;
    let own = &st.tribes[&ctx.seat];
    let [kind, s, d, opt] = input.code(i);
    let r = &input.rows[i];
    let mut flags = 0;
    match kind {
        1 | 2 => {
            let at = if r[57] < 121. { r[57] as i32 } else { s as i32 };
            if let Some(u) = get_unit_at(st, at).filter(|u| u.owner == ctx.seat) {
                if has_skill(u, SkillType::Dash) && !u.attacked {
                    flags |= get_unit_setting(u.unit_type).range as u32;
                }
                if has_skill(u, SkillType::Escape) {
                    flags |= 16;
                }
                if u.kills >= 2 && !u.veteran {
                    flags |= 32;
                }
            }
            if kind == 2
                && i >= input.original
                && !own
                    .units
                    .iter()
                    .any(|u| u.coords.idx == s as i32 && !u.moved)
            {
                flags |= 64;
            }
        }
        3 => {
            let enemy = &st.tribes[&(3 - ctx.seat)];
            if enemy.cities.iter().any(|c| c.idx == s as i32) && enemy.cities.len() == 1 {
                flags |= 128;
            }
        }
        4 => {
            if Some(opt) == DecomposedMapper::map_ability(polyfish::types::AbilityType::Promote)
                && i >= input.real
            {
                flags |= 64;
            }
        }
        7 => {
            if let Some(t) = STRUCTURES[opt] {
                let rule = get_structure_setting(t);
                if TASKS.contains(&opt) || rule.limited_per_tribe {
                    flags |= 1;
                }
                if rule.limited_per_city {
                    flags |= 2;
                }
                if t == get_task_setting(TaskType::Killer).structure_type {
                    flags |= ((10 - own.kills).clamp(0, 15) as u32) << 8;
                }
                if t == get_task_setting(TaskType::Metropolis).structure_type
                    && !own.cities.iter().any(|c| c.level >= 5)
                {
                    flags |= 4;
                }
                if !rule.adjacent_types.is_empty() {
                    let count = get_adjacent_indices(st, d as i32, 1)
                        .into_iter()
                        .filter(|idx| {
                            st.tiles[idx].owner == ctx.seat
                                && get_structure_at(st, *idx).is_some_and(|s| {
                                    rule.adjacent_types.contains(&s.structure_type)
                                })
                        })
                        .count();
                    flags |= (count as u32) << 16;
                }
            }
        }
        9 => {
            if let Some(c) = get_city_at(st, d as i32) {
                let level = slots(c, ctx);
                if !rewards(level)
                    .iter()
                    .any(|&a| DecomposedMapper::map_reward(a) == Some(opt))
                {
                    flags |= 64;
                }
            }
        }
        _ => {}
    }
    if matches!(kind, 6 | 7 | 9) && r[59] < 121. {
        if let Some(c) = get_city_at(st, r[59] as i32) {
            flags |= (c.level as u32) << 24;
        }
    }
    flags
}
