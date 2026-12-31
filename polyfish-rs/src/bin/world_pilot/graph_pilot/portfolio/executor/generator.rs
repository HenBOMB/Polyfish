use super::*;
use catalog::{Code, Input, technology};
use polyfish::functions::{get_city_unit_count, get_structure_at, get_tech_cost, get_unit_at};
use polyfish::moves::{BuildMove, HarvestMove, ResearchMove, StepMove, SummonMove};
use polyfish::settings::technology::{get_technology_setting, get_unlocked_units, has_technology};
use polyfish::settings::{get_resource_setting, get_unit_setting};
use polyfish::types::UnitType;
use std::collections::BTreeSet;

// One permissive vocabulary per visible root. No simulated branch or legal label enters it.
pub(super) fn envelope(
    ctx: &Context,
    input: &mut Input,
    known: &mut BTreeSet<Code>,
    transitions: bool,
    reach: bool,
) {
    let st = &ctx.view.state;
    let seat = ctx.seat;
    let own = &st.tribes[&seat];
    let mut add = |mv: &dyn Move, req: usize, blocked: u8| {
        if !known.insert(move_code(mv, 11)) {
            return;
        }
        let mut r = catalog::describe(ctx, mv);
        r[56] = req as f32;
        r[58] = blocked as f32;
        if r[48] == 2. {
            r[37] = 0.;
            r[38] = 0.;
        }
        input.rows.push(r);
    };
    let mut relaxed = st.clone();
    relaxed.tribes.get_mut(&seat).unwrap().stars += 5;
    let mut research = vec![];
    polyfish::moves::research::generate_research_moves(&relaxed, &mut research);
    let mut upgrades = vec![];
    let mut structures = vec![];
    for mv in &research {
        let Ok(tech) = mv.tech_type() else { continue };
        add(mv.as_ref(), 192, 0);
        let id = technology(tech);
        if id == 192 {
            continue;
        }
        let rule = get_technology_setting(tech);
        for structure in rule
            .unlocks_structure
            .into_iter()
            .chain(rule.unlocks_special_structures)
        {
            structures.push((structure, id));
        }
        let budget = own.stars + 5 - get_tech_cost(own, tech);
        for next in rule.next {
            if !has_technology(&own.tech_vanilla, next) && get_tech_cost(own, next) <= budget {
                add(&ResearchMove::new(next), id, 0);
            }
        }
        upgrades.push(tech);
    }
    let tribe = relaxed.tribes.get_mut(&seat).unwrap();
    for &tech_type in &upgrades {
        tribe.tech_vanilla.push(polyfish::states::TechnologyState {
            tech_type,
            discovered: true,
            ..Default::default()
        });
    }
    if transitions {
        let kills = tribe.kills;
        if kills >= 7 && st.tribes[&(3 - seat)].units.len() as i32 + kills >= 10 {
            tribe.kills = 10;
        }
        if let Some(c) = tribe.cities.iter_mut().find(|c| c.level == 4) {
            c.level += 1;
        }
        let mut abilities = vec![];
        polyfish::moves::abilities::forest::generate_forest_moves(&relaxed, &mut abilities);
        polyfish::moves::abilities::unit_actions::generate_economic_ability_moves(
            &relaxed,
            &mut abilities,
        );
        for mv in &abilities {
            let Ok(a) = mv.ability_type() else { continue };
            let req = upgrades
                .iter()
                .find(|&&tech| get_technology_setting(tech).unlocks_ability == Some(a))
                .map_or(192, |&tech| technology(tech));
            add(mv.as_ref(), req, 0);
        }
    }
    let mut builds = vec![];
    polyfish::moves::build::generate_build_moves(&relaxed, &mut builds);
    for mv in &builds {
        let Ok(kind) = mv.structure_type() else {
            continue;
        };
        let req = structures
            .iter()
            .find(|(t, _)| *t == kind)
            .map_or(192, |&(_, id)| id);
        add(mv.as_ref(), req, 0);
    }
    let mut units = vec![(UnitType::Warrior, 192)];
    for tech in &relaxed.tribes[&seat].tech_vanilla {
        let req = if has_technology(&own.tech_vanilla, tech.tech_type) {
            192
        } else {
            technology(tech.tech_type)
        };
        for u in get_unlocked_units(tech.tech_type, own.tribe_type) {
            let rule = get_unit_setting(u);
            if rule.cost > 0 && rule.upgrade_from.is_none() {
                units.push((u, req));
            }
        }
    }
    for city in &own.cities {
        let tile = city.idx;
        let occupied = u8::from(get_unit_at(st, tile).is_some());
        for &(unit, req) in &units {
            add(&SummonMove::new(tile, unit), req, occupied);
        }
        for &idx in &city._territory {
            let Some(Some(res)) = st.resources.get(&idx) else {
                continue;
            };
            if get_structure_at(st, idx).is_some() {
                continue;
            }
            let rule = get_resource_setting(res.resource_type);
            let tech = rule.tech_required;
            let req = if tech == TechnologyType::Basic || has_technology(&own.tech_vanilla, tech) {
                192
            } else if upgrades.contains(&tech) {
                technology(tech)
            } else {
                continue;
            };
            let occupied = if get_unit_at(st, idx).is_some_and(|u| u.owner != seat) {
                2
            } else {
                0
            };
            if let Some(kind) = rule.struct_required {
                add(&BuildMove::new(idx, kind), req, occupied);
            } else if !rule.requires_capture {
                add(&HarvestMove::new(idx), req, occupied);
            }
        }
    }
    // Relax occupancy independently of technology for movement.
    let tribe = relaxed.tribes.get_mut(&seat).unwrap();
    tribe.tech_vanilla.truncate(own.tech_vanilla.len());
    for side in relaxed.tribes.values_mut() {
        side.units.clear();
    }
    for u in own.units.iter().filter(|u| !u.moved) {
        for dest in polyfish::moves::legal_step_targets(&relaxed, u) {
            if get_unit_at(st, dest).is_some() {
                add(&StepMove::new(u.coords.idx, dest), 192, 2);
            }
        }
    }
    if transitions {
        vocabulary::extend(ctx, input, known, &mut relaxed, reach);
    }
    for r in &mut input.rows {
        let src = r[49] as i32;
        if r[48] == 5. {
            if let Some(c) = own.cities.iter().find(|c| c.idx == src) {
                r[60] = (get_city_unit_count(st, c) - c.level) as f32;
            }
        }
        if r[48] == 1. {
            let at = if r[57] < 121. { r[57] as i32 } else { src };
            r[60] = get_unit_at(st, at)
                .and_then(|u| u.home_coords)
                .map_or(121., |c| c.idx as f32);
        }
    }
}

// One packed feature word and one label word per represented option, plus uncovered positives.
pub(super) fn record(
    out: &mut impl Write,
    inputs: &[Input],
    features: &[Vec<u32>],
    depth: usize,
) -> Result<(), String> {
    if inputs.len() != features.len() {
        return Err("missing teacher features".into());
    }
    for (input, board) in inputs.iter().zip(features) {
        let (base, choices) = input.branches.latest();
        for (slot, positive) in choices.iter().enumerate() {
            let begin = slot * (board.len() / 12);
            if positive.is_empty() && (input.facts.is_empty() || board[begin] == 0) {
                continue;
            }
            for (j, &word) in board[begin..begin + base].iter().enumerate() {
                let y = positive.binary_search(&(j as u32)).is_ok();
                let class = usize::from(j >= input.real) + usize::from(j >= input.original);
                let label = depth + ((y as usize) << 4) + (class << 5);
                out.write_all(&word.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                out.write_all(&(label as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
            for &id in positive.iter().filter(|&&id| id as usize >= base) {
                let code = input.code(id as usize);
                out.write_all(&(code[0] as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                out.write_all(&((depth + 16 + (3 << 5)) as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}
