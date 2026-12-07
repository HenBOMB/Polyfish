use rustc_hash::FxHashMap;

#[path = "investment.rs"]
mod investment;
#[path = "savings.rs"]
mod savings;

use super::analysis::{Analysis, MISSING};
use super::economy::{Economy, action_cost};
use super::recruitment::Recruitment;
use crate::Game;
use crate::moves::{Move, SummonMove};
use crate::settings::technology::{
    get_unlocked_units, has_technology, resolve_tech_for_tribe, technology_setting,
};
use crate::settings::{get_resource_setting, get_structure_setting, get_unit_setting};
use crate::states::TribeState;
use crate::types::{
    CityRewardType, ModeType, MoveType, StructureType, TechnologyType, TerrainType, UnitType,
};

#[derive(Clone, Copy)]
struct Input {
    city: usize,
    target: usize,
    structure: Option<StructureType>,
    cost: i32,
    population: i32,
    technology: TechnologyType,
    action: Option<usize>,
}

#[derive(Clone, Copy)]
struct Route {
    technologies: [TechnologyType; 3],
    len: usize,
    cost: i32,
}

impl Route {
    fn new(tribe: &TribeState, technology: TechnologyType) -> Option<Self> {
        let mut route = Self {
            technologies: [TechnologyType::Basic; 3],
            len: 0,
            cost: 0,
        };
        let mut next = technology;
        while !has_technology(&tribe.tech_vanilla, next) && next != TechnologyType::Basic {
            if route.len == route.technologies.len() {
                return None;
            }
            route.technologies[route.len] = next;
            route.len += 1;
            route.cost += crate::functions::get_tech_cost(tribe, next);
            let setting = technology_setting(next);
            let prerequisite = setting.requires.or_else(|| {
                setting
                    .replaces_tech
                    .and_then(|original| technology_setting(original).requires)
            });
            let Some(prerequisite) = prerequisite else {
                break;
            };
            next = resolve_tech_for_tribe(prerequisite, tribe.tribe_type);
        }
        Some(route)
    }

    fn includes(&self, technology: TechnologyType) -> bool {
        self.technologies[..self.len].contains(&technology)
    }

    fn first(&self) -> Option<TechnologyType> {
        self.len.checked_sub(1).map(|idx| self.technologies[idx])
    }
}

#[derive(Clone, Copy)]
struct Plan {
    action: Option<usize>,
    technology: Option<TechnologyType>,
    cost: i32,
    value: f32,
    giant: bool,
}

#[derive(Clone, Default)]
pub(super) struct Growth {
    inputs: Vec<Input>,
    alternatives: Vec<Option<f32>>,
    built: Vec<u8>,

    actions: FxHashMap<(usize, Option<StructureType>), usize>,
    plan: Option<Plan>,
    reserve: i32,
    counter: Option<(TechnologyType, f32)>,
    probe: bool,
    stage: u8,
    investments: Vec<investment::Investment>,
    investment: Option<investment::Investment>,
    savings: savings::Savings,
}

impl Growth {
    pub fn prepare(
        &mut self,
        view: &Game,
        analysis: &Analysis,
        moves: &[Box<dyn Move>],
        economy: &Economy,
        recruitment: &Recruitment,
        stage: u8,
    ) {
        self.stage = stage;
        self.investments.clear();
        self.investment = None;
        self.inputs.clear();
        self.actions.clear();
        self.plan = None;
        self.reserve = 0;
        self.counter = None;
        self.probe = false;
        let Some(tribe) = view.state.tribes.get(&analysis.player) else {
            return;
        };
        if economy.winning_capture
            || ((stage < 3 || !self.savings.is_active())
                && !moves.iter().any(|m| {
                    matches!(
                        m.move_type(),
                        MoveType::Summon | MoveType::Research | MoveType::Harvest | MoveType::Build
                    )
                }))
        {
            self.cancel();
            return;
        }
        for (index, action) in moves.iter().enumerate() {
            if matches!(action.move_type(), MoveType::Build | MoveType::Harvest) {
                if let Ok(target) = action.target_idx() {
                    let structure = if action.move_type() == MoveType::Build {
                        action.structure_type().ok()
                    } else {
                        None
                    };
                    self.actions.insert((target, structure), index);
                }
            }
        }
        self.collect(analysis, tribe);
        self.inputs.sort_unstable_by_key(|input| {
            (
                input.city,
                input.cost * 100 / input.population.max(1),
                input.cost,
                input.target,
                input.structure.map(|s| s as i32),
            )
        });
        let recruit_buffer = if needs_recruits(analysis) {
            get_unit_setting(UnitType::Warrior).cost
        } else {
            0
        };
        let threatened = analysis.cities.iter().any(|city| {
            let cell = analysis.cells[city.idx];
            cell.danger > 0 && cell.support <= 1
        });
        let horizon = if stage >= 5 { 4 } else { 2 };
        let budget = analysis.stars + analysis.income * horizon - recruit_buffer;
        let endpoints = [
            TechnologyType::Basic,
            TechnologyType::Organization,
            TechnologyType::Hunting,
            TechnologyType::Fishing,
            TechnologyType::Farming,
            TechnologyType::Forestry,
            TechnologyType::Mining,
            TechnologyType::Construction,
            TechnologyType::Mathematics,
            TechnologyType::Smithery,
        ];
        for endpoint in endpoints {
            let endpoint = resolve_tech_for_tribe(endpoint, tribe.tribe_type);
            let Some(route) = Route::new(tribe, endpoint) else {
                continue;
            };
            if endpoint != TechnologyType::Basic && route.len == 0 {
                continue;
            }
            if route.cost > budget
                || (route.len > 0 && !self.inputs.iter().any(|input| input.technology == endpoint))
            {
                continue;
            }
            for (city_index, city) in analysis.cities.iter().enumerate() {
                let Some(original) = tribe.cities.iter().find(|c| c.idx as usize == city.idx)
                else {
                    continue;
                };
                if !self
                    .inputs
                    .iter()
                    .any(|i| i.city == city_index && (route.len == 0 || i.technology == endpoint))
                {
                    continue;
                }
                let mut giant_need = city.need;
                for level in original.level + 1..5 {
                    giant_need += level + 1;
                }
                if original.level < 4 {
                    giant_need = (giant_need - 3).max(city.need);
                }
                for (need, giant) in [(city.need, original.level >= 4), (giant_need, true)] {
                    if giant && view.state.settings.mode == ModeType::Perfection {
                        continue;
                    }
                    self.consider(analysis, tribe, city_index, route, need, giant, budget);
                    if original.level >= 4 {
                        break;
                    }
                }
            }
        }
        if stage >= 3 {
            self.prepare_investments(view, analysis, moves, recruitment, threatened);
            if self.investment.is_none()
                && !threatened
                && analysis.own_units.len() >= analysis.cities.len()
            {
                if let Some(plan) = self
                    .plan
                    .filter(|p| p.cost <= analysis.stars + 2 * analysis.income)
                {
                    self.reserve = (plan.cost - 2 * analysis.income).max(0);
                }
            }
            self.probe = !threatened && mining_probe(analysis, tribe, recruit_buffer);
            return;
        }
        if let Some(plan) = self.plan {
            if !threatened && analysis.own_units.len() >= analysis.cities.len() {
                self.reserve = (plan.cost - 2 * analysis.income).max(0);
            }
        }
        if !analysis.enemies.is_empty() && analysis.stars >= 4 + analysis.cities.len() as i32 {
            self.counter = counter_research(view, analysis, tribe, moves, recruitment);
        }
        self.probe = !threatened && mining_probe(analysis, tribe, recruit_buffer);
    }

    fn collect(&mut self, analysis: &Analysis, tribe: &TribeState) {
        self.built.clear();
        for info in &analysis.cities {
            let mut mask = 0;
            if let Some(city) = tribe.cities.iter().find(|c| c.idx as usize == info.idx) {
                for &idx in &city._territory {
                    mask |= match analysis
                        .cells
                        .get(idx as usize)
                        .and_then(|cell| cell.structure)
                    {
                        Some(StructureType::Windmill) => 2,
                        Some(StructureType::Sawmill) => 4,
                        Some(StructureType::Forge) => 8,
                        _ => 0,
                    };
                }
            }
            self.built.push(mask);
        }
        for (target, cell) in analysis.cells.iter().enumerate() {
            if cell.owner != analysis.player
                || cell.city == MISSING
                || cell.structure.is_some()
                || cell.unit.is_some_and(|unit| unit.owner != analysis.player)
            {
                continue;
            }
            if let Some(resource) = cell.resource {
                let setting = get_resource_setting(resource);
                if setting.reward_pop > 0
                    && setting.tribe_type.is_none_or(|t| t == tribe.tribe_type)
                {
                    let structure = setting.struct_required;
                    self.inputs.push(Input {
                        city: cell.city,
                        target,
                        structure,
                        cost: structure.map_or(setting.cost.unwrap_or(0), |kind| {
                            get_structure_setting(kind).cost.unwrap_or(0)
                        }),
                        population: structure.map_or(setting.reward_pop, |kind| {
                            population(analysis, target, kind)
                        }),
                        technology: resolve_tech_for_tribe(setting.tech_required, tribe.tribe_type),
                        action: self.actions.get(&(target, structure)).copied(),
                    });
                }
            }
            for (slot, (structure, technology)) in [
                (StructureType::LumberHut, TechnologyType::Forestry),
                (StructureType::Windmill, TechnologyType::Construction),
                (StructureType::Sawmill, TechnologyType::Mathematics),
                (StructureType::Forge, TechnologyType::Smithery),
            ]
            .into_iter()
            .enumerate()
            {
                let setting = get_structure_setting(structure);
                if !setting.terrain_types.contains(&cell.terrain)
                    || setting.tribe_type.is_some_and(|t| t != tribe.tribe_type)
                {
                    continue;
                }
                if setting.limited_per_city && self.built[cell.city] & (1 << slot) != 0 {
                    continue;
                }
                let adjacent = analysis.neighbors[target]
                    .iter()
                    .filter(|&&neighbor| {
                        neighbor != MISSING
                            && analysis.cells[neighbor].owner == analysis.player
                            && analysis.cells[neighbor]
                                .structure
                                .is_some_and(|kind| setting.adjacent_types.contains(&kind))
                    })
                    .count() as i32;
                let population = if setting.adjacent_types.is_empty() {
                    population(analysis, target, structure)
                } else {
                    setting.reward_pop * adjacent
                };
                if population <= 0 {
                    continue;
                }
                self.inputs.push(Input {
                    city: cell.city,
                    target,
                    structure: Some(structure),
                    cost: setting.cost.unwrap_or(0),
                    population,
                    technology: resolve_tech_for_tribe(technology, tribe.tribe_type),
                    action: self.actions.get(&(target, Some(structure))).copied(),
                });
            }
        }
    }

    fn consider(
        &mut self,
        analysis: &Analysis,
        tribe: &TribeState,
        city: usize,
        route: Route,
        need: i32,
        giant: bool,
        budget: i32,
    ) {
        let mut selected = [MISSING; 12];
        let mut count = 0;
        let mut cost = route.cost;
        let mut population = 0;
        let mut action = None;
        let mut uses_route = false;
        let start = self.inputs.partition_point(|i| i.city < city);
        for (idx, input) in self.inputs.iter().enumerate().skip(start) {
            if input.city != city {
                break;
            }
            if input.technology != TechnologyType::Basic
                && !has_technology(&tribe.tech_vanilla, input.technology)
                && !route.includes(input.technology)
            {
                continue;
            }
            if count == selected.len() || population >= need {
                break;
            }
            if selected[..count].iter().any(|&old| {
                let other = self.inputs[old];
                input.target == other.target
                    || (input.structure == other.structure
                        && input
                            .structure
                            .is_some_and(|kind| get_structure_setting(kind).limited_per_city))
            }) {
                continue;
            }
            cost += input.cost;
            if cost > budget {
                return;
            }
            population += input.population;
            selected[count] = idx;
            count += 1;
            uses_route |= route.includes(input.technology);
            if action.is_none() {
                action = input.action;
            }
        }
        if population < need || (route.len > 0 && !uses_route) || count == 0 {
            return;
        }
        let reward = if giant {
            28.0
        } else {
            9.0 + analysis.income.min(8) as f32 * 0.25
        };
        let value = reward / (cost + 4).max(1) as f32;
        let plan = Plan {
            action,
            technology: route.first(),
            cost,
            value,
            giant,
        };
        if self.stage >= 3 {
            let endpoint = if route.len > 0 {
                route.technologies[0]
            } else {
                TechnologyType::Basic
            };
            self.investments.push(investment::Investment {
                key: investment::Key {
                    technology: endpoint,
                    city: analysis.cities[city].idx,
                    unit: None,
                    giant,
                },
                cost,
                benefit: reward,
                action,
                technology: route.first(),
                source: analysis.cities[city].idx,
                unit: None,
                population,
            });
        }
        if cost <= analysis.stars + 2 * analysis.income
            && self
                .plan
                .is_none_or(|old| (plan.value, -plan.cost) > (old.value, -old.cost))
        {
            self.plan = Some(plan);
        }
    }

    pub fn score(
        &self,
        view: &Game,
        analysis: &Analysis,
        action: &dyn Move,
        index: usize,
        baseline: f32,
    ) -> f32 {
        if self.stage >= 3 {
            if let Some(score) = self.investment_score(view, analysis, action, index, baseline) {
                return score;
            }
        }
        if action.move_type() == MoveType::Reward
            && view.state.settings.mode != ModeType::Perfection
        {
            if action.reward_type() == Ok(CityRewardType::PopGrowth) {
                return baseline.max(212.0);
            }
            return baseline;
        }
        if action.move_type() == MoveType::Summon && baseline > 0.0 && needs_recruits(analysis) {
            return baseline.max(60.0 + baseline * 0.06);
        }
        if action.move_type() == MoveType::Research {
            if let Ok(technology) = action.tech_type() {
                if let Some((counter, score)) = self.counter {
                    if technology == counter {
                        return baseline.max(score);
                    }
                }
                if let Some(plan) = self.plan {
                    if plan.technology == Some(technology) {
                        return baseline.max(45.0 + (plan.value * 8.0).min(15.0));
                    }
                }
                if self.probe && technology == TechnologyType::Climbing {
                    return baseline.max(43.0);
                }
            }
        }
        if let Some(plan) = self.plan {
            if plan.action == Some(index) && plan.technology.is_none() {
                return baseline.max(if plan.giant { 64.0 } else { 59.0 });
            }
        }
        if self.reserve == 0 {
            return baseline;
        }
        let cost = action_cost(view, analysis, action);
        if cost > 0 && analysis.stars - cost < self.reserve {
            let urgent = action.move_type() == MoveType::Summon
                && action
                    .source_idx()
                    .ok()
                    .and_then(|source| analysis.cells.get(source))
                    .is_some_and(|cell| cell.danger > 0);
            if !urgent
                && matches!(
                    action.move_type(),
                    MoveType::Research | MoveType::Build | MoveType::Harvest | MoveType::Summon
                )
            {
                return -1.0;
            }
        }
        baseline
    }
}

fn needs_recruits(analysis: &Analysis) -> bool {
    analysis.own_units.len() < (analysis.cities.len() + 2).min(6)
}

fn population(analysis: &Analysis, target: usize, structure: StructureType) -> i32 {
    let mut population = get_structure_setting(structure).reward_pop;
    let city = analysis.cells[target].city;
    for neighbor in analysis.neighbors[target] {
        if neighbor == MISSING {
            continue;
        }
        let cell = analysis.cells[neighbor];
        if cell.owner != analysis.player || cell.city != city {
            continue;
        }
        if let Some(kind) = cell.structure {
            let setting = get_structure_setting(kind);
            if setting.adjacent_types.contains(&structure) {
                population += setting.reward_pop;
            }
        }
    }
    population
}

fn mining_probe(analysis: &Analysis, tribe: &TribeState, buffer: i32) -> bool {
    if has_technology(&tribe.tech_vanilla, TechnologyType::Climbing) {
        return false;
    }
    let expense = crate::functions::get_tech_cost(tribe, TechnologyType::Climbing)
        + crate::functions::get_tech_cost(tribe, TechnologyType::Mining)
        + get_structure_setting(StructureType::Mine).cost.unwrap_or(0);
    if expense + buffer > analysis.stars + analysis.income * 2 {
        return false;
    }
    analysis.cities.iter().enumerate().any(|(index, city)| {
        city.need <= 2
            && analysis
                .cells
                .iter()
                .filter(|cell| {
                    cell.owner == analysis.player
                        && cell.city == index
                        && cell.terrain == TerrainType::Mountain
                        && cell.structure.is_none()
                })
                .take(2)
                .count()
                >= 2
    })
}

fn counter_research(
    view: &Game,
    analysis: &Analysis,
    tribe: &TribeState,
    moves: &[Box<dyn Move>],
    recruitment: &Recruitment,
) -> Option<(TechnologyType, f32)> {
    let mut best: Option<(TechnologyType, f32)> = None;
    for endpoint in [
        TechnologyType::Archery,
        TechnologyType::Strategy,
        TechnologyType::Smithery,
        TechnologyType::Mathematics,
        TechnologyType::Chivalry,
    ] {
        let endpoint = resolve_tech_for_tribe(endpoint, tribe.tribe_type);
        let Some(route) = Route::new(tribe, endpoint) else {
            continue;
        };
        let Some(first) = route.first() else { continue };
        if !moves.iter().any(|action| {
            action.move_type() == MoveType::Research && action.tech_type() == Ok(first)
        }) {
            continue;
        }
        for unit in get_unlocked_units(endpoint, tribe.tribe_type) {
            let setting = get_unit_setting(unit);
            if route.cost + setting.cost > analysis.stars + analysis.income {
                continue;
            }
            for city in &tribe.cities {
                let source = city.idx as usize;
                if endpoint == TechnologyType::Archery
                    && (unit != UnitType::Archer
                        || route.cost + setting.cost > analysis.stars
                        || !recruitment.ranged_support(analysis, source))
                {
                    continue;
                }
                if analysis.cells[source].unit.is_some()
                    || crate::functions::get_city_unit_count(&view.state, city) > city.level
                    || !analysis
                        .enemies
                        .iter()
                        .any(|&enemy| analysis.distance(source, enemy) <= 4)
                {
                    continue;
                }
                let mut existing =
                    recruitment.score(analysis, &SummonMove::new(city.idx, UnitType::Warrior));
                for known in tribe.tech_vanilla.iter().filter(|tech| tech.discovered) {
                    for unlocked in get_unlocked_units(known.tech_type, tribe.tribe_type) {
                        let known_setting = get_unit_setting(unlocked);
                        if known_setting.cost > 0
                            && known_setting.upgrade_from.is_none()
                            && !known_setting
                                .skills
                                .contains(&crate::types::SkillType::Navigate)
                            && !known_setting
                                .skills
                                .contains(&crate::types::SkillType::Water)
                        {
                            existing = existing.max(
                                recruitment.score(analysis, &SummonMove::new(city.idx, unlocked)),
                            );
                        }
                    }
                }
                let improvement =
                    recruitment.score(analysis, &SummonMove::new(city.idx, unit)) - existing;
                if improvement < 2.0 {
                    continue;
                }
                let score = 49.0 + (improvement * 2.0).min(14.0) - (route.len - 1) as f32 * 3.0;
                if best.is_none_or(|old| score > old.1) {
                    best = Some((first, score));
                }
            }
        }
    }
    best
}

#[cfg(test)]
#[path = "ranged_tests.rs"]
mod tests;
