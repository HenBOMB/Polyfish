use super::analysis::{Analysis, MISSING};
use crate::Game;
use crate::moves::Move;
use crate::settings::{get_resource_setting, get_structure_setting, get_unit_setting};
use crate::types::{AbilityType, MoveType, StructureType, TechnologyType};

#[derive(Clone, Copy)]
struct Growth {
    action: usize,
    target: usize,
    structure: Option<StructureType>,
    cost: i32,
    deltas: [(usize, i32); 9],
}

impl Growth {
    fn population(&self, city: usize) -> i32 {
        self.deltas
            .iter()
            .filter(|delta| delta.0 == city)
            .map(|delta| delta.1)
            .sum()
    }

    fn add(&mut self, city: usize, amount: i32) {
        if city == MISSING || amount <= 0 {
            return;
        }
        if let Some(delta) = self.deltas.iter_mut().find(|delta| delta.0 == city) {
            delta.1 += amount;
        } else if let Some(delta) = self.deltas.iter_mut().find(|delta| delta.0 == MISSING) {
            *delta = (city, amount);
        }
    }
}

#[derive(Default)]
pub(super) struct Economy {
    growth: Vec<Option<Growth>>,
    pub reserve: i32,
    planned: Option<usize>,
    pub pending_capture: bool,
    pub winning_capture: bool,
    preserve_embassies: bool,
}

impl Economy {
    pub fn new(preserve_embassies: bool) -> Self {
        Self {
            preserve_embassies,
            ..Self::default()
        }
    }

    pub fn prepare(&mut self, analysis: &Analysis, moves: &[Box<dyn Move>]) {
        self.growth.clear();
        self.reserve = 0;
        self.planned = None;
        self.pending_capture = false;
        self.winning_capture = false;
        for (index, action) in moves.iter().enumerate() {
            if action.move_type() == MoveType::Capture {
                if let Ok(source) = action.source_idx() {
                    if let Some(cell) = analysis.cells.get(source) {
                        self.pending_capture |= cell.structure == Some(StructureType::Village)
                            && cell.owner != analysis.player;
                        self.winning_capture |=
                            cell.capital && cell.owner != 0 && cell.owner != analysis.player;
                    }
                }
            }
            self.growth.push(growth(analysis, action.as_ref(), index));
        }
        let mut best_plan: Option<(i32, i32, usize)> = None;
        for (city_index, city) in analysis.cities.iter().enumerate() {
            let mut inputs: [Option<Growth>; 4] = [None; 4];
            for input in self.growth.iter().flatten() {
                let population = input.population(city_index);
                if population <= 0 {
                    continue;
                }
                let key = (input.cost * 100 / population, input.cost, input.action);
                let position = inputs.iter().position(|old| {
                    old.is_none_or(|old| {
                        key < (
                            old.cost * 100 / old.population(city_index),
                            old.cost,
                            old.action,
                        )
                    })
                });
                if let Some(position) = position {
                    for slot in (position + 1..4).rev() {
                        inputs[slot] = inputs[slot - 1];
                    }
                    inputs[position] = Some(*input);
                }
            }
            for i in 0..4 {
                let Some(first) = inputs[i] else { continue };
                let mut consider = |cost: i32, pop: i32, action: usize| {
                    if pop < city.need || cost > analysis.stars + analysis.income {
                        return;
                    }
                    let key = (cost, city.need, action);
                    if best_plan.is_none_or(|old| key < old) {
                        best_plan = Some(key);
                    }
                };
                consider(first.cost, first.population(city_index), first.action);
                for second in inputs.iter().skip(i + 1).flatten() {
                    if !compatible(analysis, &first, second) {
                        continue;
                    }
                    let action = if first.cost <= second.cost {
                        first.action
                    } else {
                        second.action
                    };
                    consider(
                        first.cost + second.cost,
                        first.population(city_index) + second.population(city_index),
                        action,
                    );
                }
            }
        }
        if let Some((cost, _, action)) = best_plan {
            if cost <= analysis.stars {
                self.planned = Some(action);
            } else {
                self.reserve = (cost - analysis.income).max(0);
            }
        }
    }

    pub fn score(
        &self,
        view: &Game,
        analysis: &Analysis,
        action: &dyn Move,
        index: usize,
    ) -> Option<f32> {
        let cost = action_cost(view, analysis, action);
        match action.move_type() {
            MoveType::Build | MoveType::Harvest => {
                let Some(input) = self.growth.get(index).and_then(|input| input.as_ref()) else {
                    return Some(if cost == 0 { 20.0 } else { -1.0 });
                };
                let population: i32 = input.deltas.iter().map(|delta| delta.1).sum();
                if population <= 0 {
                    return Some(-1.0);
                }
                let completes = input
                    .deltas
                    .iter()
                    .any(|&(city, gain)| city != MISSING && gain >= analysis.cities[city].need);
                if self.planned != Some(index) && analysis.stars - cost < self.reserve {
                    return Some(-1.0);
                }
                let efficiency = (population as f32 / cost.max(1) as f32 * 8.0).min(12.0);
                Some(if self.planned == Some(index) {
                    58.0 + efficiency
                } else if completes {
                    44.0 + efficiency
                } else {
                    18.0 + efficiency
                })
            }
            MoveType::Research => {
                let Ok(technology) = action.tech_type() else {
                    return Some(-1.0);
                };
                let Some(tribe) = view.state.tribes.get(&analysis.player) else {
                    return Some(-1.0);
                };
                let utility = crate::ai::evaluator::research::evaluate_tech_utility(
                    &view.state,
                    analysis.player,
                    technology,
                );
                let use_cost = concrete_use_cost(view, analysis, technology);
                if !utility.is_finite()
                    || utility <= 0.0
                    || use_cost.is_none()
                    || analysis.stars - cost < self.reserve
                {
                    return Some(-1.0);
                }
                let use_cost = use_cost.unwrap();
                if cost + use_cost > analysis.stars + analysis.income {
                    return Some(-1.0);
                }
                if self.pending_capture
                    && !self.winning_capture
                    && cost + use_cost <= analysis.stars
                {
                    let tier = crate::settings::technology::technology_setting(technology)
                        .tier
                        .unwrap_or(1);
                    let philosophy = crate::settings::technology::has_technology(
                        &tribe.tech_vanilla,
                        TechnologyType::Philosophy,
                    );
                    let later = crate::settings::technology::get_tech_cost(
                        tribe.cities.len() as i32 + 1,
                        tier,
                        philosophy,
                    );
                    if later > cost {
                        return Some(101.0);
                    }
                }
                Some(12.0 + utility.clamp(0.0, 8.0))
            }
            MoveType::Summon => {
                let city = action
                    .source_idx()
                    .ok()
                    .and_then(|source| analysis.cells.get(source));
                let urgent = city.is_some_and(|cell| cell.danger > 0);
                if !urgent && analysis.stars - cost < self.reserve {
                    Some(-1.0)
                } else {
                    None
                }
            }
            MoveType::Ability => {
                if action.ability_type().is_ok_and(|ability| {
                    matches!(
                        ability,
                        AbilityType::ClearForest
                            | AbilityType::BurnForest
                            | AbilityType::GrowForest
                            | AbilityType::Destroy
                            | AbilityType::Disband
                    ) || (self.preserve_embassies && ability == AbilityType::DestroyEmbassy)
                }) {
                    Some(-1.0)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn compatible(analysis: &Analysis, a: &Growth, b: &Growth) -> bool {
    if a.target == b.target {
        return false;
    }
    if analysis.distance(a.target, b.target) <= 1 {
        if let (Some(a), Some(b)) = (a.structure, b.structure) {
            if get_structure_setting(a).adjacent_types.contains(&b)
                || get_structure_setting(b).adjacent_types.contains(&a)
            {
                return false;
            }
        }
    }
    true
}

fn growth(analysis: &Analysis, action: &dyn Move, index: usize) -> Option<Growth> {
    if !matches!(action.move_type(), MoveType::Build | MoveType::Harvest) {
        return None;
    }
    let target = action.target_idx().ok()?;
    let cell = analysis.cells.get(target)?;
    let mut growth = Growth {
        action: index,
        target,
        cost: 0,
        structure: None,
        deltas: [(MISSING, 0); 9],
    };
    if action.move_type() == MoveType::Harvest {
        let resource = get_resource_setting(cell.resource?);
        growth.cost = resource.cost.unwrap_or(0);
        growth.add(cell.city, resource.reward_pop);
    } else {
        let structure = action.structure_type().ok()?;
        let settings = get_structure_setting(structure);
        growth.structure = Some(structure);
        growth.cost = settings.cost.unwrap_or(0);
        if settings.adjacent_types.is_empty() {
            growth.add(cell.city, settings.reward_pop);
        }
        for neighbor in analysis.neighbors[target] {
            if neighbor == MISSING {
                continue;
            }
            let nearby = analysis.cells[neighbor];
            if nearby.owner != analysis.player {
                continue;
            }
            let Some(nearby_structure) = nearby.structure else {
                continue;
            };
            if settings.adjacent_types.contains(&nearby_structure) {
                growth.add(cell.city, settings.reward_pop);
            }
            let nearby_settings = get_structure_setting(nearby_structure);
            if nearby_settings.adjacent_types.contains(&structure) {
                growth.add(nearby.city, nearby_settings.reward_pop);
            }
        }
    }
    Some(growth)
}

pub(super) fn action_cost(view: &Game, analysis: &Analysis, action: &dyn Move) -> i32 {
    match action.move_type() {
        MoveType::Build => action
            .structure_type()
            .map(|structure| get_structure_setting(structure).cost.unwrap_or(0))
            .unwrap_or(0),
        MoveType::Harvest => action
            .target_idx()
            .ok()
            .and_then(|target| analysis.cells.get(target))
            .and_then(|cell| cell.resource)
            .map(|resource| get_resource_setting(resource).cost.unwrap_or(0))
            .unwrap_or(0),
        MoveType::Summon => action
            .unit_type()
            .map(|unit| get_unit_setting(unit).cost)
            .unwrap_or(0),
        MoveType::Research => action
            .tech_type()
            .ok()
            .zip(view.state.tribes.get(&analysis.player))
            .map(|(technology, tribe)| crate::functions::get_tech_cost(tribe, technology))
            .unwrap_or(0),
        MoveType::Ability => match action.ability_type().ok() {
            Some(AbilityType::EstablishEmbassy | AbilityType::GrowForest) => 5,
            Some(AbilityType::BurnForest) => crate::version_sync::get_burn_forest_cost(&view.state),
            Some(AbilityType::EnchantAnimal) => crate::version_sync::get_polytaur_cost(&view.state),
            _ => 0,
        },
        _ => 0,
    }
}

fn concrete_use_cost(view: &Game, analysis: &Analysis, technology: TechnologyType) -> Option<i32> {
    let tribe = view.state.tribes.get(&analysis.player)?;
    let mut best = None;
    for cell in &analysis.cells {
        if cell.owner != analysis.player {
            continue;
        }
        if let Some(resource) = cell.resource {
            let settings = get_resource_setting(resource);
            let required = crate::settings::technology::resolve_tech_for_tribe(
                settings.tech_required,
                tribe.tribe_type,
            );
            if required == technology {
                let cost = settings
                    .struct_required
                    .map(|structure| get_structure_setting(structure).cost.unwrap_or(0))
                    .unwrap_or(settings.cost.unwrap_or(0));
                best = Some(best.map_or(cost, |old: i32| old.min(cost)));
            }
        }
        if technology == TechnologyType::Forestry
            && cell.structure.is_none()
            && cell.terrain == crate::types::TerrainType::Forest
        {
            let cost = get_structure_setting(StructureType::LumberHut)
                .cost
                .unwrap_or(0);
            best = Some(best.map_or(cost, |old: i32| old.min(cost)));
        }
    }
    let setting = crate::settings::technology::technology_setting(technology);
    if analysis
        .cities
        .iter()
        .any(|city| analysis.cells[city.idx].danger > 0)
    {
        if let Some(unit) = setting.unlocks_unit {
            let cost = get_unit_setting(unit).cost;
            best = Some(best.map_or(cost, |old: i32| old.min(cost)));
        }
    }
    best
}
