use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Key {
    pub(super) technology: TechnologyType,
    pub(super) city: usize,
    pub(super) unit: Option<UnitType>,
    pub(super) giant: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Investment {
    pub key: Key,
    pub cost: i32,
    pub benefit: f32,
    pub action: Option<usize>,
    pub technology: Option<TechnologyType>,
    pub source: usize,
    pub unit: Option<UnitType>,
    pub population: i32,
}

impl Investment {
    fn utility(self, analysis: &Analysis) -> f32 {
        let wait = (self.cost - analysis.stars).max(0) as f32 / analysis.income.max(1) as f32;
        self.benefit / (self.cost + 4).max(1) as f32 - wait * 0.12
    }
}

impl Growth {
    pub(super) fn prepare_investments(
        &mut self,
        view: &Game,
        analysis: &Analysis,
        moves: &[Box<dyn Move>],
        recruitment: &Recruitment,
        threatened: bool,
    ) {
        let tribe = &view.state.tribes[&analysis.player];
        let horizon = if self.stage >= 5 { 4 } else { 2 };
        let buffer = if needs_recruits(analysis) { 2 } else { 0 };
        let budget = analysis.stars + analysis.income * horizon - buffer;
        self.adjacency_investments(view, analysis, tribe, budget);
        let economy_count = self.investments.len();
        self.alternatives.clear();
        self.alternatives.resize(tribe.cities.len(), None);
        for endpoint in [
            TechnologyType::Mathematics,
            TechnologyType::Smithery,
            TechnologyType::Archery,
            TechnologyType::Strategy,
            TechnologyType::Chivalry,
        ] {
            if analysis.enemies.is_empty() {
                break;
            }
            if endpoint == TechnologyType::Chivalry && self.stage < 4 {
                continue;
            }
            let endpoint = resolve_tech_for_tribe(endpoint, tribe.tribe_type);
            let Some(route) = Route::new(tribe, endpoint) else {
                continue;
            };
            let Some(first) = route.first() else { continue };
            if route.cost > budget
                || (route.cost <= analysis.stars
                    && !moves
                        .iter()
                        .any(|m| m.move_type() == MoveType::Research && m.tech_type() == Ok(first)))
            {
                continue;
            }
            for unit in get_unlocked_units(endpoint, tribe.tribe_type) {
                let setting = get_unit_setting(unit);
                if setting.cost <= 0
                    || setting.upgrade_from.is_some()
                    || setting.skills.contains(&crate::types::SkillType::Water)
                    || setting.skills.contains(&crate::types::SkillType::Navigate)
                {
                    continue;
                }
                if route.cost + setting.cost > budget {
                    continue;
                }
                for (i, city) in tribe.cities.iter().enumerate() {
                    let source = city.idx as usize;
                    if analysis.cells[source].unit.is_some()
                        || !recruitment.in_range(analysis, source)
                        || crate::functions::get_city_unit_count(&view.state, city) > city.level
                    {
                        continue;
                    }
                    let (mobile, ranged) = recruitment.pressure(analysis, source);
                    let chain = recruitment.knight_chain(analysis, source);
                    if match unit {
                        UnitType::Archer => {
                            route.cost + setting.cost > analysis.stars
                                || !recruitment.ranged_support(analysis, source)
                        }
                        UnitType::Swordsman => mobile < 2,
                        UnitType::Knight => chain < 2 || (ranged < 2 && chain < 3),
                        _ => false,
                    } {
                        continue;
                    }
                    let existing = *self.alternatives[i].get_or_insert_with(|| {
                        let mut existing = recruitment
                            .score(analysis, &SummonMove::new(city.idx, UnitType::Warrior));
                        for known in tribe.tech_vanilla.iter().filter(|tech| tech.discovered) {
                            for available in get_unlocked_units(known.tech_type, tribe.tribe_type) {
                                let k = get_unit_setting(available);
                                if k.cost <= 0
                                    || k.upgrade_from.is_some()
                                    || k.skills.contains(&crate::types::SkillType::Navigate)
                                    || k.skills.contains(&crate::types::SkillType::Water)
                                {
                                    continue;
                                }
                                existing = existing.max(
                                    recruitment
                                        .score(analysis, &SummonMove::new(city.idx, available)),
                                );
                            }
                        }
                        existing
                    });
                    let score = recruitment.score(analysis, &SummonMove::new(city.idx, unit));
                    let improvement = score - existing;
                    let minimum = match unit {
                        UnitType::Swordsman | UnitType::Knight => 1.0,
                        _ => 2.0,
                    };
                    if improvement < minimum || score <= 0.0 {
                        continue;
                    }
                    let benefit = 12.0
                        + improvement.max(0.0) * 2.0
                        + if unit == UnitType::Knight {
                            chain as f32 * 7.0
                        } else {
                            mobile as f32 * 2.0
                        };
                    let recruit = Investment {
                        key: Key {
                            technology: endpoint,
                            city: source,
                            unit: Some(unit),
                            giant: false,
                        },
                        cost: route.cost + setting.cost,
                        benefit,
                        action: None,
                        technology: route.first(),
                        source,
                        unit: Some(unit),
                        population: 0,
                    };
                    if recruit.cost <= budget {
                        self.investments.push(recruit);
                    }
                    for idx in 0..economy_count {
                        let economy = self.investments[idx];
                        if economy.key.technology != endpoint {
                            continue;
                        }
                        let cost = economy.cost + setting.cost;
                        if cost > budget {
                            continue;
                        }
                        self.investments.push(Investment {
                            key: Key {
                                unit: Some(unit),
                                ..economy.key
                            },
                            cost,
                            benefit: economy.benefit + benefit,
                            source,
                            unit: Some(unit),
                            ..economy
                        });
                    }
                }
            }
        }
        let can_save = self.stage >= 5 && !threatened && !needs_recruits(analysis);
        let mut best = (0.55, i32::MIN, std::cmp::Reverse(usize::MAX));
        for &candidate in &self.investments {
            if candidate.key.technology == TechnologyType::Basic
                || (!can_save && candidate.cost > analysis.stars)
            {
                continue;
            }
            let value = (
                candidate.utility(analysis),
                -candidate.cost,
                std::cmp::Reverse(candidate.source),
            );
            if value > best {
                self.investment = Some(candidate);
                best = value;
            }
        }
        self.savings.reprice(
            view.state.settings.turn,
            analysis,
            self.investment,
            can_save,
        );
        if let Some(candidate) = self.investment {
            if candidate.cost > analysis.stars && self.savings.floor == 0 {
                self.investment = None;
            } else if let Some(technology) = candidate.technology {
                if candidate.cost <= analysis.stars
                    && !moves.iter().any(|m| {
                        m.move_type() == MoveType::Research && m.tech_type() == Ok(technology)
                    })
                {
                    self.investment = None;
                    self.savings.cancel("first prerequisite unavailable");
                }
            }
        }
    }

    fn adjacency_investments(
        &mut self,
        view: &Game,
        analysis: &Analysis,
        tribe: &TribeState,
        budget: i32,
    ) {
        if !tribe.cities.iter().any(|city| city.level >= 3) {
            return;
        }
        for (structure, technology, support) in [
            (
                StructureType::Forge,
                TechnologyType::Smithery,
                StructureType::Mine,
            ),
            (
                StructureType::Sawmill,
                TechnologyType::Mathematics,
                StructureType::LumberHut,
            ),
        ] {
            if self
                .inputs
                .iter()
                .filter(|i| i.structure == Some(support))
                .take(2)
                .count()
                < 2
            {
                continue;
            }
            let endpoint = resolve_tech_for_tribe(technology, tribe.tribe_type);
            let Some(route) = Route::new(tribe, endpoint) else {
                continue;
            };
            if route.cost > budget {
                continue;
            }
            let setting = get_structure_setting(structure);
            if setting
                .tribe_type
                .is_some_and(|kind| kind != tribe.tribe_type)
            {
                continue;
            }
            for (target, cell) in analysis.cells.iter().enumerate() {
                if cell.owner != analysis.player
                    || cell.city == MISSING
                    || cell.structure.is_some()
                    || !setting.terrain_types.contains(&cell.terrain)
                    || cell.unit.is_some_and(|unit| unit.owner != analysis.player)
                {
                    continue;
                }
                let city_index = cell.city;
                let city = &analysis.cities[city_index];
                let Some(original) = tribe.cities.iter().find(|c| c.idx as usize == city.idx)
                else {
                    continue;
                };
                if original.level < 3
                    || (original.level >= 4 && view.state.settings.mode == ModeType::Perfection)
                    || original._territory.iter().any(|idx| {
                        analysis
                            .cells
                            .get(*idx as usize)
                            .is_some_and(|cell| cell.structure == Some(structure))
                    })
                {
                    continue;
                }
                let mut cost = route.cost + setting.cost.unwrap_or(0);
                let mut gain = 0;
                let mut action = None;
                let mut count = 0;
                for neighbor in analysis.neighbors[target] {
                    if neighbor == MISSING {
                        continue;
                    }
                    let nearby = analysis.cells[neighbor];
                    if nearby.owner != analysis.player || nearby.city != city_index {
                        continue;
                    }
                    if nearby.structure == Some(support) {
                        gain += setting.reward_pop;
                        continue;
                    }
                    let Some(input) = self.inputs.iter().find(|input| {
                        input.target == neighbor
                            && input.structure == Some(support)
                            && (has_technology(&tribe.tech_vanilla, input.technology)
                                || route.includes(input.technology))
                    }) else {
                        continue;
                    };
                    cost += input.cost;
                    gain += input.population + setting.reward_pop;
                    count += 1;
                    if action.is_none() {
                        action = input.action;
                    }
                }
                if count < 2 || cost > budget {
                    continue;
                }
                let mut need = city.need;
                let mut giant = original.level >= 4;
                if original.level == 3
                    && view.state.settings.mode != ModeType::Perfection
                    && gain >= need + 2
                {
                    need += 2;
                    giant = true;
                }
                if gain < need {
                    continue;
                }
                self.investments.push(Investment {
                    key: Key {
                        technology: endpoint,
                        city: city.idx,
                        unit: None,
                        giant,
                    },
                    cost,
                    benefit: if giant { 32.0 } else { 12.0 },
                    action,
                    technology: route.first(),
                    source: city.idx,
                    unit: None,
                    population: gain,
                });
            }
        }
    }

    pub(super) fn investment_score(
        &self,
        view: &Game,
        analysis: &Analysis,
        action: &dyn Move,
        index: usize,
        baseline: f32,
    ) -> Option<f32> {
        let selected = self.investment.is_some_and(|candidate| {
            candidate.technology.is_some_and(|tech| {
                action.move_type() == MoveType::Research && action.tech_type() == Ok(tech)
            }) || (candidate.technology.is_none()
                && (candidate.action == Some(index)
                    || (action.move_type() == MoveType::Summon
                        && action.source_idx() == Ok(candidate.source)
                        && action.unit_type().ok() == candidate.unit)))
        });
        if selected
            && self
                .investment
                .is_some_and(|candidate| candidate.cost <= analysis.stars)
        {
            return Some(baseline.max(if needs_recruits(analysis) {
                55.0
            } else if action.move_type() == MoveType::Research {
                61.0
            } else {
                66.0
            }));
        }
        if self.savings.floor == 0 {
            return None;
        }
        let cost = action_cost(view, analysis, action);
        if cost > 0 && analysis.stars - cost < self.savings.floor {
            return Some(-1.0);
        }
        None
    }

    pub fn cancel(&mut self) {
        self.savings.cancel("explicit goal or reset");
        self.investment = None;
        self.reserve = 0;
    }

    #[cfg(feature = "strategist-study")]
    pub fn diagnostics(&self, view: &Game, analysis: &Analysis) -> serde_json::Value {
        serde_json::json!({"protected_floor": self.savings.floor, "saving_reason": self.savings.reason,
            "deadline": self.savings.deadline(), "selected":self.investment.map(|p|format!("{:?}",p.key)),
            "investments": self.investments.iter().map(|candidate| {
                let route = view.state.tribes.get(&analysis.player).and_then(|tribe| Route::new(tribe,candidate.key.technology));
                let shortfall = (candidate.cost - analysis.stars).max(0);
                let delay = if shortfall == 0 { Some(0) } else if analysis.income > 0 { Some((shortfall+analysis.income-1)/analysis.income) } else {None};
                let economic = if candidate.population == 0 {0.0} else if candidate.unit.is_none() {candidate.benefit} else {
                    self.investments.iter().find(|e|e.unit.is_none() && e.population==candidate.population
                        && e.key.technology==candidate.key.technology && e.key.city==candidate.key.city && e.key.giant==candidate.key.giant && e.cost + get_unit_setting(candidate.unit.unwrap()).cost == candidate.cost)
                        .map_or(0.0,|e|e.benefit)
                };
                serde_json::json!({
                "research_cost": route.map(|r|r.cost), "path": route.map(|r|r.technologies[..r.len].iter().rev().map(|t|format!("{t:?}")).collect::<Vec<_>>()),
                "economic":economic,"military":candidate.benefit-economic,"income_turns":delay,"utility":candidate.utility(analysis),
                "key": format!("{:?}", candidate.key), "cost": candidate.cost, "benefit": candidate.benefit,
                "population": candidate.population, "source": candidate.source,
                "technology": candidate.technology.map(|tech| format!("{:?}", tech)),
                "unit": candidate.unit.map(|unit| format!("{:?}", unit)),
            })}).collect::<Vec<_>>()})
    }
}

#[cfg(test)]
#[path = "investment_tests.rs"]
mod tests;
