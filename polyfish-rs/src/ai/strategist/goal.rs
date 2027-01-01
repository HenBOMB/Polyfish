use super::{analysis::Analysis, economy::action_cost};
use crate::Game;
use crate::moves::Move;
use crate::settings::technology::{has_technology, resolve_tech_for_tribe, technology_setting};
use crate::types::{AbilityType, MoveType, StructureType, TechnologyType};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OrderKind {
    Expand,
    Attack,
    Defend,
    Reach,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stance {
    #[default]
    Grow,
    Arm,
    Unlock,
    Save,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaveTarget {
    #[serde(default)]
    pub cost: i32,
    #[serde(default)]
    pub tech_cost: i32,
    #[serde(default)]
    pub structure_cost: i32,
    #[serde(default)]
    pub structure_unit_cost: i32,
    #[serde(deserialize_with = "deserialize_technology")]
    pub tech: TechnologyType,
    #[serde(default)]
    pub structure: StructureType,
}

fn deserialize_technology<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<TechnologyType, D::Error> {
    use strum::IntoEnumIterator;
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Input {
        Id(TechnologyType),
        Name(String),
    }
    match Input::deserialize(deserializer)? {
        Input::Id(tech) => Ok(tech),
        Input::Name(name) => TechnologyType::iter()
            .find(|tech| format!("{tech:?}").eq_ignore_ascii_case(&name))
            .ok_or_else(|| serde::de::Error::custom(format!("unknown technology: {name}"))),
    }
}

pub(super) enum PreparedSave {
    Plain,
    Structure {
        plan: SaveTarget,
        research: Vec<TechnologyType>,
    },
    Technology(Option<TechnologyType>),
}

impl PreparedSave {
    pub(super) fn active_technology(&self) -> bool {
        matches!(self, Self::Technology(Some(_)))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrepareTarget {
    pub city: i32,
    pub deficit: i32,
}

/// A caller-owned directive. Pass the current goal on every decision until it changes.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MacroGoal {
    #[serde(default)]
    pub orders: Vec<(OrderKind, i32)>,
    #[serde(default)]
    pub stance: Stance,
    pub save_target: Option<SaveTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve_stars: Option<i32>,
    pub prepare: Option<PrepareTarget>,
}

impl std::str::FromStr for MacroGoal {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, String> {
        let goal: Self = serde_json::from_str(value).map_err(|e| e.to_string())?;
        if goal.orders.iter().any(|(_, tile)| *tile < 0)
            || goal.prepare.is_some_and(|p| p.city < 0 || p.deficit < 0)
            || goal.save_target.is_some_and(|t| {
                t.cost < 0 || t.tech_cost < 0 || t.structure_cost < 0 || t.structure_unit_cost < 0
            })
        {
            return Err("goal indices, costs and deficits must be nonnegative".into());
        }
        if goal.reserve_stars.is_some_and(|reserve| reserve < 0) {
            return Err("reserve_stars must be nonnegative".into());
        }
        if goal.reserve_stars.is_some() && goal.technology_target().is_none() {
            return Err("reserve_stars requires a technology-only Save target".into());
        }
        Ok(goal)
    }
}

impl MacroGoal {
    pub(crate) fn technology_target(&self) -> Option<TechnologyType> {
        self.save_target
            .filter(|target| self.stance == Stance::Save && target.structure == StructureType::None)
            .map(|target| target.tech)
    }

    /// Save for a technology and its prerequisites, then resume ordinary spending.
    pub fn save_for_technology(tech: TechnologyType) -> Self {
        Self {
            stance: Stance::Save,
            save_target: Some(SaveTarget {
                tech,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    pub(super) fn prepare_save(&self, view: &Game, path: &mut ResearchPath) -> PreparedSave {
        let Some(plan) = self.save_target.filter(|_| self.stance == Stance::Save) else {
            return PreparedSave::Plain;
        };
        if plan.structure == StructureType::None {
            return PreparedSave::Technology(path.next(view, plan.tech));
        }
        let mut research = Vec::new();
        if let Some(tribe) = view.state.tribes.get(&view.current_player_id()) {
            let mut next = Some(plan.tech);
            for _ in 0..=3 {
                let Some(tech) = next else { break };
                let tech = resolve_tech_for_tribe(tech, tribe.tribe_type);
                if has_technology(&tribe.tech_vanilla, tech) {
                    break;
                }
                research.push(tech);
                let setting = technology_setting(tech);
                next = setting.requires.or_else(|| {
                    setting
                        .replaces_tech
                        .and_then(|t| technology_setting(t).requires)
                });
            }
        }
        PreparedSave::Structure { plan, research }
    }

    pub(super) fn spending_priority(
        &self,
        view: &Game,
        board: &Analysis,
        mv: &dyn Move,
        score: f32,
        prepared: &PreparedSave,
    ) -> Option<i32> {
        use MoveType::{Ability, Build, Harvest, Research, Summon};
        match (self.stance, mv.move_type()) {
            (Stance::Grow, Build | Harvest) if score > 0.0 => Some(10),
            (Stance::Arm, Summon) => Some(10),
            (Stance::Arm, MoveType::Step)
                if score > 0.0
                    && board.stars
                        >= crate::settings::get_unit_setting(crate::types::UnitType::Warrior)
                            .cost
                    && mv.source_idx().is_ok_and(|idx| {
                        board.cells.get(idx).is_some_and(|cell| {
                            cell.owner == board.player
                                && cell.structure == Some(StructureType::Village)
                                && cell.danger == 0
                        })
                    }) =>
            {
                Some(9)
            }
            (Stance::Unlock, Research) => Some(10),
            (Stance::Save, Build | Harvest | Summon | Research | Ability) => {
                match prepared {
                    PreparedSave::Technology(None) => return Some(0),
                    PreparedSave::Technology(Some(tech))
                        if mv.move_type() == Research && mv.tech_type() == Ok(*tech) =>
                    {
                        return Some(110);
                    }
                    PreparedSave::Technology(Some(_))
                        if mv.move_type() == Summon && score > 0.0 =>
                    {
                        if let Some(reserve) = self.reserve_stars.filter(|reserve| *reserve >= 0) {
                            let cost = action_cost(view, board, mv);
                            return (board.stars.saturating_sub(cost) >= reserve).then_some(0);
                        }
                    }
                    PreparedSave::Structure { plan, research } => {
                        if mv.move_type() == Build && mv.structure_type() == Ok(plan.structure) {
                            return Some(12);
                        }
                        if (mv.move_type() == Research
                            && mv.tech_type().is_ok_and(|tech| research.contains(&tech)))
                            || (mv.move_type() == Build
                                && mv.structure_type().is_ok_and(|kind| {
                                    crate::settings::get_structure_setting(plan.structure)
                                        .adjacent_types
                                        .contains(&kind)
                                }))
                        {
                            return Some(10);
                        }
                    }
                    _ => {}
                }
                let paid_ability = mv.move_type() == Ability
                    && mv.ability_type().is_ok_and(|kind| {
                        matches!(
                            kind,
                            AbilityType::BurnForest
                                | AbilityType::GrowForest
                                | AbilityType::EstablishEmbassy
                                | AbilityType::EnchantAnimal
                        )
                    });
                let cost = action_cost(view, board, mv);
                if paid_ability
                    || (cost > 0
                        && match prepared {
                            PreparedSave::Structure { plan, .. } => board.stars - cost < plan.cost,
                            _ => true,
                        })
                {
                    return None;
                }
                Some(0)
            }
            _ => Some(0),
        }
    }
}

#[derive(Default)]
pub(super) struct ResearchPath {
    key: Option<(crate::types::TribeType, TechnologyType, [u64; 4])>,
    next: Option<TechnologyType>,
}

impl ResearchPath {
    fn next(&mut self, view: &Game, target: TechnologyType) -> Option<TechnologyType> {
        let tribe = view.state.tribes.get(&view.current_player_id())?;
        // Only the route is cached. Live legal moves determine affordability on each decision.
        let mut owned = [0u64; 4];
        for entry in &tribe.tech_vanilla {
            let id = entry.tech_type as u8 as usize;
            owned[id / 64] |= 1 << (id % 64);
        }
        let key = (tribe.tribe_type, target, owned);
        if self.key != Some(key) {
            self.next = technology_route(tribe, target).and_then(|route| route.first().copied());
            self.key = Some(key);
        }
        self.next
    }
}

/// The technologies still needed to unlock the target, in legal research order.
pub fn technology_route(
    tribe: &crate::states::TribeState,
    target: TechnologyType,
) -> Option<Vec<TechnologyType>> {
    use TechnologyType::{Basic, BeyondComprehension};
    let target = resolve_tech_for_tribe(target, tribe.tribe_type);
    if matches!(target, Basic | BeyondComprehension)
        || technology_setting(target)
            .tribe_type
            .is_some_and(|kind| kind != tribe.tribe_type)
    {
        return None;
    }
    if tribe
        .tech_vanilla
        .iter()
        .any(|entry| entry.tech_type == target)
    {
        return Some(Vec::new());
    }
    let slot = |tech: TechnologyType| tech as u8 as usize;
    let mut seen = [false; 256];
    let mut previous = [None; 256];
    let mut queue: Vec<_> = tribe
        .tech_vanilla
        .iter()
        .map(|entry| entry.tech_type)
        .collect();
    queue.sort_by_key(|tech| *tech as i8);
    queue.dedup();
    for &tech in &queue {
        seen[slot(tech)] = true;
    }
    let mut head = 0;
    while head < queue.len() && !seen[slot(target)] {
        let tech = queue[head];
        head += 1;
        for next in crate::moves::research::research_neighbors(tech, tribe.tribe_type) {
            if !seen[slot(next)] {
                seen[slot(next)] = true;
                previous[slot(next)] = Some(tech);
                queue.push(next);
            }
        }
    }
    if !seen[slot(target)] {
        return None;
    }
    let mut next = target;
    let mut route = Vec::new();
    while let Some(parent) = previous[slot(next)] {
        route.push(next);
        next = parent;
    }
    route.reverse();
    Some(route)
}
