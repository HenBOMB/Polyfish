use crate::Game;
use crate::moves::Move;
use crate::types::{MoveType, StructureType};

mod analysis;
mod budget;
pub use budget::TechnologyBudget;
mod economy;
mod goal;
mod growth;
mod orders;
pub use goal::{MacroGoal, OrderKind, PrepareTarget, SaveTarget, Stance};
mod knight;
mod pressure;
mod recruitment;

#[derive(Clone, Copy, Debug, Eq, PartialEq, clap::ValueEnum)]
pub enum Variant {
    Control,
    Movement,
    Expansion,
    Economy,
    Full,
}

pub struct Strategist {
    variant: Variant,
    stage: u8,
    observer: Option<(i32, i32)>,
    orders: orders::Orders,
    research_path: goal::ResearchPath,
    analysis: analysis::Analysis,
    economy: economy::Economy,
    growth: growth::Growth,
    recruitment: recruitment::Recruitment,
}

impl Strategist {
    pub fn new(variant: Variant) -> Self {
        Self {
            variant,
            stage: 6,
            observer: None,
            orders: Default::default(),
            research_path: Default::default(),
            analysis: Default::default(),
            economy: economy::Economy::new(variant == Variant::Full),
            growth: Default::default(),
            recruitment: Default::default(),
        }
    }

    /// Branch a live evaluation at the same observation history.
    pub fn fork(&self) -> Self {
        Self {
            stage: self.stage,
            economy: economy::Economy::new(self.variant == Variant::Full && self.stage >= 3),
            observer: self.observer,
            growth: self.growth.clone(),
            recruitment: self.recruitment.clone(),
            ..Self::new(self.variant)
        }
    }

    #[cfg(feature = "strategist-study")]
    pub fn with_study_stage(mut self, stage: u8) -> Self {
        assert!((1..=6).contains(&stage));
        self.stage = stage;
        self.economy = economy::Economy::new(self.variant == Variant::Full && stage >= 3);
        self
    }

    #[cfg(feature = "strategist-study")]
    pub fn diagnostics(&self, view: &Game, moves: &[Box<dyn Move>]) -> serde_json::Value {
        let recruits:Vec<_>=moves.iter().filter(|m|m.move_type()==MoveType::Summon).map(|m|{
            let source = m.source_idx().unwrap();
            serde_json::json!({"city":source,"unit":format!("{:?}",m.unit_type().unwrap()),"score":self.recruitment.score(&self.analysis,m.as_ref()),
                "pressure":self.recruitment.pressure(&self.analysis,source),"chain":self.recruitment.knight_chain(&self.analysis,source)})
        }).collect();
        serde_json::json!({"stage":self.stage,"stars":self.analysis.stars,"income":self.analysis.income,
            "pressure":self.recruitment.diagnostics(),"recruitment":recruits,"growth":self.growth.diagnostics(view,&self.analysis)})
    }

    #[cfg(feature = "strategist-study")]
    pub fn projected_kills(view: &Game, action: &dyn Move) -> Option<u8> {
        if !matches!(action.move_type(), MoveType::Step | MoveType::Attack) {
            return None;
        }
        let unit = crate::functions::get_unit_at(&view.state, action.source_idx().ok()? as i32)?;
        if unit.unit_type != crate::types::UnitType::Knight {
            return None;
        }
        let mut analysis = analysis::Analysis::default();
        analysis.prepare(view, &[]);
        Some(knight::projected(view, &analysis, action))
    }

    /// Select from observer-filtered moves in stable semantic order.
    pub fn choose(&mut self, view: &Game, moves: &[Box<dyn Move>]) -> Option<usize> {
        self.choose_with_goal(view, moves, None)
    }

    /// The goal applies to this decision only; a named tech is bought before captures.
    /// Comparison baselines ignore goals.
    pub fn choose_with_goal(
        &mut self,
        view: &Game,
        moves: &[Box<dyn Move>],
        goal: Option<&MacroGoal>,
    ) -> Option<usize> {
        if moves.is_empty() {
            return None;
        }
        if moves.len() == 1 && self.variant != Variant::Full {
            return Some(0);
        }
        let variant = self.variant;
        let goal = goal.filter(|_| variant == Variant::Full);
        let advanced = matches!(
            variant,
            Variant::Expansion | Variant::Economy | Variant::Full
        );
        let saving = matches!(variant, Variant::Economy | Variant::Full);
        if advanced {
            self.analysis.prepare(view, moves);
            if saving {
                self.economy.prepare(&self.analysis, moves);
            }
            if variant == Variant::Full {
                let player = view.current_player_id();
                let turn = view.turn();
                if self.observer.is_some_and(|(p, t)| p != player || t > turn) {
                    self.recruitment = Default::default();
                    self.growth = Default::default();
                }
                self.observer = Some((player, turn));
                self.recruitment
                    .prepare_turn(&self.analysis, turn, self.stage);
            }
        }
        let directive = goal.map(|goal| {
            self.orders.prepare(view, &self.analysis, moves, goal);
            (goal, goal.prepare_save(view, &mut self.research_path))
        });
        let autonomous = variant == Variant::Full
            && directive.as_ref().is_none_or(|(_, save)| {
                matches!(save, goal::PreparedSave::Technology(None)) && !self.orders.has_targets()
            });
        if autonomous {
            self.growth.prepare(
                view,
                &self.analysis,
                moves,
                &self.economy,
                &self.recruitment,
                self.stage,
            );
        } else if variant == Variant::Full {
            self.growth.cancel();
        }
        if moves.len() == 1 {
            return Some(0);
        }
        let paced = directive
            .as_ref()
            .is_some_and(|(goal, save)| goal.reserve_stars.is_some() && save.active_technology());
        let mut best_priority = 0;
        let has_other = moves.iter().any(|mv| mv.move_type() != MoveType::EndTurn);
        let mut best = if saving {
            moves
                .iter()
                .position(|mv| mv.move_type() == MoveType::EndTurn)
        } else {
            None
        };
        let mut best_score = if best.is_some() {
            0.0
        } else {
            f32::NEG_INFINITY
        };
        for (index, mv) in moves.iter().enumerate() {
            if has_other && mv.move_type() == MoveType::EndTurn && !saving {
                continue;
            }
            let contextual = if advanced && mv.move_type() == MoveType::Step {
                Some(self.analysis.step_score(mv.as_ref(), saving))
            } else if paced && mv.move_type() == MoveType::Summon {
                None
            } else if saving {
                self.economy.score(view, &self.analysis, mv.as_ref(), index)
            } else {
                None
            };
            let mut score = contextual.unwrap_or_else(|| {
                if variant == Variant::Full && mv.move_type() == MoveType::Summon {
                    self.recruitment.score(&self.analysis, mv.as_ref())
                } else {
                    crate::ai::scoring::score_move(view, mv.as_ref())
                }
            });
            if variant == Variant::Movement && friendly_city_step(view, mv.as_ref()) {
                score -= 43.0;
            }
            if autonomous {
                score = self
                    .growth
                    .score(view, &self.analysis, mv.as_ref(), index, score);
            }
            if autonomous
                && self.stage >= 4
                && matches!(mv.move_type(), MoveType::Step | MoveType::Attack)
            {
                score = knight::score(view, &self.analysis, mv.as_ref(), score);
            }
            let priority = if let Some((goal, save)) = &directive {
                let Some(order) = self.orders.priority(&self.analysis, mv.as_ref()) else {
                    continue;
                };
                if order > 0 && !save.active_technology() {
                    order
                } else {
                    let Some(spend) =
                        goal.spending_priority(view, &self.analysis, mv.as_ref(), score, save)
                    else {
                        continue;
                    };
                    order.max(spend)
                }
            } else {
                0
            };
            if score.is_finite() && (priority, score) > (best_priority, best_score) {
                best_priority = priority;
                best = Some(index);
                best_score = score;
            }
        }
        best
    }
}

fn friendly_city_step(view: &Game, mv: &dyn Move) -> bool {
    if mv.move_type() != MoveType::Step {
        return false;
    }
    let Ok(target) = mv.target_idx() else {
        return false;
    };
    view.state.tiles.get(&(target as i32)).is_some_and(|tile| {
        tile.owner == view.current_player_id()
            && crate::functions::get_structure_at(&view.state, target as i32)
                .is_some_and(|structure| structure.structure_type == StructureType::Village)
    })
}

#[cfg(test)]
mod tests;
