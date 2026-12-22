use crate::Game;
use crate::moves::Move;
use crate::types::MoveType;

mod analysis;
mod budget;
pub use budget::TechnologyBudget;
mod economy;
mod goal;
mod growth;
mod orders;
pub use goal::{MacroGoal, OrderKind, PrepareTarget, SaveTarget, Stance, technology_route};
mod knight;
mod pressure;
mod recruitment;

#[derive(Default)]
pub struct Strategist {
    observer: Option<(i32, i32)>,
    orders: orders::Orders,
    research_path: goal::ResearchPath,
    analysis: analysis::Analysis,
    economy: economy::Economy,
    growth: growth::Growth,
    recruitment: recruitment::Recruitment,
}

impl Strategist {
    pub fn new() -> Self {
        Self::default()
    }

    /// Branch a live evaluation at the same observation history.
    pub fn fork(&self) -> Self {
        Self {
            observer: self.observer,
            growth: self.growth.clone(),
            recruitment: self.recruitment.clone(),
            ..Self::new()
        }
    }

    #[cfg(feature = "strategist-study")]
    pub fn diagnostics(&self, view: &Game, moves: &[Box<dyn Move>]) -> serde_json::Value {
        let recruits:Vec<_>=moves.iter().filter(|m|m.move_type()==MoveType::Summon).map(|m|{
            let source = m.source_idx().unwrap();
            serde_json::json!({"city":source,"unit":format!("{:?}",m.unit_type().unwrap()),"score":self.recruitment.score(&self.analysis,m.as_ref()),
                "pressure":self.recruitment.pressure(&self.analysis,source),"chain":self.recruitment.knight_chain(&self.analysis,source)})
        }).collect();
        serde_json::json!({"stars":self.analysis.stars,"income":self.analysis.income,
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
    pub fn choose_with_goal(
        &mut self,
        view: &Game,
        moves: &[Box<dyn Move>],
        goal: Option<&MacroGoal>,
    ) -> Option<usize> {
        self.choose_impl(view, moves, goal, None)
    }

    /// Return the autonomous choice and its scoring of the same legal list.
    pub fn choose_and_score(
        &mut self,
        view: &Game,
        moves: &[Box<dyn Move>],
    ) -> (Option<usize>, Vec<f32>) {
        let mut scores = vec![f32::NEG_INFINITY; moves.len()];
        let choice = self.choose_impl(view, moves, None, Some(&mut scores));
        (choice, scores)
    }

    /// The named technology for the investment selected on the latest observation.
    pub fn funding_target(&self) -> Option<crate::types::TechnologyType> {
        self.growth.funding_target()
    }

    fn choose_impl(
        &mut self,
        view: &Game,
        moves: &[Box<dyn Move>],
        goal: Option<&MacroGoal>,
        mut scores: Option<&mut [f32]>,
    ) -> Option<usize> {
        if moves.is_empty() {
            return None;
        }
        self.analysis.prepare(view, moves);
        self.economy.prepare(&self.analysis, moves);
        let player = view.current_player_id();
        let turn = view.turn();
        if self.observer.is_some_and(|(p, t)| p != player || t > turn) {
            self.recruitment = Default::default();
            self.growth = Default::default();
        }
        self.observer = Some((player, turn));
        self.recruitment.prepare_turn(&self.analysis, turn);
        let directive = goal.map(|goal| {
            self.orders.prepare(view, &self.analysis, moves, goal);
            (goal, goal.prepare_save(view, &mut self.research_path))
        });
        let autonomous = directive.as_ref().is_none_or(|(_, save)| {
            matches!(save, goal::PreparedSave::Technology(None)) && !self.orders.has_targets()
        });
        if autonomous {
            self.growth.prepare(
                view,
                &self.analysis,
                moves,
                &self.economy,
                &self.recruitment,
            );
        } else {
            self.growth.cancel();
        }
        if moves.len() == 1 {
            if let Some(scores) = scores {
                scores[0] = 0.0;
            }
            return Some(0);
        }
        let paced = directive
            .as_ref()
            .is_some_and(|(goal, save)| goal.reserve_stars.is_some() && save.active_technology());
        let mut best_priority = 0;
        let mut best = moves
            .iter()
            .position(|mv| mv.move_type() == MoveType::EndTurn);
        let mut best_score = if best.is_some() {
            0.0
        } else {
            f32::NEG_INFINITY
        };
        for (index, mv) in moves.iter().enumerate() {
            let contextual = match mv.move_type() {
                MoveType::Step => Some(self.analysis.step_score(mv.as_ref())),
                MoveType::Summon if paced => None,
                _ => self.economy.score(view, &self.analysis, mv.as_ref(), index),
            };
            let mut score = contextual.unwrap_or_else(|| {
                if mv.move_type() == MoveType::Summon {
                    self.recruitment.score(&self.analysis, mv.as_ref())
                } else {
                    crate::ai::scoring::score_move(view, mv.as_ref())
                }
            });
            if autonomous {
                score = self
                    .growth
                    .score(view, &self.analysis, mv.as_ref(), index, score);
            }
            if autonomous && matches!(mv.move_type(), MoveType::Step | MoveType::Attack) {
                score = knight::score(view, &self.analysis, mv.as_ref(), score);
            }
            if let Some(scores) = scores.as_deref_mut() {
                scores[index] = score;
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

#[cfg(test)]
mod tests;
