use super::goal::MacroGoal;
use crate::Game;
use crate::settings::technology::{resolve_tech_for_tribe, technology_setting};
use crate::types::{TechnologyType, TribeType};

#[derive(Clone, Copy, Debug)]
struct TurnBudget {
    player: i32,
    tribe: TribeType,
    target: TechnologyType,
    turn: i32,
    reserve: i32,
}

/// Caller-owned savings accounting. Create a fresh budget for every game or replay.
#[derive(Clone, Debug)]
pub struct TechnologyBudget {
    stars_per_turn: i32,
    current: Option<TurnBudget>,
}

impl TechnologyBudget {
    pub fn new(stars_per_turn: i32) -> Result<Self, String> {
        if stars_per_turn <= 0 {
            return Err("technology savings per turn must be positive".into());
        }
        Ok(Self {
            stars_per_turn,
            current: None,
        })
    }

    /// Call on every own decision, including removed or changed goals.
    pub fn goal_for_decision(&mut self, view: &Game, goal: &MacroGoal) -> MacroGoal {
        let mut result = goal.clone();
        result.reserve_stars = None;
        let player = view.current_player_id();
        let Some((target, tribe)) = goal.technology_target().zip(view.state.tribes.get(&player))
        else {
            self.current = None;
            return result;
        };
        let resolved = resolve_tech_for_tribe(target, tribe.tribe_type);
        if matches!(
            resolved,
            TechnologyType::Basic | TechnologyType::BeyondComprehension
        ) || technology_setting(resolved)
            .tribe_type
            .is_some_and(|kind| kind != tribe.tribe_type)
            || tribe
                .tech_vanilla
                .iter()
                .any(|entry| entry.tech_type == resolved)
        {
            self.current = None;
            return result;
        }
        let turn = view.turn();
        let reserve = match self.current {
            Some(previous)
                if previous.player == player
                    && previous.tribe == tribe.tribe_type
                    && previous.target == target
                    && previous.turn <= turn =>
            {
                previous.reserve.saturating_add(if previous.turn < turn {
                    self.stars_per_turn
                } else {
                    0
                })
            }
            _ => self.stars_per_turn,
        }
        .min(tribe.stars.max(0));
        self.current = Some(TurnBudget {
            player,
            tribe: tribe.tribe_type,
            target,
            turn,
            reserve,
        });
        result.reserve_stars = Some(reserve);
        result
    }

    /// Debit only after committing required research, using its actual purchase price.
    pub fn record_research(&mut self, cost: i32) {
        if let Some(current) = &mut self.current {
            current.reserve = current.reserve.saturating_sub(cost.max(0)).max(0);
        }
    }
}
