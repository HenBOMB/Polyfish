//! Keep authoritative state outside the policy, including when an observed move is unavailable.
use super::strategist::{MacroGoal, Strategist, TechnologyBudget};
use crate::{Action, Decision, Game, moves::Move};
use anyhow::{Result, ensure};
use rustc_hash::FxHashSet;

#[derive(Clone, Copy, Debug, Eq, PartialEq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum FixedOpponent {
    /// Matched Greedy scorer with the same action filter and tie order as Strategist.
    Greedy,
    Strategist,
}

impl FixedOpponent {
    pub fn agent(self) -> FixedAgent {
        match self {
            Self::Greedy => FixedAgent::Greedy,
            Self::Strategist => FixedAgent::Strategist(Box::default()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Greedy => "greedy",
            Self::Strategist => "strategist",
        }
    }
}

pub enum FixedAgent {
    Greedy,
    Strategist(Box<Strategist>),
}

impl FixedAgent {
    pub fn choose(&mut self, view: &Game, moves: &[Box<dyn Move>]) -> Option<usize> {
        self.choose_with_goal(view, moves, None)
    }

    pub fn choose_with_goal(
        &mut self,
        view: &Game,
        moves: &[Box<dyn Move>],
        goal: Option<&MacroGoal>,
    ) -> Option<usize> {
        match self {
            Self::Strategist(agent) => agent.choose_with_goal(view, moves, goal),
            Self::Greedy => matched_greedy(view, moves),
        }
    }

    #[cfg(feature = "strategist-study")]
    pub fn diagnostics(&self, view: &Game, moves: &[Box<dyn Move>]) -> serde_json::Value {
        match self {
            Self::Strategist(agent) => agent.diagnostics(view, moves),
            Self::Greedy => serde_json::Value::Null,
        }
    }

    pub fn fork(&self) -> Self {
        match self {
            Self::Strategist(agent) => Self::Strategist(Box::new(agent.fork())),
            Self::Greedy => Self::Greedy,
        }
    }
}

// Use Greedy's scorer with the same observation, action order and tie break as the study.
fn matched_greedy(view: &Game, moves: &[Box<dyn Move>]) -> Option<usize> {
    let mut best = None;
    let mut score = f32::NEG_INFINITY;
    let mut end_turn = None;
    for (i, mv) in moves.iter().enumerate() {
        if mv.move_type() == crate::MoveType::EndTurn {
            end_turn.get_or_insert(i);
            continue;
        }
        let candidate = crate::ai::scoring::score_move(view, mv.as_ref());
        if candidate.is_finite() && candidate > score {
            best = Some(i);
            score = candidate;
        }
    }
    best.or(end_turn)
}

pub fn select(agent: &mut Strategist, decision: &Decision<'_>) -> Result<Box<dyn Move>> {
    select_with_goal(agent, decision, None)
}

pub fn select_with_goal(
    agent: &mut Strategist,
    decision: &Decision<'_>,
    goal: Option<&MacroGoal>,
) -> Result<Box<dyn Move>> {
    let mut input = Input::new(decision)?;
    let index = agent
        .choose_with_goal(&input.view, &input.moves, goal)
        .ok_or_else(|| anyhow::anyhow!("no action for fixed opponent"))?;
    ensure!(
        index < input.moves.len(),
        "invalid fixed opponent index {index}"
    );
    Ok(input.moves.swap_remove(index))
}

/// For paired studies that commit each selection or discard the game on error.
pub fn select_for_study(
    agent: &mut FixedAgent,
    decision: &Decision<'_>,
    goal: Option<&MacroGoal>,
    budget: Option<&mut TechnologyBudget>,
) -> Result<Box<dyn Move>> {
    let FixedAgent::Strategist(agent) = agent else {
        let mut input = Input::new(decision)?;
        let index = matched_greedy(&input.view, &input.moves)
            .ok_or_else(|| anyhow::anyhow!("no action for Greedy"))?;
        return Ok(input.moves.swap_remove(index));
    };
    let (Some(goal), Some(budget)) = (goal, budget) else {
        return select_with_goal(agent, decision, goal);
    };
    let view = decision.game();
    let effective = budget.goal_for_decision(view, goal);
    let choice = select_with_goal(agent, decision, Some(&effective))?;
    if choice.move_type() == crate::MoveType::Research {
        let tribe = &view.state.tribes[&view.current_player_id()];
        let tech = choice.tech_type().map_err(anyhow::Error::msg)?;
        budget.record_research(crate::functions::get_tech_cost(tribe, tech));
    }
    Ok(choice)
}

pub fn check_saving_pace(goal: Option<&MacroGoal>, pace: Option<i32>) -> Result<()> {
    if let Some(pace) = pace {
        ensure!(
            pace > 0
                && goal
                    .is_some_and(|g| g.technology_target().is_some() && g.reserve_stars.is_none()),
            "--fixed-save-per-turn requires a positive pace and a technology-only Save goal without reserve_stars"
        );
    }
    Ok(())
}

pub struct Input {
    pub view: Game,
    pub moves: Vec<Box<dyn Move>>,
}

// Only commands originating from live moves are keyed here, never replay outcomes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
struct Key(u8, i32, i32, i32);

fn key(mv: &dyn Move) -> Result<Key> {
    Ok(match Action::from_move(mv)? {
        Action::EndTurn => Key(0, 0, 0, 0),
        Action::Step { source, target } => Key(1, source, target, 0),
        Action::Attack { source, target } => Key(2, source, target, 0),
        Action::Capture { source, .. } => Key(3, source, 0, 0),
        Action::Build { target, structure } => Key(4, target, structure as i32, 0),
        Action::Harvest { target } => Key(5, target, 0, 0),
        Action::Research { technology } => Key(6, technology as i32, 0, 0),
        Action::Summon { target, unit } => Key(7, target, unit as i32, 0),
        Action::Upgrade { source, unit } => Key(8, source, unit as i32, 0),
        Action::Ability {
            source,
            target,
            ability,
        } => Key(
            9,
            source.unwrap_or(-1),
            target.unwrap_or(-1),
            ability as i32,
        ),
        Action::Reward { target, reward, .. } => Key(10, target, reward as i32, 0),
        Action::Resign => anyhow::bail!("resignation is not a policy action"),
    })
}

/// Keep the learner's observed move order while masking impossible root actions.
pub(crate) fn retain_live(observed: &mut Vec<Box<dyn Move>>, live: &[Box<dyn Move>]) {
    let allowed: FxHashSet<_> = live
        .iter()
        .map(|mv| key(mv.as_ref()).expect("generated live command"))
        .collect();
    observed.retain(|mv| allowed.contains(&key(mv.as_ref()).expect("generated search command")));
}

pub(crate) fn search_root_moves(game: &Game, live: Option<&[Box<dyn Move>]>) -> Vec<Box<dyn Move>> {
    let mut moves = game.legal_moves();
    if let Some(live) = live {
        retain_live(&mut moves, live);
    }
    moves
}

impl Input {
    pub fn new(decision: &Decision<'_>) -> Result<Self> {
        let game = decision.game();
        let view = crate::research::observation(game, game.current_player_id());
        let root = decision.search_moves();
        if root.is_empty() || crate::functions::is_game_over(&game.state) {
            return Ok(Self {
                view,
                moves: Vec::new(),
            });
        }
        let mut allowed = FxHashSet::with_capacity_and_hasher(root.len(), Default::default());
        for mv in root {
            let k = key(mv.as_ref())?;
            ensure!(allowed.insert(k), "ambiguous live action {k:?}");
        }
        let mut common = Vec::with_capacity(root.len());
        for mv in view.legal_moves() {
            let k = key(mv.as_ref())?;
            if allowed.remove(&k) {
                common.push((k, mv));
            }
        }
        ensure!(
            !common.is_empty(),
            "no common actions on turn {} for seat {}",
            game.turn(),
            game.current_player_id()
        );
        common.sort_unstable_by_key(|entry| entry.0);
        let moves = common.into_iter().map(|(_, mv)| mv).collect();
        Ok(Self { view, moves })
    }

    pub fn action(&self, index: usize) -> Result<Action> {
        let mv = self
            .moves
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("invalid policy index {index}"))?;
        Ok(Action::from_move(mv.as_ref())?)
    }
}
