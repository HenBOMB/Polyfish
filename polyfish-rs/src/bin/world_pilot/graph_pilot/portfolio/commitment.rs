use super::{Board, FixedPolicy, Game, Order, Strategist, TechnologyType, fork_panel};
use crate::terminal::result_of;
use polyfish::ai::strategist::technology_route;
use polyfish::functions::{
    get_capital_city, get_chebyshev_distance, get_tech_cost, get_tribe_spt, get_unit_at,
    is_game_over,
};
use polyfish::moves::Move;
use polyfish::research::observation;
use polyfish::settings::get_unit_setting;
use polyfish::types::MoveType;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const HORIZON: usize = 5;
const TARGETS: [TechnologyType; 6] = [
    TechnologyType::Chivalry,
    TechnologyType::Mathematics,
    TechnologyType::Smithery,
    TechnologyType::Roads,
    TechnologyType::Forestry,
    TechnologyType::Farming,
];

#[derive(Clone, Copy, Deserialize, Eq, PartialEq, Serialize)]
pub(super) struct Spec {
    target: Option<TechnologyType>,
    keep: usize,
    #[serde(default)]
    paced: bool,
    #[serde(default)]
    strategy: Strategy,
}

#[derive(Clone, Copy, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Strategy {
    #[default]
    Normal,
    Expand,
    DefendCapital,
}

impl Spec {
    pub(super) fn can_continue(self, view: &Game) -> bool {
        let pov = view.current_player_id();
        if let Some(target) = self.target {
            return view
                .state
                .tribes
                .get(&pov)
                .and_then(|tribe| technology_route(tribe, target))
                .is_some_and(|route| !route.is_empty());
        }
        self.strategy != Strategy::DefendCapital || get_capital_city(&view.state, pov).is_some()
    }
}

#[derive(Serialize)]
struct Opportunity {
    target: TechnologyType,
    turns_to_fund: i32,
    route: Vec<TechnologyType>,
}

pub(super) fn opportunities(view: &Game) -> Value {
    let tribe = &view.state.tribes[&view.current_player_id()];
    let income = get_tribe_spt(&view.state, tribe).max(1);
    let funding: Vec<_> = TARGETS
        .into_iter()
        .filter_map(|target| {
            let route = technology_route(tribe, target)?;
            let cost: i32 = route.iter().map(|&tech| get_tech_cost(tribe, tech)).sum();
            let turns_to_fund = (cost - tribe.stars + income - 1) / income;
            ((2..=4).contains(&turns_to_fund) && (1..=3).contains(&route.len())).then_some(
                Opportunity {
                    target,
                    turns_to_fund,
                    route,
                },
            )
        })
        .collect();
    json!(funding)
}

pub(super) struct Branch {
    pub(super) root: String,
    pub(super) index: usize,
    spec: Spec,
    pov: i32,
    opponent: FixedPolicy,
    pub(super) actions: Vec<Value>,
    rounds: Vec<Value>,
    prior_rounds: usize,
    probe: bool,
}

impl Branch {
    pub(super) fn new(
        root: String,
        index: usize,
        view: &Game,
        spec: Spec,
        opponent: FixedPolicy,
        previous: Option<Spec>,
    ) -> Result<Self, String> {
        let valid = match spec.strategy {
            Strategy::Normal => {
                matches!((spec.target, spec.keep), (None, 0) | (Some(_), 1 | 3 | 5))
            }
            Strategy::Expand | Strategy::DefendCapital => {
                spec.target.is_none() && spec.keep == HORIZON
            }
        };
        if !valid
            || spec.target.is_some_and(|target| {
                if previous == Some(spec) && spec.can_continue(view) {
                    return false;
                }
                !opportunities(view)
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|row| row["target"] == json!(target))
            })
        {
            return Err("invalid or already affordable funding commitment".into());
        }
        Ok(Self {
            root,
            index,
            spec,
            pov: view.current_player_id(),
            opponent,
            actions: Vec::new(),
            rounds: Vec::new(),
            prior_rounds: 0,
            probe: false,
        })
    }

    pub(super) fn exchange(&self) -> usize {
        self.prior_rounds + self.rounds.len()
    }

    pub(super) fn advance_live(&mut self) -> bool {
        self.prior_rounds += 1;
        self.actions.clear();
        self.prior_rounds < HORIZON
    }

    pub(super) fn spec(&self) -> Spec {
        self.spec
    }

    pub(super) fn capital(&self, game: &Game) -> Option<i32> {
        get_capital_city(&game.state, self.pov).map(|city| city.idx)
    }

    pub(super) fn probe(&self, index: usize) -> Self {
        Self {
            root: self.root.clone(),
            index,
            spec: self.spec,
            pov: self.pov,
            opponent: self.opponent,
            actions: Vec::new(),
            rounds: Vec::new(),
            prior_rounds: self.exchange(),
            probe: true,
        }
    }

    pub(super) fn active_order(&self, view: &Game) -> Option<Order> {
        let target = self
            .spec
            .target
            .filter(|_| self.exchange() < self.spec.keep)?;
        let tribe = view.state.tribes.get(&self.pov)?;
        let route = technology_route(tribe, target)?;
        let capital = get_capital_city(&view.state, self.pov)?.idx;
        // Suspend optional savings when a visible enemy is near the capital.
        (!route.is_empty() && nearest_enemy(view, self.pov, capital) > 2)
            .then_some(Order::for_technology(target))
    }

    pub(super) fn funding_payments_left(&self) -> i32 {
        if self.spec.paced {
            HORIZON.saturating_sub(self.exchange() + 1) as i32
        } else {
            0
        }
    }

    pub(super) fn finish_exchange(
        &mut self,
        board: &mut Board,
        turn: super::TurnTrace,
    ) -> Result<Option<Value>, String> {
        let mut bots = board.bots.each_ref().map(Strategist::fork);
        let funding = facts(
            &observation(&board.game, self.pov),
            self.pov,
            self.spec.target,
        );
        if !is_game_over(&board.game.state) {
            if board.game.current_player_id() == self.pov {
                return Err("commitment rollout failed to hand over the turn".into());
            }
            fork_panel::fixed_turn(&mut board.game, &mut board.events, self.opponent, &mut bots)?;
            let enemy = (2 - self.pov) as usize;
            board.bots[enemy] = bots[enemy].fork();
        }
        let terminal = is_game_over(&board.game.state);
        let result = if terminal {
            Some((result_of(&board.game, self.pov).0 + 1.) / 2.)
        } else {
            None
        };
        let rounds = self.exchange() + 1;
        self.rounds.push(json!({
            "horizon": rounds, "turn": turn.turn, "orders": turn.selected.iter().map(|&i| turn.candidates[i]).collect::<Vec<_>>(),
            "actions": std::mem::take(&mut self.actions), "facts_after_own_turn": funding,
            "facts": facts(&observation(&board.game, self.pov), self.pov, self.spec.target),
            "packed": board.packed(self.pov)?, "result": result,
        }));
        if !terminal && !self.probe && rounds < HORIZON {
            return Ok(None);
        }
        for _ in 0..2 * (board.game.state.settings.max_turns + 2) {
            if is_game_over(&board.game.state) {
                break;
            }
            let policy = if board.game.current_player_id() == self.pov {
                FixedPolicy::Strategist
            } else {
                self.opponent
            };
            fork_panel::fixed_turn(&mut board.game, &mut board.events, policy, &mut bots)?;
        }
        if !is_game_over(&board.game.state) {
            return Err("commitment continuation failed to end".into());
        }
        let (result, _, elimination) = result_of(&board.game, self.pov);
        Ok(Some(json!({
            "terminal":true,"id":format!("{}:{}",self.root,self.index),"root":self.root,
            "branch":self.index,"seed":board.seed,"seat":self.pov,"spec":self.spec,
            "rounds":self.rounds,"value":(result + 1.) / 2.,
            "outcome":board.events.outcome(&board.game, elimination),
        })))
    }
}

fn nearest_enemy(view: &Game, pov: i32, tile: i32) -> i32 {
    view.state.tribes[&(3 - pov)]
        .units
        .iter()
        .map(|unit| get_chebyshev_distance(unit.coords.idx, tile, view.map_size()))
        .min()
        .unwrap_or(view.map_size())
}

fn facts(view: &Game, pov: i32, target: Option<TechnologyType>) -> Value {
    let tribe = &view.state.tribes[&pov];
    let enemy = &view.state.tribes[&(3 - pov)];
    let original = tribe.starting_tile_coords.idx;
    let occupant = get_unit_at(&view.state, original);
    let friendly = occupant.filter(|unit| unit.owner == pov);
    let route = target.and_then(|tech| technology_route(tribe, tech));
    let known_tech: Vec<_> = tribe
        .tech_vanilla
        .iter()
        .map(|tech| tech.tech_type)
        .collect();
    let army = |units: &[polyfish::states::UnitState]| {
        units
            .iter()
            .map(|unit| get_unit_setting(unit.unit_type).cost)
            .sum::<i32>()
    };
    json!({
        "stars":tribe.stars,"income":get_tribe_spt(&view.state,tribe),"tech":known_tech,
        "cities":tribe.cities.len(),"units":tribe.units.len(),"army":army(&tribe.units),
        "visible_enemy_cities":enemy.cities.len(),"visible_enemy_units":enemy.units.len(),"visible_enemy_army":army(&enemy.units),
        "owned_tiles":view.state.tiles.values().filter(|tile|tile.owner==pov).count(),
        "known_tiles":view.state.tiles.values().filter(|tile|tile.explorers.contains(&pov)).count(),
        "capital_owned":view.state.tiles.get(&original).is_some_and(|tile|tile.owner==pov),
        "capital_sieged":occupant.is_some_and(|unit|unit.owner!=pov),
        "garrison_hp":friendly.map_or(0.0,|unit|unit.health),
        "nearest_enemy":nearest_enemy(view,pov,original),
        "nearest_support":tribe.units.iter().filter(|unit|unit.coords.idx != original)
            .map(|unit|get_chebyshev_distance(unit.coords.idx,original,view.map_size())).min().unwrap_or(view.map_size()),
        "route":route,
        "route_cost":route.as_ref().map(|techs| techs.iter().map(|&tech|get_tech_cost(tribe,tech)).sum::<i32>()),
    })
}

/// Keep all free moves and the legal next prerequisite available to the actor.
pub(super) fn spending(
    view: &Game,
    legal: &[Box<dyn Move>],
    order: Order,
    payments_left: i32,
) -> (Vec<usize>, Option<usize>) {
    let tribe = &view.state.tribes[&view.current_player_id()];
    let Some(route) = order
        .technology()
        .and_then(|tech| technology_route(tribe, tech))
    else {
        return (Vec::new(), None);
    };
    let Some(&next) = route.first() else {
        return (Vec::new(), None);
    };
    let cost: i32 = route.iter().map(|&tech| get_tech_cost(tribe, tech)).sum();
    let income = get_tribe_spt(&view.state, tribe);
    let floor = (cost - payments_left * income).clamp(0, tribe.stars);
    let mut blocked = Vec::new();
    let mut research = None;
    for (index, action) in legal.iter().enumerate() {
        if action.move_type() == MoveType::Research && action.tech_type().ok() == Some(next) {
            research = Some(index);
        } else if matches!(
            action.move_type(),
            MoveType::Summon
                | MoveType::Research
                | MoveType::Harvest
                | MoveType::Build
                | MoveType::Ability
        ) && fork_panel::preview(view, action.as_ref())
            .is_none_or(|after| after.state.tribes[&tribe.id].stars < floor)
        {
            blocked.push(index);
        }
    }
    (blocked, research)
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyfish::states::TechnologyState;
    use polyfish::types::{MapSize, ModeType};

    #[test]
    fn a_funded_incumbent_can_renew_until_its_tech_is_bought() {
        let mut game = crate::seeding::seed_game_with_rules(
            crate::seeding::SeedEntry {
                seed: 96572500,
                tribes: None,
            },
            30,
            MapSize::Tiny,
            ModeType::Might,
        );
        let pov = game.current_player_id();
        let target = TechnologyType::Chivalry;
        game.state.tribes.get_mut(&pov).unwrap().stars = 99;
        let goal = Spec {
            target: Some(target),
            keep: HORIZON,
            paced: true,
            strategy: Strategy::Normal,
        };
        let branch = |view: &Game, previous| {
            Branch::new(
                String::new(),
                0,
                view,
                goal,
                FixedPolicy::Strategist,
                previous,
            )
        };

        assert!(goal.can_continue(&game));
        assert!(branch(&game, None).is_err());
        assert!(branch(&game, Some(goal)).is_ok());

        game.state
            .tribes
            .get_mut(&pov)
            .unwrap()
            .tech_vanilla
            .push(TechnologyState {
                tech_type: target,
                discovered: true,
                ..Default::default()
            });
        assert!(!goal.can_continue(&game));
        assert!(branch(&game, Some(goal)).is_err());
    }
}
