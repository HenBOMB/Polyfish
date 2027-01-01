//! Execute Strategist portfolios with the goal beam.

use super::*;
use polyfish::functions::get_tribe_spt;
use polyfish::research::observation;
use polyfish::types::TechnologyType;
use std::io::{BufRead, Write};

mod executor;
mod explore_assignment;
mod explore_metrics;
mod orders;
mod planner;
use orders::{ATTACK, MAX_ORDERS, ORDER_KINDS, Order, SAVE_FOR_TECH};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    GoalBeam { config: executor::Config },
}

fn intended_technology(bot: &Strategist, selected: Option<&dyn Move>) -> Option<Order> {
    bot.funding_target()
        .or_else(|| {
            selected
                .filter(|mv| mv.move_type() == MoveType::Research)
                .and_then(|mv| mv.tech_type().ok())
        })
        .map(Order::for_technology)
}

#[derive(Default, Serialize)]
struct Metrics {
    turns: usize,
    actions: usize,
    orders: [usize; ORDER_KINDS],
    met: [usize; ORDER_KINDS],
    witnessed_met: [usize; ORDER_KINDS],
    funding_progressed: usize,
    turns_by_count: [usize; MAX_ORDERS + 1],
    all_met_by_count: [usize; MAX_ORDERS + 1],
    required_by_count: [usize; MAX_ORDERS + 1],
    all_required_met_by_count: [usize; MAX_ORDERS + 1],
}

#[derive(Serialize)]
struct FundingDetail {
    target: TechnologyType,
    before: orders::Funding,
    after: orders::Funding,
}

#[derive(Clone)]
struct Portfolio {
    before: Game,
    orders: Vec<Order>,
    remaining: Vec<bool>,
    witnessed: Vec<bool>,
    attack_setup: Vec<Option<usize>>,
    candidates: Vec<Order>,
    initially_met: Vec<bool>,
    seat: i32,
}

struct Decision {
    legal: Vec<Box<dyn Move>>,
}

struct Board {
    game: Game,
    seed: i64,
    seat: Option<i32>,
    opponent: FixedPolicy,
    goal_bound_opponent: bool,
    bots: [Strategist; 2],
    actors: [Option<Strategist>; 2],
    events: TerminalEvents,
    ply: usize,
    portfolio: Option<Portfolio>,
    decision: Option<Decision>,
    metrics: Metrics,
    exploration: explore_metrics::Tracking,
    funding_intent: [Option<Order>; 2],
    turn_details: Option<Vec<Value>>,
    play_metrics: bool,
    bound_metrics: Metrics,
}

impl Board {
    fn new(
        entry: SeedEntry,
        max_turns: i32,
        seat: Option<i32>,
        map_size: MapSize,
        mode: ModeType,
        opponent: FixedPolicy,
        goal_bound_opponent: bool,
    ) -> Self {
        Self::from_game(
            crate::seeding::seed_game_with_rules(entry, max_turns, map_size, mode),
            entry.seed,
            seat,
            opponent,
            goal_bound_opponent,
        )
    }

    fn from_game(
        game: Game,
        seed: i64,
        seat: Option<i32>,
        opponent: FixedPolicy,
        goal_bound_opponent: bool,
    ) -> Self {
        Self {
            game,
            seed,
            seat,
            opponent,
            goal_bound_opponent,
            bots: std::array::from_fn(|_| Strategist::new()),
            actors: [None, None],
            events: TerminalEvents::default(),
            ply: 0,
            portfolio: None,
            decision: None,
            metrics: Metrics::default(),
            exploration: Default::default(),
            funding_intent: [None, None],
            turn_details: None,
            play_metrics: false,
            bound_metrics: Metrics::default(),
        }
    }

    fn advance_opponent(&mut self) -> Result<(), String> {
        if is_game_over(&self.game.state)
            || self
                .seat
                .is_none_or(|seat| seat == self.game.current_player_id())
        {
            return Ok(());
        }
        if !self.goal_bound_opponent {
            return strategist::fixed_turn(
                &mut self.game,
                &mut self.events,
                self.opponent,
                &mut self.bots,
            );
        }

        let metrics = std::mem::take(&mut self.metrics);
        let details = self.turn_details.take();
        let result = self.execute_turn();
        self.bound_metrics.actions += self.metrics.actions;
        self.bound_metrics.turns += self.metrics.turns;
        for (total, count) in self
            .bound_metrics
            .orders
            .iter_mut()
            .zip(self.metrics.orders)
        {
            *total += count;
        }
        self.metrics = metrics;
        self.turn_details = details;
        result
    }

    fn execute_turn(&mut self) -> Result<(), String> {
        loop {
            self.prepare()?;
            let view = observation(&self.game, self.game.current_player_id());
            let index = self.expert(&view)?;
            self.step(index)?;
            if self.portfolio.is_none() {
                return Ok(());
            }
        }
    }

    fn prepare(&mut self) -> Result<(), String> {
        let pov = self.game.current_player_id();
        let view = observation(&self.game, pov);
        let mut legal = legal_in_view(&self.game, &view);
        if self.ply + 1 == MAX_PLIES {
            legal.retain(|mv| mv.move_type() == MoveType::EndTurn);
        }
        if legal.is_empty() {
            return Err("portfolio has no legal action".into());
        }

        if self.portfolio.is_none() {
            self.plan(&view, &legal)?;
        }
        self.decision = Some(Decision { legal });
        Ok(())
    }

    fn plan(&mut self, view: &Game, legal: &[Box<dyn Move>]) -> Result<(), String> {
        let seat = self.game.current_player_id();
        let player = (seat - 1) as usize;
        let bot = &mut self.bots[player];
        let (action, scores) = bot.choose_and_score(view, legal);
        let target = intended_technology(bot, action.map(|idx| legal[idx].as_ref()));
        let mut candidates = orders::candidates(view, legal);
        orders::add_funding_candidate(&mut candidates, view, target);
        orders::add_funding_candidate(&mut candidates, view, self.funding_intent[player]);
        let attacks = planner::append_attacks(view, legal, &scores, &mut candidates);
        let mut selected =
            orders::teacher_plan(&candidates, legal, &scores, target, MAX_ORDERS, &attacks);
        if self.seat == Some(seat) && self.exploration.deconflict {
            self.exploration
                .repair(view, &candidates, legal, &scores, &mut selected);
        }
        self.assign(candidates, &selected)
    }

    fn assign(&mut self, candidates: Vec<Order>, selected: &[usize]) -> Result<(), String> {
        let seat = self.game.current_player_id();
        let player = (seat - 1) as usize;
        if selected.len() > MAX_ORDERS {
            return Err("portfolio exceeds the assignment cap".into());
        }
        let mut assignments: Vec<Order> = Vec::with_capacity(selected.len());
        for &idx in selected {
            let order = *candidates
                .get(idx)
                .ok_or("portfolio candidate index is invalid")?;
            if assignments.iter().any(|&other| !order.compatible(other)) {
                return Err("portfolio includes conflicting assignments".into());
            }
            assignments.push(order);
        }

        self.funding_intent[player] = assignments
            .iter()
            .copied()
            .find(|order| order.0 == SAVE_FOR_TECH);
        let initially_met = assignments
            .iter()
            .map(|&order| orders::completed(order, &self.game, &self.game, seat))
            .collect();
        self.portfolio = Some(Portfolio {
            before: self.game.clone(),
            remaining: vec![true; assignments.len()],
            witnessed: vec![false; assignments.len()],
            attack_setup: vec![None; assignments.len()],
            orders: assignments,
            candidates,
            initially_met,
            seat,
        });
        Ok(())
    }

    fn summary(&self) -> Value {
        let (first, _, elimination) = result_of(&self.game, 1);
        let results = [first, result_of(&self.game, 2).0];
        let mut row = json!({"terminal":true, "seed":self.seed, "seat":self.seat,
            "results":results, "metrics":self.metrics, "turn":self.game.turn(),
            "board_size":self.game.map_size(), "game_mode":self.game.state.settings.mode,
            "opponent":self.seat.map(|_|self.opponent),
            "goal_bound_opponent":self.goal_bound_opponent,
            "outcome":self.events.outcome(&self.game, elimination)});
        if self.play_metrics && self.goal_bound_opponent {
            row["bound_routes"] = json!({"actions": self.bound_metrics.actions, "planner_turns": self.bound_metrics.turns,
                "orders": self.bound_metrics.orders});
        }
        row
    }

    fn summary_with_details(&self) -> Value {
        let mut result = self.summary();
        if let Some(details) = &self.turn_details {
            result["turn_details"] = json!(details);
        }
        result
    }

    fn expert(&mut self, view: &Game) -> Result<usize, String> {
        let p = self.portfolio.as_ref().unwrap();
        let mut list = p.orders.clone();
        for (i, Order(k, s, d)) in list.iter_mut().enumerate() {
            if *k == ATTACK {
                if !p.remaining[i] && planner::occupies(view, view.current_player_id(), *d) {
                    *s = *d;
                } else if let Some(landing) = p.attack_setup[i] {
                    *s = landing;
                }
            }
        }
        let actor = self.actors[(view.current_player_id() - 1) as usize]
            .get_or_insert_with(Strategist::new);
        orders::strategist_choice(
            actor,
            view,
            &self.decision.as_ref().unwrap().legal,
            &list,
            &p.remaining,
            &p.witnessed,
        )
        .ok_or_else(|| "no teacher move".to_string())
    }

    fn step(&mut self, action: usize) -> Result<(), String> {
        let decision = self
            .decision
            .take()
            .ok_or("portfolio action has no current observation")?;
        let mv = decision
            .legal
            .get(action)
            .ok_or("action index is outside the legal list")?
            .as_ref();
        let ending = mv.move_type() == MoveType::EndTurn;
        let p = self.portfolio.as_mut().unwrap();
        let served = p
            .orders
            .iter()
            .zip(&p.remaining)
            .position(|(&order, &active)| {
                active && order.0 != ATTACK && orders::ready(order, &self.game, mv)
            });
        if let Some(slot) = served {
            p.witnessed[slot] = true;
        }
        if matches!(mv.move_type(), MoveType::Step | MoveType::Attack) {
            let pov = p.seat;
            for (i, &Order(kind, source, target)) in p.orders.iter().enumerate() {
                if kind != ATTACK {
                    continue;
                }
                if mv.target_idx() == Ok(target) {
                    if mv.move_type() == MoveType::Attack {
                        p.witnessed[i] = true;
                    }
                } else if mv.source_idx() == Ok(source)
                    && mv.move_type() == MoveType::Step
                    && p.attack_setup[i].is_none()
                {
                    let view = observation(&self.game, pov);
                    if planner::sets_up_attack(&view, mv, target) {
                        p.attack_setup[i] = mv.target_idx().ok();
                    }
                }
            }
        }

        if let Some(slot) =
            served.filter(|&slot| !matches!(p.orders[slot].0, orders::DEFEND | SAVE_FOR_TECH))
        {
            p.remaining[slot] = false;
        }
        if ending {
            self.grade();
        }
        self.events.apply(&mut self.game, mv)?;
        let p = self.portfolio.as_mut().unwrap();
        for (i, &Order(kind, _, target)) in p.orders.iter().enumerate() {
            if kind == ATTACK {
                p.remaining[i] = !planner::owns(&self.game, p.seat, target)
                    && !planner::occupies(&self.game, p.seat, target);
            }
        }
        if let Some(slot) = served
            && p.orders[slot].0 == SAVE_FOR_TECH
            && orders::completed(p.orders[slot], &p.before, &self.game, p.seat)
        {
            p.remaining[slot] = false;
        }
        self.metrics.actions += 1;
        self.ply += 1;
        if ending || is_game_over(&self.game.state) {
            if !ending {
                self.grade();
            }
            self.portfolio = None;
            self.ply = 0;
            self.advance_opponent()?;
        }
        Ok(())
    }

    fn grade(&mut self) {
        let p = self.portfolio.as_ref().unwrap();
        let mut funding = None;
        let completed: Vec<_> = p
            .orders
            .iter()
            .zip(&p.remaining)
            .enumerate()
            .map(|(i, (&order, &remaining))| {
                if order.0 == ATTACK && p.witnessed[i] {
                    return true;
                }
                (order.0 != orders::EXPLORE || !remaining)
                    && orders::completed(order, &p.before, &self.game, p.seat)
            })
            .collect();
        self.metrics.turns += 1;
        self.metrics.turns_by_count[p.orders.len()] += 1;
        self.metrics.all_met_by_count[p.orders.len()] +=
            usize::from(completed.iter().all(|met| *met));
        let required = p.initially_met.iter().filter(|&&met| !met).count();
        self.metrics.required_by_count[required] += 1;
        self.metrics.all_required_met_by_count[required] += usize::from(
            completed
                .iter()
                .zip(&p.initially_met)
                .all(|(&met, &initial)| met || initial),
        );
        for ((order, &met), &witnessed) in p.orders.iter().zip(&completed).zip(&p.witnessed) {
            self.metrics.orders[order.0 as usize] += 1;
            self.metrics.met[order.0 as usize] += usize::from(met);
            self.metrics.witnessed_met[order.0 as usize] += usize::from(met && witnessed);
            if let Some(target) = order.technology()
                && let (Some(before), Some(after)) = (
                    orders::funding(*order, &p.before, p.seat),
                    orders::funding(*order, &self.game, p.seat),
                )
            {
                self.metrics.funding_progressed += usize::from(
                    after.remaining_steps < before.remaining_steps || after.gap < before.gap,
                );
                funding = Some(FundingDetail {
                    target,
                    before,
                    after,
                });
            }
        }
        if let Some(details) = self.turn_details.as_mut() {
            let capture_options: Vec<_> = p
                .candidates
                .iter()
                .filter(|order| order.0 == orders::CAPTURE)
                .map(|&order| {
                    [
                        order.2,
                        usize::from(orders::completed(order, &p.before, &self.game, p.seat)),
                    ]
                })
                .collect();
            details.push(json!({
                "turn": p.before.turn(),
                "seat": p.seat,
                "units_at_start": p.before.state.tribes[&p.seat].units.len(),
                "candidates": p.candidates.len(),
                "orders": p.orders,
                "initially_met": p.initially_met,
                "completed": completed,
                "witnessed": p.witnessed,
                "capture_options": capture_options,
                "funding": funding,
            }));
            if self.exploration.measure && self.seat == Some(p.seat) {
                details.last_mut().unwrap()["fog"] = self.exploration.grade(p, &self.game);
            }
        }
    }
}

pub(crate) fn run(args: &Args) -> Result<(), String> {
    let entries = seeds(args)?;
    let worker_pool = pool(args)?;
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    let mut lines = std::io::stdin().lock().lines();
    while let Some(line) = lines.next() {
        let line = line.map_err(|error| error.to_string())?;
        let Request::GoalBeam { config } =
            serde_json::from_str(&line).map_err(|error| error.to_string())?;
        let reply = executor::run(
            args,
            &entries,
            &worker_pool,
            config,
            executor::Bridge {
                input: &mut lines,
                output: &mut output,
            },
        )?;
        serde_json::to_writer(&mut output, &reply).map_err(|error| error.to_string())?;
        writeln!(output)
            .and_then(|_| output.flush())
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}
