//! Collect prospective portfolio labels and play batched decisions against the exact engine.

use super::{actor_search_probe::pack_base64, fork_panel, *};
use crate::trajectory::TrajectorySink;
use polyfish::ai::strategist::MacroGoal;
use polyfish::functions::get_tribe_spt;
use polyfish::replay::{
    Replay, ReplayMetadata, ReplayPlayerMetadata, ReplayRecorder, ReplayResult, ReplaySource,
};
use polyfish::research::observation;
use polyfish::types::{MapSize, TechnologyType};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::io::{BufRead, Write};

#[path = "actor_audit.rs"]
mod actor_audit;
#[path = "adherence.rs"]
mod adherence;
#[path = "capital_safety.rs"]
mod capital_safety;
#[path = "commitment.rs"]
mod commitment;
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
mod executor;
#[path = "explore_assignment.rs"]
mod explore_assignment;
#[path = "explore_metrics.rs"]
mod explore_metrics;
#[path = "orders.rs"]
mod orders;
#[path = "planner.rs"]
mod planner;
#[path = "village.rs"]
mod village;
use orders::{ATTACK, MAX_ORDERS, ORDER_KINDS, Order, SAVE_FOR_TECH};

const SCHEMA: &str = "polyfish-portfolio-v2";

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum GameRules {
    #[default]
    Might,
    Domination,
}

impl GameRules {
    fn mode(self) -> ModeType {
        match self {
            Self::Might => ModeType::Might,
            Self::Domination => ModeType::Domination,
        }
    }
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

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    #[cfg(all(feature = "metal-eval", target_os = "macos"))]
    GoalBeam {
        config: executor::Config,
    },
    Teach {
        arena: bool,
        plain: bool,
        map_size: Option<i32>,
        order_cap: Option<usize>,
        #[serde(default)]
        turn_details: bool,
        #[serde(default)]
        funding_demos: bool,
        #[serde(default)]
        legacy_goals: bool,
        #[serde(default)]
        game_mode: GameRules,
    },
    Start {
        arena: bool,
        #[serde(default)]
        teacher_goals: bool,
        #[serde(default)]
        turn_details: bool,
        actor_teacher: Option<ActorTeacher>,
        #[serde(default)]
        actor_endpoints: bool,
        #[serde(default)]
        actor_audit: bool,
        #[serde(default)]
        actor_audit_bound: bool,
        actor_fork_rate: Option<std::num::NonZeroU32>,
        #[serde(default)]
        adherence_arena: bool,
        #[serde(default)]
        goal_bound_opponent: bool,
        #[serde(default)]
        legacy_goals: bool,
        #[serde(default)]
        play_metrics: bool,
        #[serde(default)]
        capital_safety: bool,
        #[serde(default)]
        hierarchy_arena: bool,
        #[serde(default)]
        game_mode: GameRules,
        replay_seat: Option<i32>,
    },
    Step {
        commands: Vec<Option<Command>>,
    },
    Execute {
        plans: Vec<Option<Vec<usize>>>,
    },
    AdherencePanel {
        archive: PathBuf,
        per_game: usize,
        #[serde(default)]
        position: adherence::Position,
        #[serde(default)]
        goal_contract: bool,
        #[serde(default)]
        trace_contract: bool,
    },
    AdherenceLabels {
        method: adherence::Method,
        #[serde(default)]
        cards: bool,
        #[serde(default)]
        edits: Vec<adherence::Edit>,
    },
    AdherenceStep {
        choices: Vec<Option<usize>>,
    },
    AdherenceCorrections {
        choices: Vec<Option<usize>>,
        #[serde(default)]
        preserve_reachable: bool,
    },
    AdherenceTeacher,
    AdherenceWitnesses,
    VillageRoots {
        through_turn: i32,
        min_support_distance: i32,
    },
    PlannerRoots {
        archive: PathBuf,
        per_game: usize,
        limit: usize,
        #[serde(default)]
        game_mode: GameRules,
        root_ids: Option<std::collections::BTreeSet<String>>,
        #[serde(default)]
        commitments: bool,
    },
    PlannerFork {
        plans: Vec<Vec<Vec<usize>>>,
    },
    CommitmentFork {
        branches: Vec<Vec<commitment::Spec>>,
    },
    CommitmentProbes {
        alternatives: Vec<Vec<Vec<usize>>>,
    },
    StepCommitmentProbes {
        commands: Vec<Option<Command>>,
    },
    AssignCommitments {
        goals: Vec<Option<commitment::Spec>>,
    },
    PlannerResults,
    ExportReplay,
    Finish,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ActorTeacher {
    Guarded,
    Bound,
    Plain,
}

#[derive(Deserialize)]
struct Command {
    plan: Option<Vec<usize>>,
    action: usize,
    audit_scores: Option<[Vec<f32>; 2]>,
}

#[derive(Clone, Serialize)]
struct MoveTrace {
    before: String,
    legal: Vec<[usize; 4]>,
    chosen: usize,
    active: Vec<bool>,
    served: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    teacher: Option<ActorLabel>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    forks: Vec<ActorForkOutcome>,
}

#[derive(Clone, Serialize)]
struct ActorForkOutcome {
    action: usize,
    result: f32,
    score_margin: i32,
    elimination: bool,
}

#[derive(Clone, Serialize)]
struct ActorLabel {
    action: usize,
    served: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    endpoints: Option<ActorEndpoints>,
}

#[derive(Clone, Serialize)]
struct ActorEndpoints {
    learner: String,
    teacher: String,
}

#[derive(Default, Serialize)]
struct Metrics {
    turns: usize,
    actions: usize,
    actor_labels: usize,
    actor_disagreements: usize,
    actor_endpoint_pairs: usize,
    actor_fork_roots: usize,
    actor_fork_branches: usize,
    actor_decisive_forks: usize,
    orders: [usize; ORDER_KINDS],
    met: [usize; ORDER_KINDS],
    witnessed_met: [usize; ORDER_KINDS],
    funding_progressed: usize,
    turns_by_count: [usize; MAX_ORDERS + 1],
    all_met_by_count: [usize; MAX_ORDERS + 1],
    required_by_count: [usize; MAX_ORDERS + 1],
    all_required_met_by_count: [usize; MAX_ORDERS + 1],
}

#[derive(Clone, Serialize)]
struct TurnTrace {
    #[serde(rename = "type")]
    row_type: &'static str,
    seed: i64,
    seat: i32,
    turn: i32,
    start: String,
    candidates: Vec<Order>,
    selected: Vec<usize>,
    moves: Vec<MoveTrace>,
    end: String,
    reply: Option<String>,
    initially_met: Vec<bool>,
    completed: Vec<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    funding: Option<FundingTrace>,
}

#[derive(Clone, Serialize)]
struct FundingTrace {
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
    attack_entry: Vec<bool>,
    trace: TurnTrace,
}

struct Decision {
    packed: String,
    legal: Vec<Box<dyn Move>>,
    candidates: Vec<Order>,
    attacks: Vec<planner::AttackCandidate>,
    teacher_five: Option<Vec<usize>>,
    commitment_spending: Option<(Vec<usize>, Option<usize>)>,
}

fn select_catalog(
    decision: &mut Decision,
    view: &Game,
    scores: &[f32],
    target: Option<Order>,
    limit: usize,
    legacy: bool,
) -> Vec<usize> {
    let five = orders::teacher_plan(&decision.candidates, &decision.legal, scores, target, limit);
    if legacy {
        return five;
    }
    decision.teacher_five = Some(five.clone());
    decision.attacks =
        planner::append_attacks(view, &decision.legal, scores, &mut decision.candidates);
    if decision.attacks.is_empty() {
        return five;
    }
    orders::teacher_plan_with_attacks(
        &decision.candidates,
        &decision.legal,
        scores,
        target,
        limit,
        &decision.attacks,
    )
}

struct Board {
    game: Game,
    seed: i64,
    seat: Option<i32>,
    opponent: FixedPolicy,
    goal_bound_opponent: bool,
    encoder: Encoder,
    bots: [Strategist; 2],
    actors: [Option<Strategist>; 2],
    actor_teachers: Option<(ActorTeacher, [Strategist; 2])>,
    actor_endpoints: bool,
    actor_audit: Option<actor_audit::Audit>,
    actor_forks: Option<(StdRng, std::num::NonZeroU32)>,
    adherence_arena: bool,
    events: TerminalEvents,
    ply: usize,
    portfolio: Option<Portfolio>,
    decision: Option<Decision>,
    awaiting_reply: [Option<TurnTrace>; 2],
    traces: Vec<TurnTrace>,
    metrics: Metrics,
    recording: bool,
    teacher_goals: bool,
    exploration: explore_metrics::Tracking,
    funding_intent: [Option<Order>; 2],
    funding_demo: [Option<(Order, i32)>; 2],
    turn_details: Option<Vec<Value>>,
    legacy_goals: bool,
    play_metrics: bool,
    capital_safety: bool,
    hierarchy_arena: bool,
    bound_metrics: Metrics,
    replay: Option<ReplayRecorder>,
    planner_id: Option<String>,
    planner_fork: Option<planner::Fork>,
    commitment: Option<commitment::Branch>,
    previous_commitment: Option<commitment::Spec>,
    planner_result: Option<Value>,
}

impl Board {
    fn new(
        entry: SeedEntry,
        max_turns: i32,
        seat: Option<i32>,
        map_size: MapSize,
        mode: ModeType,
        opponent: FixedPolicy,
        recording: bool,
        goal_bound_opponent: bool,
    ) -> Self {
        Self::from_game(
            crate::seeding::seed_game_with_rules(entry, max_turns, map_size, mode),
            entry.seed,
            seat,
            opponent,
            recording,
            goal_bound_opponent,
        )
    }

    fn from_game(
        game: Game,
        seed: i64,
        seat: Option<i32>,
        opponent: FixedPolicy,
        recording: bool,
        goal_bound_opponent: bool,
    ) -> Self {
        Self {
            game,
            seed,
            seat,
            opponent,
            goal_bound_opponent,
            encoder: Encoder::new(false),
            bots: std::array::from_fn(|_| Strategist::new()),
            actors: [None, None],
            actor_teachers: None,
            actor_endpoints: false,
            actor_audit: None,
            actor_forks: None,
            adherence_arena: false,
            events: TerminalEvents::default(),
            ply: 0,
            portfolio: None,
            decision: None,
            awaiting_reply: [None, None],
            traces: Vec::new(),
            metrics: Metrics::default(),
            recording,
            teacher_goals: goal_bound_opponent,
            exploration: Default::default(),
            funding_intent: [None, None],
            funding_demo: [None, None],
            turn_details: None,
            legacy_goals: false,
            play_metrics: false,
            capital_safety: false,
            hierarchy_arena: false,
            bound_metrics: Metrics::default(),
            replay: None,
            planner_id: None,
            planner_fork: None,
            commitment: None,
            previous_commitment: None,
            planner_result: None,
        }
    }

    fn record_replay(&mut self, learned: i32) {
        let state = &self.game.state;
        let size = self.game.map_size() as usize;
        self.replay = Some(ReplayRecorder::new(
            state.clone(),
            ReplayMetadata {
                source: ReplaySource::PolyfishSelfPlay,
                game_id: Some(format!("Strategist vs Learned · seed {}", self.seed)),
                created_at: None,
                map_width: size,
                map_height: size,
                mapgen_profile: state.settings.mapgen_profile,
                max_turns: state.settings.max_turns,
                game_mode: state.settings.mode,
                players: state
                    .tribes
                    .values()
                    .map(|tribe| ReplayPlayerMetadata {
                        player_id: tribe.id,
                        tribe: tribe.tribe_type,
                        name: Some(
                            (if tribe.id == learned {
                                "Learned"
                            } else {
                                "Strategist"
                            })
                            .into(),
                        ),
                    })
                    .collect(),
                source_diagnostics: Some(json!({"seed": self.seed, "learned_seat": learned})),
            },
        ));
    }

    fn export_replay(&mut self) -> Result<Replay, String> {
        if !is_game_over(&self.game.state) {
            return Err("replay export requires a completed game".into());
        }
        let (first, _, elimination) = result_of(&self.game, 1);
        let winner = if first > 0.0 {
            Some(1)
        } else if first < 0.0 {
            Some(2)
        } else {
            None
        };
        let recorder = self.replay.take().ok_or("arena game was not recorded")?;
        Ok(recorder.finish(Some(ReplayResult {
            winner_player_id: winner,
            draw: winner.is_none(),
            scores: self
                .game
                .state
                .tribes
                .values()
                .map(|tribe| (tribe.id, tribe.score))
                .collect(),
            reason: Some(crate::terminal::replay_ending(&self.game, elimination).into()),
        })))
    }

    fn planner_branch(&self, index: usize, selected: Vec<usize>) -> Result<Self, String> {
        let root = self
            .planner_id
            .as_ref()
            .ok_or("planner branch has no root id")?;
        let seed = self.seed;
        let initial = self
            .decision
            .as_ref()
            .ok_or("planner branch is missing its verified legal list")?;
        let decision = Decision {
            packed: initial.packed.clone(),
            legal: initial
                .legal
                .iter()
                .map(|mv| dyn_clone::clone_box(mv.as_ref()))
                .collect(),
            candidates: initial.candidates.clone(),
            attacks: initial.attacks.clone(),
            teacher_five: initial.teacher_five.clone(),
            commitment_spending: None,
        };
        let mut branch = Board::from_game(
            self.game.clone(),
            seed,
            None,
            FixedPolicy::Strategist,
            false,
            false,
        );
        branch.bots = self.bots.each_ref().map(Strategist::fork);
        branch.plan(&decision, selected)?;
        branch.planner_fork = Some(planner::Fork {
            root: root.clone(),
            index,
            actions: Vec::new(),
            pre: None,
        });
        Ok(branch)
    }

    fn commitment_branch(
        &self,
        index: usize,
        spec: commitment::Spec,
        opponent: FixedPolicy,
    ) -> Result<Self, String> {
        let root = self
            .planner_id
            .as_ref()
            .ok_or("commitment branch has no root id")?;
        let mut branch =
            Board::from_game(self.game.clone(), self.seed, None, opponent, false, false);
        branch.bots = self.bots.each_ref().map(Strategist::fork);
        branch.teacher_goals = true;
        branch.capital_safety = true;
        branch.commitment = Some(commitment::Branch::new(
            root.clone(),
            index,
            &observation(&branch.game, branch.game.current_player_id()),
            spec,
            opponent,
            None,
        )?);
        Ok(branch)
    }

    fn commitment_probe(&self, index: usize, plan: Vec<usize>) -> Result<Self, String> {
        let source = self
            .commitment
            .as_ref()
            .ok_or("commitment probe needs a live commitment")?;
        if self.portfolio.is_some() || is_game_over(&self.game.state) {
            return Err("commitment probes require the start of a live turn".into());
        }
        let decision = self
            .decision
            .as_ref()
            .ok_or("commitment probe needs the current legal list")?;
        let mut branch = Board::from_game(
            self.game.clone(),
            self.seed,
            None,
            self.opponent,
            false,
            false,
        );
        branch.bots = self.bots.each_ref().map(Strategist::fork);
        branch.events = self.events.clone();
        branch.capital_safety = self.capital_safety;
        branch.commitment = Some(source.probe(index));
        branch.plan(decision, plan)?;
        Ok(branch)
    }

    fn assign_commitment(&mut self, goal: commitment::Spec) -> Result<Value, String> {
        if !self.hierarchy_arena
            || self.portfolio.is_some()
            || self.seat != Some(self.game.current_player_id())
            || is_game_over(&self.game.state)
        {
            return Err("a live high goal requires an open planner turn".into());
        }
        let view = observation(&self.game, self.game.current_player_id());
        if self.commitment.as_ref().map(commitment::Branch::spec) == Some(goal) {
            return Err("keeping a live high goal must preserve its deadline".into());
        }
        self.commitment = Some(commitment::Branch::new(
            format!(
                "{}:{}:{}",
                self.seed,
                self.game.turn(),
                self.game.current_player_id()
            ),
            0,
            &view,
            goal,
            self.opponent,
            self.previous_commitment,
        )?);
        self.previous_commitment = None;
        self.state()
    }

    fn advance_opponent(&mut self) -> Result<(), String> {
        if !self.exploration.stop_after_turn
            && !is_game_over(&self.game.state)
            && self
                .seat
                .is_some_and(|seat| seat != self.game.current_player_id())
        {
            if self.goal_bound_opponent {
                self.prepare(false)?;
                let selected = self
                    .teacher_selection()
                    .ok_or("bound opponent requires Strategist goals")?;
                let metrics = std::mem::take(&mut self.metrics);
                let details = self.turn_details.take();
                let result = self.execute_turn(selected);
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
                result?;
            } else {
                fork_panel::fixed_turn(
                    &mut self.game,
                    &mut self.events,
                    self.opponent,
                    &mut self.bots,
                )?;
            }
        }
        Ok(())
    }

    fn packed(&mut self, pov: i32) -> Result<String, String> {
        let view = observation(&self.game, pov);
        let frame = self
            .encoder
            .observed_frame(&self.game, &view.state, pov, false)?;
        Ok(pack_base64(&frame))
    }

    fn prepare(&mut self, for_model: bool) -> Result<(), String> {
        let pov = self.game.current_player_id();
        let view = observation(&self.game, pov);
        let mut legal = legal_in_view(&self.game, &view);
        if self.ply + 1 == MAX_PLIES {
            legal.retain(|mv| mv.move_type() == MoveType::EndTurn);
        }
        if legal.is_empty() {
            return Err("portfolio has no legal action".into());
        }
        let candidates = if self.portfolio.is_none() {
            orders::candidates(&view, &legal)
        } else {
            Vec::new()
        };
        let packed = if self.recording || for_model {
            let frame = self
                .encoder
                .observed_frame(&self.game, &view.state, pov, false)?;
            pack_base64(&frame)
        } else {
            String::new()
        };
        self.decision = Some(Decision {
            packed,
            legal,
            candidates,
            attacks: Vec::new(),
            teacher_five: None,
            commitment_spending: None,
        });
        Ok(())
    }

    fn teacher_selection(&mut self) -> Option<Vec<usize>> {
        let decision = self.decision.as_mut()?;
        let pov = self.game.current_player_id();
        if self.portfolio.is_none() {
            let view = observation(&self.game, pov);
            let seat = (pov - 1) as usize;
            let bot = &mut self.bots[seat];
            let (action, scores) = bot.choose_and_score(&view, &decision.legal);
            let target = intended_technology(bot, action.map(|idx| decision.legal[idx].as_ref()));
            orders::add_funding_candidate(&mut decision.candidates, &view, target);
            orders::add_funding_candidate(
                &mut decision.candidates,
                &view,
                self.funding_intent[seat],
            );
            let mut selected = select_catalog(
                decision,
                &view,
                &scores,
                target,
                MAX_ORDERS,
                self.legacy_goals,
            );
            if self.seat == Some(pov) && self.exploration.deconflict {
                self.exploration
                    .repair(&view, decision, &scores, &mut selected);
            }
            self.teacher_goals.then_some(selected)
        } else {
            None
        }
    }

    fn state(&mut self) -> Result<Value, String> {
        if let Some(result) = &self.planner_result {
            return Ok(
                json!({"terminal":true,"id":result["id"],"root":result["root"],"branch":result["branch"],"seed":self.seed}),
            );
        }
        if is_game_over(&self.game.state) {
            if let Some(audit) = self.actor_audit.as_mut() {
                audit.finish()?;
            }
            return Ok(self.summary());
        }
        self.prepare(true)?;
        let teacher_selected = self.teacher_selection();
        let mut commitment_index = None;
        if let Some(branch) = &self.commitment {
            let view = observation(&self.game, self.game.current_player_id());
            if let Some(order) = branch.active_order(&view) {
                let decision = self.decision.as_mut().unwrap();
                if self.portfolio.is_none() {
                    if let Some(index) = decision
                        .candidates
                        .iter()
                        .position(|&candidate| candidate == order)
                    {
                        commitment_index = Some([index, 0]);
                    } else {
                        commitment_index = Some([decision.candidates.len(), 1]);
                        decision.candidates.push(order);
                    }
                }
                decision.commitment_spending = Some(commitment::spending(
                    &view,
                    &decision.legal,
                    order,
                    branch.funding_payments_left(),
                ));
            }
        }
        let decision = self.decision.as_ref().unwrap();
        let legal: Vec<_> = decision
            .legal
            .iter()
            .map(|mv| move_code(mv.as_ref(), 11))
            .collect();
        let pov = self.game.current_player_id();
        let mut row = json!({"terminal":false, "seed":self.seed, "seat":pov,
            "turn":self.game.turn(), "game_mode":self.game.state.settings.mode,
            "fresh":self.portfolio.is_none(), "packed":decision.packed,
            "legal":legal, "candidates":decision.candidates, "teacher_selected":teacher_selected,
            "orders":self.portfolio.as_ref().map(|p| &p.orders),
            "active":self.portfolio.as_ref().map(|p| &p.remaining)});
        if self.adherence_arena || !self.legacy_goals || self.capital_safety {
            let view = observation(&self.game, pov);
            if self.adherence_arena || !self.legacy_goals {
                let assigned = self
                    .portfolio
                    .as_ref()
                    .map_or(&decision.candidates, |p| &p.orders);
                row["tech_codes"] = json!(adherence::technology_codes(
                    assigned,
                    &view,
                    &decision.legal
                ));
            }
            if self.capital_safety {
                row["capital_recovery"] =
                    json!(capital_safety::capital_recovery(&view, &decision.legal));
            }
        }
        if !self.legacy_goals {
            row["teacher_five"] = json!(decision.teacher_five);
            row["attacks"] = json!(decision.attacks);
            if let Some(root) = &self.planner_id {
                row["id"] = json!(root);
            }
            if let Some(fork) = &self.planner_fork {
                row["id"] = json!(format!("{}:{}", fork.root, fork.index));
                row["root"] = json!(fork.root);
                row["branch"] = json!(fork.index);
            }
            if let Some(branch) = &self.commitment {
                row["root"] = json!(branch.root);
                row["branch"] = json!(branch.index);
                row["commitment_order"] = json!(commitment_index);
                row["commitment_spending"] = json!(decision.commitment_spending);
                row["commitment_exchange"] = json!(branch.exchange());
                row["commitment_spec"] = json!(branch.spec());
                row["commitment_capital"] = json!(branch.capital(&self.game));
            }
            if self.hierarchy_arena && self.portfolio.is_none() {
                let view = observation(&self.game, pov);
                let incumbent = self
                    .commitment
                    .as_ref()
                    .map(commitment::Branch::spec)
                    .or(self.previous_commitment);
                row["incumbent_goal"] = json!(incumbent.filter(|spec| spec.can_continue(&view)));
                row["commitments"] = commitment::opportunities(&view);
                row["commitment_capital"] = json!(
                    polyfish::functions::get_capital_city(&view.state, pov).map(|city| city.idx)
                );
            }
        }
        Ok(row)
    }

    fn summary(&self) -> Value {
        let (first, _, elimination) = result_of(&self.game, 1);
        let results = [first, result_of(&self.game, 2).0];
        let mut row = json!({"terminal":true, "seed":self.seed, "seat":self.seat,
            "results":results, "metrics":self.metrics, "turn":self.game.turn(),
            "board_size":self.game.map_size(), "game_mode":self.game.state.settings.mode,
            "opponent":self.seat.map(|_|self.opponent),
            "goal_bound_opponent":self.goal_bound_opponent});
        if self.legacy_goals {
            row["metrics"]["orders"] = json!(&self.metrics.orders[..ATTACK as usize]);
            row["metrics"]["met"] = json!(&self.metrics.met[..ATTACK as usize]);
            row["metrics"]["witnessed_met"] = json!(&self.metrics.witnessed_met[..ATTACK as usize]);
        }
        if self.adherence_arena || !self.legacy_goals {
            row["outcome"] = json!(self.events.outcome(&self.game, elimination));
        }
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
        if let Some(audit) = &self.actor_audit {
            result["actor_audit"] = audit.summary();
        }
        result
    }

    fn plan(&mut self, decision: &Decision, selected: Vec<usize>) -> Result<(), String> {
        if selected.len() > MAX_ORDERS {
            return Err("portfolio exceeds the assignment cap".into());
        }
        let mut assignments: Vec<Order> = Vec::new();
        for &idx in &selected {
            let order = *decision
                .candidates
                .get(idx)
                .ok_or("portfolio candidate index is invalid")?;
            if assignments
                .iter()
                .any(|other: &Order| !order.compatible(*other))
            {
                return Err("portfolio includes conflicting assignments".into());
            }
            assignments.push(order);
        }
        let seat = self.game.current_player_id();
        self.funding_intent[(seat - 1) as usize] = assignments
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
            attack_entry: vec![false; assignments.len()],
            orders: assignments,
            trace: TurnTrace {
                row_type: "turn",
                seed: self.seed,
                seat,
                turn: self.game.turn(),
                start: decision.packed.clone(),
                candidates: decision.candidates.clone(),
                selected,
                moves: Vec::new(),
                end: String::new(),
                reply: None,
                initially_met,
                completed: Vec::new(),
                funding: None,
            },
        });
        Ok(())
    }

    fn teach(&mut self, plain: bool, limit: usize, funding_demos: bool) -> Result<(), String> {
        self.prepare(false)?;
        let decision = self.decision.as_mut().unwrap();
        let pov = self.game.current_player_id();
        let view = observation(&self.game, pov);
        let seat = (pov - 1) as usize;
        let bot = &mut self.bots[seat];
        let (baseline, scores) = if plain {
            (bot.choose(&view, &decision.legal), Vec::new())
        } else {
            bot.choose_and_score(&view, &decision.legal)
        };
        let baseline = baseline.ok_or("Strategist did not select a legal portfolio action")?;
        let selection = if self.portfolio.is_some() {
            None
        } else if plain {
            Some(Vec::new())
        } else {
            let mut target = intended_technology(bot, Some(decision.legal[baseline].as_ref()));
            if funding_demos {
                let turn = self.game.turn();
                let continuing = self.funding_demo[seat].filter(|&(order, start)| {
                    turn == start + 1
                        && orders::funding(order, &view, pov)
                            .is_some_and(|budget| budget.remaining_steps > 0)
                });
                self.funding_demo[seat] = continuing.or_else(|| {
                    let tribe = view.state.tribes.get(&pov)?;
                    let order = target?;
                    let budget = orders::funding(order, &view, pov)?;
                    (budget.remaining_steps == 1
                        && (1..=get_tribe_spt(&view.state, tribe)).contains(&budget.gap))
                    .then_some((order, turn))
                });
                target = self.funding_demo[seat].map(|(order, _)| order).or(target);
            }
            orders::add_funding_candidate(&mut decision.candidates, &view, target);
            orders::add_funding_candidate(
                &mut decision.candidates,
                &view,
                self.funding_intent[(pov - 1) as usize],
            );
            Some(select_catalog(
                decision,
                &view,
                &scores,
                target,
                limit,
                self.legacy_goals,
            ))
        };
        let goal_candidates;
        let pending = if let Some(portfolio) = &self.portfolio {
            goal_candidates = portfolio
                .orders
                .iter()
                .zip(&portfolio.remaining)
                .filter_map(|(&order, &active)| active.then_some(order))
                .collect::<Vec<_>>();
            goal_candidates.as_slice()
        } else {
            goal_candidates = selection
                .as_ref()
                .unwrap()
                .iter()
                .map(|&i| decision.candidates[i])
                .collect();
            goal_candidates.as_slice()
        };
        let demo_tech = self.funding_demo[seat].and_then(|(order, _)| {
            orders::funding(order, &view, pov)
                .filter(|budget| budget.remaining_steps > 0)
                .and(order.technology())
        });
        let chosen = if let Some(tech) = demo_tech {
            bot.choose_with_goal(
                &view,
                &decision.legal,
                Some(&MacroGoal::save_for_technology(tech)),
            )
            .ok_or("Strategist did not select a legal savings action")?
        } else if plain {
            baseline
        } else {
            orders::teacher_choice(baseline, &view, &decision.legal, &scores, pending)
        };
        self.step(Command {
            plan: selection,
            action: chosen,
            audit_scores: None,
        })
    }

    fn step(&mut self, command: Command) -> Result<(), String> {
        let decision = self
            .decision
            .take()
            .ok_or("portfolio action has no current observation")?;
        if decision
            .commitment_spending
            .as_ref()
            .is_some_and(|(blocked, _)| blocked.contains(&command.action))
        {
            return Err("portfolio action spends the committed stars".into());
        }
        match (self.portfolio.is_none(), command.plan) {
            (true, Some(selected)) => {
                self.plan(&decision, selected)?;
                if decision.commitment_spending.is_some() {
                    let seat = (self.game.current_player_id() - 1) as usize;
                    self.funding_intent[seat] = None;
                }
            }
            (false, None) => {}
            _ => return Err("submit one portfolio at the start of each turn".into()),
        }
        let mv = decision
            .legal
            .get(command.action)
            .ok_or("action index is outside the legal list")?
            .as_ref();
        if let Some(audit) = self.actor_audit.as_mut() {
            let scores = command
                .audit_scores
                .as_ref()
                .ok_or("missing actor audit scores")?;
            audit.observe(
                &self.game,
                &self.events,
                &self.bots,
                &decision.legal,
                self.portfolio.as_ref().unwrap(),
                command.action,
                scores,
            )?;
        }
        let ending = mv.move_type() == MoveType::EndTurn;
        let p = self.portfolio.as_mut().unwrap();
        let mut forks = Vec::new();
        let teacher = if let Some((kind, teachers)) = self.actor_teachers.as_mut() {
            let pov = self.game.current_player_id();
            let view = observation(&self.game, pov);
            let bot = &mut teachers[(pov - 1) as usize];
            let legal = &decision.legal;
            let action = match kind {
                ActorTeacher::Plain => bot.choose(&view, legal),
                ActorTeacher::Guarded => {
                    let (baseline, scores) = bot.choose_and_score(&view, legal);
                    let pending: Vec<_> = p
                        .orders
                        .iter()
                        .zip(&p.remaining)
                        .filter_map(|(&order, &active)| active.then_some(order))
                        .collect();
                    baseline
                        .map(|index| orders::teacher_choice(index, &view, legal, &scores, &pending))
                }
                ActorTeacher::Bound => orders::strategist_choice(
                    bot,
                    &view,
                    legal,
                    &p.orders,
                    &p.remaining,
                    &p.witnessed,
                ),
            }
            .ok_or("actor teacher could not select a legal move")?;
            if legal.len() > 1 {
                if let Some((rng, rate)) = self.actor_forks.as_mut()
                    && rng.random_ratio(1, rate.get())
                {
                    let mut alternatives: Vec<_> = (0..legal.len()).collect();
                    alternatives.shuffle(rng);
                    let mut codes = Vec::with_capacity(4);
                    for index in [command.action, action].into_iter().chain(alternatives) {
                        let code = move_code(legal[index].as_ref(), 11);
                        if codes.contains(&code) {
                            continue;
                        }
                        codes.push(code);
                        let (result, score_margin, elimination) = actor_audit::continuation(
                            &self.game,
                            &self.events,
                            teachers,
                            legal[index].as_ref(),
                        )?;
                        forks.push(ActorForkOutcome {
                            action: index,
                            result,
                            score_margin,
                            elimination,
                        });
                        if forks.len() == 4 {
                            break;
                        }
                    }
                    if forks.len() > 1 {
                        self.metrics.actor_fork_roots += 1;
                        self.metrics.actor_fork_branches += forks.len();
                        self.metrics.actor_decisive_forks += usize::from(
                            forks
                                .iter()
                                .any(|outcome| outcome.result != forks[0].result),
                        );
                    } else {
                        forks.clear();
                    }
                }
                self.metrics.actor_labels += 1;
                self.metrics.actor_disagreements += usize::from(action != command.action);
                let served = p
                    .orders
                    .iter()
                    .zip(&p.remaining)
                    .position(|(&order, &active)| {
                        active && orders::ready(order, &view, legal[action].as_ref())
                    });
                let endpoints = if self.actor_endpoints
                    && action != command.action
                    && !ending
                    && legal[action].move_type() != MoveType::EndTurn
                {
                    let mut endpoint = |mv: &dyn Move| {
                        let mut fork = self.game.clone();
                        drop(commit(&mut fork, mv)?);
                        self.encoder
                            .frame(&fork, pov, false)
                            .map(|frame| pack_base64(&frame))
                    };
                    self.metrics.actor_endpoint_pairs += 1;
                    Some(ActorEndpoints {
                        learner: endpoint(mv)?,
                        teacher: endpoint(legal[action].as_ref())?,
                    })
                } else {
                    None
                };
                Some(ActorLabel {
                    action,
                    served,
                    endpoints,
                })
            } else {
                None
            }
        } else {
            None
        };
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
            let pov = p.trace.seat;
            for (i, &Order(kind, source, target)) in p.orders.iter().enumerate() {
                if kind != ATTACK {
                    continue;
                }
                if mv.target_idx() == Ok(target) {
                    match mv.move_type() {
                        MoveType::Attack => p.witnessed[i] = true,
                        MoveType::Step => p.attack_entry[i] = true,
                        _ => {}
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
        if let Some(fork) = self.planner_fork.as_mut() {
            fork.actions.push(mv.serialize());
        }
        if let Some(branch) = self.commitment.as_mut() {
            branch.actions.push(mv.serialize());
        }
        if self.recording {
            p.trace.moves.push(MoveTrace {
                before: decision.packed.clone(),
                legal: decision
                    .legal
                    .iter()
                    .map(|choice| move_code(choice.as_ref(), 11))
                    .collect(),
                chosen: command.action,
                active: p.remaining.clone(),
                served,
                teacher,
                forks,
            });
        }
        if let Some(order) = served.filter(|&order| !matches!(p.orders[order].0, 3 | SAVE_FOR_TECH))
        {
            p.remaining[order] = false;
        }
        if ending {
            self.grade(decision.packed);
        }
        let turn = self.game.turn();
        let player = self.game.current_player_id();
        self.events.apply(&mut self.game, mv)?;
        if let Some(recorder) = &mut self.replay {
            recorder
                .record_move(turn, player, mv)
                .map_err(|error| error.to_string())?;
        }
        let portfolio = self.portfolio.as_mut().unwrap();
        for (i, &Order(kind, _, target)) in portfolio.orders.iter().enumerate() {
            if kind == ATTACK {
                portfolio.remaining[i] = !planner::owns(&self.game, portfolio.trace.seat, target)
                    && !planner::occupies(&self.game, portfolio.trace.seat, target);
            }
        }
        if let Some(order) = served.filter(|&order| {
            let plan = self.portfolio.as_ref().unwrap();
            plan.orders[order].0 == SAVE_FOR_TECH
                && orders::completed(
                    plan.orders[order],
                    &plan.before,
                    &self.game,
                    plan.trace.seat,
                )
        }) {
            self.portfolio.as_mut().unwrap().remaining[order] = false;
        }
        self.metrics.actions += 1;
        self.ply += 1;
        if ending || is_game_over(&self.game.state) {
            if !ending {
                let seat = self.portfolio.as_ref().unwrap().trace.seat;
                let end = if self.recording || self.planner_fork.is_some() {
                    self.packed(seat)?
                } else {
                    String::new()
                };
                self.grade(end);
            }
            self.finish_turn()?;
        }
        Ok(())
    }

    fn execute_turn(&mut self, selected: Vec<usize>) -> Result<(), String> {
        if self.portfolio.is_some() {
            return Err("Strategist execution requires a fresh portfolio".into());
        }
        let decision = self
            .decision
            .take()
            .ok_or("portfolio needs a root observation")?;
        self.plan(&decision, selected)?;
        self.decision = Some(decision);
        while let Some(portfolio) = self.portfolio.as_ref() {
            let view = observation(&self.game, self.game.current_player_id());
            let bot = self.actors[(view.current_player_id() - 1) as usize]
                .get_or_insert_with(Strategist::new);
            let mut orders = portfolio.orders.clone();
            for (i, Order(kind, source, target)) in orders.iter_mut().enumerate() {
                if *kind == ATTACK {
                    if !portfolio.remaining[i]
                        && planner::occupies(&view, view.current_player_id(), *target)
                    {
                        *source = *target;
                    } else if let Some(landing) = portfolio.attack_setup[i] {
                        *source = landing;
                    }
                }
            }
            let action = orders::strategist_choice(
                bot,
                &view,
                &self.decision.as_ref().unwrap().legal,
                &orders,
                &portfolio.remaining,
                &portfolio.witnessed,
            )
            .ok_or("Strategist did not select a legal portfolio action")?;
            self.step(Command {
                plan: None,
                action,
                audit_scores: None,
            })?;
            if self.portfolio.is_some() {
                self.prepare(false)?;
            }
        }
        Ok(())
    }

    fn grade(&mut self, end: String) {
        let p = self.portfolio.as_mut().unwrap();
        p.trace.end = end;
        if let Some(fork) = &mut self.planner_fork {
            fork.pre = Some(self.events.outcome(&self.game, false).sides);
        }
        p.trace.completed = p
            .orders
            .iter()
            .zip(&p.remaining)
            .enumerate()
            .map(|(i, (&order, &remaining))| {
                if order.0 == ATTACK && p.witnessed[i] {
                    return true;
                }
                (order.0 != 2 || !remaining)
                    && orders::completed(order, &p.before, &self.game, p.trace.seat)
            })
            .collect();
        self.metrics.turns += 1;
        self.metrics.turns_by_count[p.orders.len()] += 1;
        self.metrics.all_met_by_count[p.orders.len()] +=
            usize::from(p.trace.completed.iter().all(|met| *met));
        let required = p.trace.initially_met.iter().filter(|&&met| !met).count();
        self.metrics.required_by_count[required] += 1;
        self.metrics.all_required_met_by_count[required] += usize::from(
            p.trace
                .completed
                .iter()
                .zip(&p.trace.initially_met)
                .all(|(&met, &initial)| met || initial),
        );
        for ((order, &met), &witnessed) in p.orders.iter().zip(&p.trace.completed).zip(&p.witnessed)
        {
            self.metrics.orders[order.0 as usize] += 1;
            self.metrics.met[order.0 as usize] += usize::from(met);
            self.metrics.witnessed_met[order.0 as usize] += usize::from(met && witnessed);
            if let Some(target) = order.technology()
                && let (Some(before), Some(after)) = (
                    orders::funding(*order, &p.before, p.trace.seat),
                    orders::funding(*order, &self.game, p.trace.seat),
                )
            {
                self.metrics.funding_progressed += usize::from(
                    after.remaining_steps < before.remaining_steps || after.gap < before.gap,
                );
                p.trace.funding = Some(FundingTrace {
                    target,
                    before,
                    after,
                });
            }
        }
        if let Some(details) = self.turn_details.as_mut() {
            let capture_options: Vec<_> = p
                .trace
                .candidates
                .iter()
                .filter(|order| order.0 == orders::CAPTURE)
                .map(|&order| {
                    [
                        order.2,
                        usize::from(orders::completed(
                            order,
                            &p.before,
                            &self.game,
                            p.trace.seat,
                        )),
                    ]
                })
                .collect();
            details.push(json!({
                "turn": p.trace.turn,
                "seat": p.trace.seat,
                "units_at_start": p.before.state.tribes[&p.trace.seat].units.len(),
                "candidates": p.trace.candidates.len(),
                "orders": p.orders,
                "initially_met": p.trace.initially_met,
                "completed": p.trace.completed,
                "witnessed": p.witnessed,
                "capture_options": capture_options,
                "funding": p.trace.funding,
            }));
            if self.exploration.measure && self.seat == Some(p.trace.seat) {
                details.last_mut().unwrap()["fog"] = self.exploration.grade(p, &self.game);
            }
        }
    }

    fn finish_turn(&mut self) -> Result<(), String> {
        let portfolio = self.portfolio.take().unwrap();
        let turn = portfolio.trace;
        self.ply = 0;
        if let Some(fork) = self.planner_fork.take() {
            self.planner_result = Some(fork.finish(
                self,
                turn,
                &portfolio.attack_setup,
                &portfolio.attack_entry,
                &portfolio.witnessed,
            )?);
            return Ok(());
        }
        if let Some(mut branch) = self.commitment.take() {
            if self.hierarchy_arena {
                self.advance_opponent()?;
                if branch.advance_live() && !is_game_over(&self.game.state) {
                    self.commitment = Some(branch);
                } else {
                    self.previous_commitment = Some(branch.spec());
                }
                return Ok(());
            }
            self.planner_result = branch.finish_exchange(self, turn)?;
            if self.planner_result.is_none() {
                self.commitment = Some(branch);
            }
            return Ok(());
        }
        if self.recording {
            let opponent = 3 - turn.seat;
            if let Some(mut pending) = self.awaiting_reply[(opponent - 1) as usize].take() {
                pending.reply = Some(self.packed(opponent)?);
                self.traces.push(pending);
            }
            if is_game_over(&self.game.state) {
                self.traces.push(turn);
            } else {
                let idx = (turn.seat - 1) as usize;
                self.awaiting_reply[idx] = Some(turn);
            }
        }
        self.advance_opponent()
    }

    fn save(&mut self, output: &Path) -> Result<(), String> {
        if !is_game_over(&self.game.state) {
            return Err("cannot save an unfinished portfolio game".into());
        }
        timed_file_game(output, self.seed, |sink: &TrajectorySink| {
            for trace in self.traces.drain(..) {
                sink.write(&trace)?;
            }
            sink.write(&json!({"type":"result", "schema":SCHEMA, "seed":self.seed,
                "game_mode":self.game.state.settings.mode, "max_turns":self.game.state.settings.max_turns,
                "results":[result_of(&self.game, 1).0, result_of(&self.game, 2).0]}))
        })
        .map(|_| ())
    }
}

pub(crate) fn run(args: &Args) -> Result<(), String> {
    let entries = seeds(args)?;
    let worker_pool = pool(args)?;
    let mut boards = Vec::new();
    let mut trials = Vec::new();
    let mut planner_roots = Vec::new();
    let mut commitment_probes = Vec::<Board>::new();
    let output_path = args.output.as_deref().map(Path::new);
    if let Some(path) = output_path {
        fs::create_dir_all(path).map_err(|error| error.to_string())?;
    }
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    let mut lines = std::io::stdin().lock().lines();
    while let Some(line) = lines.next() {
        let line = line.map_err(|error| error.to_string())?;
        let request: Request = serde_json::from_str(&line).map_err(|error| error.to_string())?;
        let reply = match request {
            #[cfg(all(feature = "metal-eval", target_os = "macos"))]
            Request::GoalBeam { config } => executor::run(
                args,
                &entries,
                &worker_pool,
                config,
                executor::Bridge {
                    input: &mut lines,
                    output: &mut output,
                },
            )?,
            Request::Teach {
                arena,
                plain,
                map_size,
                order_cap,
                turn_details,
                funding_demos,
                legacy_goals,
                game_mode,
            } => {
                let map_size = match map_size.unwrap_or(11) {
                    11 => MapSize::Tiny,
                    14 => MapSize::Small,
                    _ => {
                        return Err("Strategist portfolios support 11×11 and 14×14 Drylands".into());
                    }
                };
                let order_cap = order_cap.unwrap_or(MAX_ORDERS);
                if !(1..=MAX_ORDERS).contains(&order_cap) {
                    return Err(format!(
                        "portfolio order cap must be 1 through {MAX_ORDERS}"
                    ));
                }
                if map_size != MapSize::Tiny && output_path.is_some() && !arena {
                    return Err("packed training traces require 11×11 boards".into());
                }
                if funding_demos && (arena || plain || output_path.is_none()) {
                    return Err("funding demonstrations require teacher trace collection".into());
                }
                let rows = worker_pool.install(|| {
                    entries
                        .par_iter()
                        .flat_map_iter(|&entry| {
                            let seats = if arena {
                                &[Some(1), Some(2)][..]
                            } else {
                                &[None][..]
                            };
                            seats.iter().map(move |&seat| (entry, seat))
                        })
                        .map(|(entry, seat)| {
                            let mut board = Board::new(
                                entry,
                                args.max_turns,
                                seat,
                                map_size,
                                game_mode.mode(),
                                args.fixed_policy,
                                output_path.is_some() && !arena,
                                false,
                            );
                            board.legacy_goals = legacy_goals;
                            board.advance_opponent()?;
                            board.turn_details = turn_details.then(Vec::new);
                            while !is_game_over(&board.game.state) {
                                board.teach(plain, order_cap, funding_demos)?;
                            }
                            if let Some(output) = output_path.filter(|_| !arena) {
                                board.save(output)?;
                            }
                            Ok(board.summary_with_details())
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::Start {
                arena,
                teacher_goals,
                turn_details,
                actor_teacher,
                actor_endpoints,
                actor_audit,
                actor_audit_bound,
                actor_fork_rate,
                adherence_arena,
                goal_bound_opponent,
                legacy_goals,
                play_metrics,
                capital_safety,
                hierarchy_arena,
                game_mode,
                replay_seat,
            } => {
                if let Some(seat) = replay_seat
                    && (!arena
                        || !goal_bound_opponent
                        || entries.len() != 1
                        || !(1..=2).contains(&seat))
                {
                    return Err("replay recording requires one arena map, a bound opponent, and seat 1 or 2".into());
                }
                if adherence_arena && (!arena || !teacher_goals) {
                    return Err("the adherence arena requires Strategist-issued goals".into());
                }
                if hierarchy_arena && (!arena || !teacher_goals || legacy_goals) {
                    return Err(
                        "the hierarchy arena requires modern teacher goals and fixed opponents"
                            .into(),
                    );
                }
                if goal_bound_opponent
                    && (!arena
                        || !teacher_goals
                        || actor_audit
                        || !matches!(args.fixed_policy, FixedPolicy::Strategist))
                {
                    return Err(
                        "a bound opponent requires a Strategist arena with goals and no move audit"
                            .into(),
                    );
                }
                if actor_teacher.is_some() && (arena || output_path.is_none()) {
                    return Err("actor imitation labels require self-play trace collection".into());
                }
                if actor_endpoints && actor_teacher.is_none() {
                    return Err("actor endpoint probes require teacher labels".into());
                }
                if actor_audit && (!arena || !matches!(args.fixed_policy, FixedPolicy::Strategist))
                {
                    return Err("actor audit requires an arena against Strategist".into());
                }
                if actor_audit_bound && !actor_audit {
                    return Err("bound Strategist requires the actor audit".into());
                }
                if actor_fork_rate.is_some() && !matches!(actor_teacher, Some(ActorTeacher::Plain))
                {
                    return Err("actor continuation forks require plain Strategist labels".into());
                }
                boards = worker_pool.install(|| {
                    entries
                        .par_iter()
                        .flat_map_iter(|&entry| {
                            let seats = if arena {
                                &[Some(1), Some(2)][..]
                            } else {
                                &[None][..]
                            };
                            seats.iter().map(move |&seat| (entry, seat))
                        })
                        .map(|(entry, seat)| {
                            let mut board = Board::new(
                                entry,
                                args.max_turns,
                                seat,
                                MapSize::Tiny,
                                game_mode.mode(),
                                args.fixed_policy,
                                output_path.is_some() && !arena,
                                goal_bound_opponent,
                            );
                            board.teacher_goals = teacher_goals;
                            board.adherence_arena = adherence_arena;
                            board.legacy_goals = legacy_goals;
                            board.play_metrics = play_metrics;
                            board.capital_safety = capital_safety;
                            board.hierarchy_arena = hierarchy_arena;
                            if play_metrics {
                                board.events.track_play_style();
                            }
                            if let Some(learned) =
                                replay_seat.filter(|&learned| Some(learned) == seat)
                            {
                                board.record_replay(learned);
                            }
                            board.advance_opponent()?;
                            board.turn_details = turn_details.then(Vec::new);
                            board.actor_teachers = actor_teacher
                                .map(|kind| (kind, std::array::from_fn(|_| Strategist::new())));
                            board.actor_endpoints = actor_endpoints;
                            board.actor_audit = seat.filter(|_| actor_audit).map(|seat| {
                                actor_audit::Audit::new(entry.seed, seat, actor_audit_bound)
                            });
                            board.actor_forks = actor_fork_rate
                                .map(|rate| (StdRng::seed_from_u64(entry.seed as u64), rate));
                            Ok(board)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(worker_pool.install(|| {
                    boards
                        .par_iter_mut()
                        .map(Board::state)
                        .collect::<Result<Vec<_>, _>>()
                })?)
            }
            Request::Step { commands } => {
                if boards.is_empty() || commands.len() != boards.len() {
                    return Err("portfolio command count differs from the live batch".into());
                }
                json!(worker_pool.install(|| {
                    boards
                        .par_iter_mut()
                        .zip(commands.into_par_iter())
                        .map(|(board, command)| {
                            if board.planner_result.is_none() && !is_game_over(&board.game.state) {
                                board.step(
                                    command.ok_or("active portfolio board needs a command")?,
                                )?;
                                if is_game_over(&board.game.state) && board.recording {
                                    board.save(output_path.unwrap())?;
                                }
                            } else if command.is_some() {
                                return Err("terminal portfolio board received a command".into());
                            }
                            board.state()
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?)
            }
            Request::Execute { plans } => {
                if boards.is_empty() || plans.len() != boards.len() {
                    return Err("portfolio plan count differs from the live batch".into());
                }
                json!(worker_pool.install(|| {
                    boards
                        .par_iter_mut()
                        .zip(plans.into_par_iter())
                        .map(|(board, plan)| {
                            if !is_game_over(&board.game.state) {
                                board.execute_turn(
                                    plan.ok_or("active portfolio board needs a plan")?,
                                )?;
                                if is_game_over(&board.game.state) && board.recording {
                                    board.save(output_path.unwrap())?;
                                }
                            } else if plan.is_some() {
                                return Err("terminal portfolio board received a plan".into());
                            }
                            board.state()
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?)
            }
            Request::AdherencePanel {
                archive,
                per_game,
                position,
                goal_contract,
                trace_contract,
            } => {
                if per_game == 0 {
                    return Err("the adherence panel needs a positive sample count".into());
                }
                if trace_contract && (!goal_contract || position != adherence::Position::First) {
                    return Err("contract traces require certified turn starts".into());
                }
                let games = worker_pool.install(|| {
                    entries
                        .par_iter()
                        .map(|&entry| {
                            adherence::replay(
                                entry,
                                &archive,
                                args.max_turns,
                                per_game,
                                position,
                                goal_contract,
                                trace_contract,
                                false,
                                None,
                                None,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()
                })?;
                trials = games.into_iter().flatten().collect();
                if trials.is_empty() {
                    return Err("the adherence panel contains no eligible turns".into());
                }
                json!(
                    trials
                        .iter()
                        .map(adherence::Trial::state)
                        .collect::<Result<Vec<_>, _>>()?
                )
            }
            Request::AdherenceLabels {
                method,
                cards,
                edits,
            } => {
                let edits = adherence::edits(edits)?;
                let rows = worker_pool.install(|| {
                    trials
                        .par_iter()
                        .map(|trial| trial.labels(method, edits.get(&trial.id), cards))
                        .collect::<Result<Vec<_>, _>>()
                })?;
                json!(rows)
            }
            Request::AdherenceStep { choices } => {
                if choices.len() != trials.len() {
                    return Err("wrong number of adherence trial actions".into());
                }
                json!(worker_pool.install(|| {
                    trials
                        .par_iter_mut()
                        .zip(choices.into_par_iter())
                        .map(|(trial, choice)| trial.step(choice))
                        .collect::<Result<Vec<_>, _>>()
                })?)
            }
            Request::AdherenceTeacher => {
                json!(worker_pool.install(|| {
                    trials
                        .par_iter()
                        .map(adherence::Trial::teacher)
                        .collect::<Result<Vec<_>, _>>()
                })?)
            }
            Request::AdherenceCorrections {
                choices,
                preserve_reachable,
            } => {
                if choices.len() != trials.len() {
                    return Err("wrong number of adherence correction indices".into());
                }
                let rows = worker_pool.install(|| {
                    trials
                        .par_iter()
                        .zip(choices)
                        .map(|(trial, choice)| trial.correction(choice, preserve_reachable))
                        .collect::<Result<Vec<_>, _>>()
                })?;
                json!(rows.into_iter().flatten().collect::<Vec<_>>())
            }
            Request::AdherenceWitnesses => {
                json!(worker_pool.install(|| {
                    trials
                        .par_iter()
                        .map(adherence::Trial::witnesses)
                        .collect::<Result<Vec<_>, _>>()
                })?)
            }
            Request::VillageRoots {
                through_turn,
                min_support_distance,
            } => {
                if !(1..=args.max_turns - 5).contains(&through_turn)
                    || !(1..=11).contains(&min_support_distance)
                {
                    return Err("invalid village opening window or support distance".into());
                }
                let prepared = worker_pool.install(|| {
                    entries
                        .par_iter()
                        .map(|&entry| {
                            village::opening(entry, args.max_turns, through_turn, min_support_distance)
                        })
                        .collect::<Result<Vec<_>, _>>()
                })?;
                let (roots, rows): (Vec<_>, Vec<_>) = prepared.into_iter().flatten().unzip();
                planner_roots = roots;
                json!(rows)
            }
            Request::PlannerRoots {
                archive,
                per_game,
                limit,
                game_mode,
                root_ids,
                commitments,
            } => {
                if per_game == 0 || limit == 0 {
                    return Err("planner roots require positive per-game and limit counts".into());
                }
                let games = worker_pool.install(|| {
                    entries
                        .par_iter()
                        .map(|&entry| {
                            adherence::replay(
                                entry,
                                &archive,
                                args.max_turns,
                                per_game,
                                adherence::Position::First,
                                false,
                                false,
                                true,
                                Some(game_mode.mode()),
                                root_ids.as_ref(),
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()
                })?;
                let mut roots = games.into_iter().flatten().collect::<Vec<_>>();
                roots.truncate(limit);
                if roots.is_empty() {
                    return Err("planner experiment had no verified roots".into());
                }
                let prepared = worker_pool.install(|| {
                    roots
                        .into_par_iter()
                        .map(|trial| {
                            let (board, mut row) = trial.planner_board()?;
                            if commitments {
                                row["commitments"] = commitment::opportunities(&observation(
                                    &board.game,
                                    board.game.current_player_id(),
                                ));
                                row["commitment_capital"] = json!(
                                    polyfish::functions::get_capital_city(
                                        &board.game.state,
                                        board.game.current_player_id()
                                    )
                                    .map(|city| city.idx)
                                );
                            }
                            Ok::<_, String>((board, row))
                        })
                        .collect::<Result<Vec<_>, _>>()
                })?;
                let (roots, rows): (Vec<_>, Vec<_>) = prepared.into_iter().unzip();
                planner_roots = roots;
                json!(rows)
            }
            Request::PlannerFork { plans } => {
                if planner_roots.is_empty() || plans.len() != planner_roots.len() {
                    return Err("planner fork plans must match the verified roots".into());
                }
                if plans.iter().all(Vec::is_empty) {
                    return Err("planner fork batch has no selected roots".into());
                }
                let built = worker_pool.install(|| {
                    planner_roots
                        .par_iter()
                        .zip(plans.into_par_iter())
                        .map(|(root, plans)| {
                            if plans.len() > 8 {
                                return Err("planner roots support at most eight portfolios".into());
                            }
                            let mut unique = std::collections::BTreeSet::new();
                            plans
                                .into_iter()
                                .enumerate()
                                .map(|(index, plan)| {
                                    let mut key = plan.clone();
                                    key.sort_unstable();
                                    if !unique.insert(key) {
                                        return Err(
                                            "planner fork received duplicate portfolios".into()
                                        );
                                    }
                                    root.planner_branch(index, plan)
                                })
                                .collect::<Result<Vec<_>, String>>()
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                boards = built.into_iter().flatten().collect();
                json!(worker_pool.install(|| {
                    boards
                        .par_iter_mut()
                        .map(Board::state)
                        .collect::<Result<Vec<_>, _>>()
                })?)
            }
            Request::CommitmentFork { branches } => {
                if branches.len() != planner_roots.len()
                    || branches.iter().all(Vec::is_empty)
                    || branches.iter().any(|specs| specs.len() > 8)
                {
                    return Err(
                        "commitment branches must match the verified roots and batch limit".into(),
                    );
                }
                let built = worker_pool.install(|| {
                    planner_roots
                        .par_iter()
                        .zip(branches.into_par_iter())
                        .map(|(root, specs)| {
                            let mut unique = Vec::new();
                            specs
                                .into_iter()
                                .enumerate()
                                .map(|(index, spec)| {
                                    if unique.contains(&spec) {
                                        return Err("duplicate commitment branch".into());
                                    }
                                    unique.push(spec);
                                    root.commitment_branch(index, spec, args.fixed_policy)
                                })
                                .collect::<Result<Vec<_>, String>>()
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                boards = built.into_iter().flatten().collect();
                json!(worker_pool.install(|| {
                    boards
                        .par_iter_mut()
                        .map(Board::state)
                        .collect::<Result<Vec<_>, _>>()
                })?)
            }
            Request::CommitmentProbes { alternatives } => {
                if alternatives.len() != boards.len()
                    || alternatives.iter().any(|plans| plans.len() > 3)
                {
                    return Err(
                        "commitment probes must match the live batch and branch limit".into(),
                    );
                }
                let mut next = Vec::new();
                for (board, plans) in boards.iter().zip(alternatives) {
                    for plan in plans {
                        next.push(board.commitment_probe(next.len(), plan)?);
                    }
                }
                commitment_probes = next;
                json!(worker_pool.install(|| {
                    commitment_probes
                        .par_iter_mut()
                        .map(Board::state)
                        .collect::<Result<Vec<_>, _>>()
                })?)
            }
            Request::StepCommitmentProbes { commands } => {
                if commitment_probes.is_empty() || commands.len() != commitment_probes.len() {
                    return Err("commitment probe action count differs from the batch".into());
                }
                json!(worker_pool.install(|| {
                    commitment_probes
                        .par_iter_mut()
                        .zip(commands.into_par_iter())
                        .map(|(board, command)| {
                            if board.planner_result.is_none() {
                                board.step(
                                    command.ok_or("active commitment probe needs an action")?,
                                )?;
                            } else if command.is_some() {
                                return Err("finished commitment probe received an action".into());
                            }
                            if let Some(result) = &board.planner_result {
                                Ok(result.clone())
                            } else {
                                board.state()
                            }
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?)
            }
            Request::AssignCommitments { goals } => {
                if goals.len() != boards.len() {
                    return Err("high goals must match the live batch".into());
                }
                let updated = worker_pool.install(|| {
                    boards
                        .par_iter_mut()
                        .zip(goals.into_par_iter())
                        .enumerate()
                        .filter_map(|(i, (board, goal))| goal.map(|goal| (i, board, goal)))
                        .map(|(i, board, goal)| Ok((i, board.assign_commitment(goal)?)))
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(updated)
            }
            Request::PlannerResults => {
                if boards.is_empty() || boards.iter().any(|board| board.planner_result.is_none()) {
                    return Err("planner results require every fork to complete".into());
                }
                json!(
                    boards
                        .iter()
                        .map(|board| board.planner_result.as_ref().unwrap())
                        .collect::<Vec<_>>()
                )
            }
            Request::ExportReplay => {
                let board = boards
                    .iter_mut()
                    .find(|board| board.replay.is_some())
                    .ok_or("no arena replay was recorded")?;
                json!(board.export_replay()?)
            }
            Request::Finish => {
                if boards.is_empty() || boards.iter().any(|board| !is_game_over(&board.game.state))
                {
                    return Err("finish requires a completed portfolio batch".into());
                }
                json!(
                    boards
                        .iter()
                        .map(Board::summary_with_details)
                        .collect::<Vec<_>>()
                )
            }
        };
        serde_json::to_writer(&mut output, &reply).map_err(|error| error.to_string())?;
        writeln!(output)
            .and_then(|_| output.flush())
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}
