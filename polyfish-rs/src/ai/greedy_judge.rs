//! Greedy with one round of look-ahead, read by the value head (EXP_VALUE_002).
//!
//! Greedy's own move and its next-best alternatives are each played out by
//! Greedy for both sides until control returns to the mover; the board reached
//! is scored by `v_win` and the best-scoring candidate is played. When no
//! alternative beats Greedy's move by more than `margin`, Greedy's move stands,
//! so a judge that cannot tell the candidates apart leaves plain Greedy.
//!
//! Needs `adversarial_search()` for the opponent's reply to be simulated;
//! without it the rollout stops at the mover's own next turn.
//!
//! Greedy never ends a turn while a move it values remains, so by default
//! neither does this agent. `Stop` adds "end the turn here" as one more
//! candidate where Greedy is about to spend stars, which is the only way the
//! judge can choose to bank them.
//!
//! As a teacher it exports each decision as a policy target (`label`), and as a
//! pupil it can take its candidates in the order the policy head ranks them
//! (`Proposer::Policy`) in place of Greedy's score (EXP_TEACH_003), or at random
//! (`Proposer::Random`), which prices what either ranking is worth.

use crate::actions::UndoCallback;
use crate::ai::eval_server::{Evaluator, InlineEvalHandle};
use crate::ai::features::{RawFeatures, state_to_cpu_features};
use crate::ai::heuristic_mcts::{GreedyHeuristicAgent, Hold};
use crate::ai::mcts_types::MoveVisit;
use crate::ai::network::PolyZeroNet;
use crate::ai::policy_composer;
use crate::game::Game;
use crate::moves::Move;
use crate::states::{GameState, PlayerId};
use crate::types::MoveType;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Value of a rollout that ends in the mover's elimination / the opponent's;
/// outside `v_win`'s [-1, 1] so no judged position outranks or undercuts them.
const ELIMINATED: f32 = -2.0;
const ELIMINATOR: f32 = 2.0;
/// Rollout safety cap, in moves.
const ROLLOUT_CAP: usize = 4000;
const MOVE_TYPES: usize = MoveType::Resign as usize + 1;

/// What scores the board a rollout reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judge {
    /// The network's `v_win` from the mover's point of view.
    Value,
    /// Score margin, mover minus opponent: the control arm.
    Score,
    /// No opinion: only an elimination inside the rollout separates candidates.
    None,
    /// Stars in hand: a judge that wants to bank, so tests can force a stop.
    #[cfg(test)]
    Bank,
}

/// When ending the turn is offered against a move Greedy wants to make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// Never: the turn ends where Greedy ends it.
    Never,
    /// Whenever Greedy's own move spends stars.
    Spend,
    /// Only when every move Greedy has left spends stars.
    Tail,
}

/// What ranks the alternatives to Greedy's own move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proposer {
    /// Greedy's score for each move.
    Greedy,
    /// The network's policy prior for the position.
    Policy,
    /// Nothing: a draw seeded by the position, the control for the other two.
    Random,
}

pub struct GreedyJudgeAgent<'a> {
    evaluator: &'a Evaluator,
    greedy: GreedyHeuristicAgent,
    /// Candidate moves per decision, Greedy's own included.
    pub candidates: usize,
    /// Game turns of Greedy play before the board is judged.
    pub horizon: i32,
    /// Edge over Greedy's own move an alternative needs to be played.
    pub margin: f32,
    pub judge: Judge,
    pub stop: Stop,
    pub proposer: Proposer,
    /// A second network whose policy head ranks in place of the judge's own.
    pub proposer_net: Option<Evaluator>,
    /// No look-ahead and no judge: play the policy's first choice among the moves
    /// Greedy values, and end the turn where Greedy does. Measures the policy alone.
    pub policy_plays: bool,
    /// Temperature of the exported policy label, in the judge's value units;
    /// 0 puts the whole label on the move played.
    pub label_temp: f32,
    /// Decisions made / decisions where the judge overrode Greedy.
    pub decisions: u64,
    pub overrides: u64,
    /// Overrides that ended the turn, in total and by the move Greedy wanted.
    pub stops: u64,
    pub stops_by: [u64; MOVE_TYPES],
    /// Turns ended / stars still in hand when they ended.
    pub turns: u64,
    pub banked: i64,
    /// Which arena side's knobs this agent read (0 = the shared ones); printed with the stats.
    pub side: u8,
    /// Candidates judged, summed over decisions: shows how often `candidates` is the limit.
    pub weighed: u64,
}

enum Leaf {
    Terminal(f32),
    Position(RawFeatures),
    Score(f32),
}

/// `<key>_<side>` when `side` is 1 or 2 and that variable is set, else `<key>`.
fn knob_from<T: std::str::FromStr>(
    get: impl Fn(&str) -> Option<String>,
    key: &str,
    side: u8,
    default: T,
) -> T {
    let own = (side > 0).then(|| get(&format!("{key}_{side}"))).flatten();
    own.or_else(|| get(key))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn knob<T: std::str::FromStr>(key: &str, side: u8, default: T) -> T {
    knob_from(|k| std::env::var(k).ok(), key, side, default)
}

/// The network at `path` on the CPU, loaded once per process. A path that does not
/// load is fatal: falling back to the judge's own policy would change the match silently.
fn second_net(path: &str) -> Arc<PolyZeroNet> {
    static NETS: OnceLock<Mutex<HashMap<String, Arc<PolyZeroNet>>>> = OnceLock::new();
    let mut nets = NETS.get_or_init(Default::default).lock().unwrap();
    if let Some(net) = nets.get(path) {
        return net.clone();
    }
    let device = candle_core::Device::Cpu;
    // SAFETY: the checkpoint is mapped read-only, as every other loader of it does.
    let vars = unsafe {
        candle_nn::VarBuilder::from_mmaped_safetensors(&[path], candle_core::DType::F32, &device)
    };
    let net = vars
        .and_then(PolyZeroNet::new)
        .unwrap_or_else(|e| panic!("GREEDY_JUDGE_PROPOSER_MODEL={path}: {e}"));
    let net = Arc::new(net);
    nets.insert(path.to_string(), net.clone());
    net
}

/// Every move but EndTurn that Greedy gives a finite score, best first.
fn valued_moves(game: &Game) -> Vec<Box<dyn Move>> {
    let mut scored: Vec<(f32, Box<dyn Move>)> = game
        .legal_moves()
        .into_iter()
        .filter(|m| m.move_type() != MoveType::EndTurn)
        .map(|m| (crate::ai::scoring::score_move(game, m.as_ref()), m))
        .filter(|(score, _)| *score > f32::NEG_INFINITY)
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().map(|(_, m)| m).collect()
}

/// A name the knob does not know is fatal: read as Greedy it would turn a
/// proposer match into Greedy against itself without a word.
fn proposer_from(name: &str, has_model: bool) -> Proposer {
    match name {
        "policy" => Proposer::Policy,
        "random" => Proposer::Random,
        "" | "greedy" if has_model => Proposer::Policy,
        "" | "greedy" => Proposer::Greedy,
        other => panic!("GREEDY_JUDGE_PROPOSER={other}: expected greedy, policy or random"),
    }
}

/// `items` in an order drawn from `seed` (Fisher-Yates on SplitMix64), so a
/// position always gets the same draw and a match replays exactly.
fn shuffled<T>(mut items: Vec<T>, mut seed: u64) -> Vec<T> {
    let mut next = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..items.len()).rev() {
        items.swap(i, (next() % (i as u64 + 1)) as usize);
    }
    items
}

fn same_move(a: &dyn Move, b: &dyn Move) -> bool {
    a.move_type() == b.move_type()
        && a.source_idx().ok() == b.source_idx().ok()
        && a.target_idx().ok() == b.target_idx().ok()
        && a.structure_type().ok() == b.structure_type().ok()
        && a.unit_type().ok() == b.unit_type().ok()
        && a.tech_type().ok() == b.tech_type().ok()
        && a.ability_type().ok() == b.ability_type().ok()
        && a.reward_type().ok() == b.reward_type().ok()
}

fn visit(m: &dyn Move, visits: f32) -> MoveVisit {
    MoveVisit {
        move_type: m.move_type(),
        visits,
        source_idx: m.source_idx().ok(),
        target_idx: m.target_idx().ok(),
        structure_type: m.structure_type().ok(),
        unit_type: m.unit_type().ok(),
        tech_type: m.tech_type().ok(),
        ability_type: m.ability_type().ok(),
        reward_type: m.reward_type().ok(),
    }
}

fn stars(state: &GameState, pid: PlayerId) -> i32 {
    state.tribes.get(&pid).map_or(0, |t| t.stars)
}

/// Whether playing `m` costs `me` stars, measured by simulating it.
fn spends_stars(game: &mut Game, m: &dyn Move, me: PlayerId) -> bool {
    let before = stars(&game.state, me);
    let Some(undo) = game.simulate_generated(m) else {
        return false;
    };
    let after = stars(&game.state, me);
    undo(&mut game.state);
    after < before
}

fn alive(state: &GameState, pid: PlayerId) -> bool {
    state
        .tribes
        .get(&pid)
        .is_some_and(|t| t.killed_turn <= 0 && t.resigned_turn <= 0)
}

impl<'a> GreedyJudgeAgent<'a> {
    /// Knobs default to 4 candidates, 1 turn, margin 0, the value head, and are
    /// overridable through `GREEDY_JUDGE_K` / `_HORIZON` / `_MARGIN` / `_EVAL=score|none`
    /// / `_ENDTURN=spend|tail` / `_HOLD=1` (the inner Greedy holds, see `Hold::from_env`)
    /// / `_PROPOSER=policy|random` / `_PROPOSER_MODEL=<checkpoint>` (a second network proposes)
    /// / `_LABEL_TEMP` (default 0.0125, a quarter of the margin in use)
    /// / `_PLAY=policy` (the policy alone, no look-ahead).
    /// `GREEDY_JUDGE_STATS=1` prints each agent's override counts when it is dropped.
    pub fn new(evaluator: &'a Evaluator) -> Self {
        Self::for_side(evaluator, 0)
    }

    /// `new` for one side of an arena match: `GREEDY_JUDGE_<KNOB>_<side>` (side 1 or 2)
    /// takes precedence over `GREEDY_JUDGE_<KNOB>`, so two settings can meet.
    pub fn for_side(evaluator: &'a Evaluator, side: u8) -> Self {
        let proposer_model = knob("GREEDY_JUDGE_PROPOSER_MODEL", side, String::new());
        Self {
            evaluator,
            greedy: GreedyHeuristicAgent::new().with_hold(
                if knob("GREEDY_JUDGE_HOLD", side, 0u8) != 0 {
                    Hold::from_env()
                } else {
                    Hold::NONE
                },
            ),
            candidates: knob("GREEDY_JUDGE_K", side, 4usize).max(1),
            horizon: knob("GREEDY_JUDGE_HORIZON", side, 1i32).max(1),
            margin: knob("GREEDY_JUDGE_MARGIN", side, 0.0f32),
            judge: match knob("GREEDY_JUDGE_EVAL", side, String::new()).as_str() {
                "score" => Judge::Score,
                "none" => Judge::None,
                _ => Judge::Value,
            },
            stop: match knob("GREEDY_JUDGE_ENDTURN", side, String::new()).as_str() {
                "spend" => Stop::Spend,
                "tail" => Stop::Tail,
                _ => Stop::Never,
            },
            proposer: proposer_from(
                &knob("GREEDY_JUDGE_PROPOSER", side, String::new()),
                !proposer_model.is_empty(),
            ),
            proposer_net: (!proposer_model.is_empty())
                .then(|| Evaluator::Inline(InlineEvalHandle::new(second_net(&proposer_model)))),
            policy_plays: knob("GREEDY_JUDGE_PLAY", side, String::new()) == "policy",
            label_temp: knob("GREEDY_JUDGE_LABEL_TEMP", side, 0.0125f32),
            side,
            weighed: 0,
            decisions: 0,
            overrides: 0,
            stops: 0,
            stops_by: [0; MOVE_TYPES],
            turns: 0,
            banked: 0,
        }
    }

    /// `moves` in the order the policy head ranks them for this position, best first.
    /// Ties, and a position that cannot be evaluated, keep the order given.
    fn by_policy(
        &self,
        game: &Game,
        me: PlayerId,
        moves: Vec<Box<dyn Move>>,
    ) -> Vec<Box<dyn Move>> {
        let Ok(features) = state_to_cpu_features(&game.state, me) else {
            return moves;
        };
        let evaluator = self.proposer_net.as_ref().unwrap_or(self.evaluator);
        let Some((_, _, policy)) = evaluator.evaluate(vec![features]).pop() else {
            return moves;
        };
        let map_size = game.state.settings.size as usize;
        let log_probs = policy_composer::compute_move_log_probs_raw(&policy, &moves, map_size);
        let mut ranked: Vec<(f32, Box<dyn Move>)> = log_probs.into_iter().zip(moves).collect();
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        ranked.into_iter().map(|(_, m)| m).collect()
    }

    /// The policy's first choice among the moves Greedy gives a finite score, or
    /// Greedy's own move when that is to end the turn.
    fn policy_move(&self, game: &mut Game, me: PlayerId) -> Option<Box<dyn Move>> {
        let own = self.greedy.select_move(game)?;
        if own.move_type() == MoveType::EndTurn {
            return Some(own);
        }
        self.by_policy(game, me, valued_moves(game))
            .into_iter()
            .next()
            .or(Some(own))
    }

    /// Greedy's move first, then the alternatives `self.proposer` ranks best, then
    /// ending the turn where `self.stop` offers it.
    fn candidate_moves(&self, game: &mut Game, me: PlayerId) -> Vec<Box<dyn Move>> {
        let Some(own) = self.greedy.select_move(game) else {
            return Vec::new();
        };
        if own.move_type() == MoveType::EndTurn {
            return vec![own];
        }
        let mut offer_stop = self.stop != Stop::Never && spends_stars(game, own.as_ref(), me);
        let mut end_turn = None;
        let mut scored: Vec<(f32, Box<dyn Move>)> = Vec::new();
        for m in game.legal_moves() {
            if m.move_type() == MoveType::EndTurn {
                end_turn = Some(m);
                continue;
            }
            let score = crate::ai::scoring::score_move(game, m.as_ref());
            if score > f32::NEG_INFINITY {
                if offer_stop && self.stop == Stop::Tail && !spends_stars(game, m.as_ref(), me) {
                    offer_stop = false;
                }
                if !same_move(m.as_ref(), own.as_ref()) {
                    scored.push((score, m));
                }
            }
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut alternatives: Vec<Box<dyn Move>> = scored.into_iter().map(|(_, m)| m).collect();
        if alternatives.len() > 1 {
            alternatives = match self.proposer {
                Proposer::Greedy => alternatives,
                Proposer::Policy => self.by_policy(game, me, alternatives),
                Proposer::Random => match state_to_cpu_features(&game.state, me) {
                    Ok(position) => shuffled(alternatives, position.hash()),
                    Err(_) => alternatives,
                },
            };
        }
        let mut out = vec![own];
        out.extend(
            alternatives
                .into_iter()
                .take(self.candidates.saturating_sub(1)),
        );
        if offer_stop {
            out.extend(end_turn);
        }
        out
    }

    /// Play `first`, let Greedy play both sides until the mover is next to act
    /// `horizon` turns on, record what the judge needs, and undo everything.
    fn rollout(&self, game: &mut Game, first: &dyn Move, me: PlayerId) -> Option<Leaf> {
        let start_turn = game.state.settings.turn;
        let mut undos: Vec<UndoCallback> = vec![game.simulate_generated(first)?];
        let mut steps = 0usize;
        loop {
            if crate::functions::is_game_over(&game.state) || steps >= ROLLOUT_CAP {
                break;
            }
            let state = &game.state.settings;
            if state.current_player_turn_id == me && state.turn >= start_turn + self.horizon {
                break;
            }
            let Some(m) = self.greedy.select_move(game) else {
                break;
            };
            match game.simulate_generated(m.as_ref()) {
                Some(u) => undos.push(u),
                None => break,
            }
            steps += 1;
        }

        let opponent_alive = game
            .state
            .tribes
            .keys()
            .any(|&pid| pid != me && alive(&game.state, pid));
        let leaf = if !alive(&game.state, me) {
            Leaf::Terminal(ELIMINATED)
        } else if !opponent_alive {
            Leaf::Terminal(ELIMINATOR)
        } else {
            match self.judge {
                Judge::Value => state_to_cpu_features(&game.state, me)
                    .map(Leaf::Position)
                    .unwrap_or(Leaf::Terminal(0.0)),
                Judge::Score => {
                    let (my, opp) = crate::ai::reward::score_snapshot(&game.state, me);
                    Leaf::Score((my - opp) as f32)
                }
                Judge::None => Leaf::Score(0.0),
                #[cfg(test)]
                Judge::Bank => Leaf::Score(stars(&game.state, me) as f32),
            }
        };
        while let Some(undo) = undos.pop() {
            undo(&mut game.state);
        }
        Some(leaf)
    }

    pub fn select_move(&mut self, game: &mut Game) -> Option<Box<dyn Move>> {
        self.select_move_with_decomposed_visits(game, 0).0
    }

    /// The policy target of one decision: a softmax at `label_temp` over the values of
    /// the candidates weighed, with every alternative handicapped by `margin`, so that
    /// its mode is the move played and the alternatives the judge rated share the rest.
    fn label(&self, candidates: &[Box<dyn Move>], values: &[f32], best: usize) -> Vec<MoveVisit> {
        let handicapped = |i: usize| values[i] - if i == 0 { 0.0 } else { self.margin };
        let top = handicapped(best);
        let weights: Vec<f32> = (0..values.len())
            .map(|i| {
                if i == best {
                    return 1.0;
                }
                let w = ((handicapped(i) - top) / self.label_temp).exp();
                if self.label_temp > 0.0 && w.is_finite() {
                    w
                } else {
                    0.0
                }
            })
            .collect();
        let total: f32 = weights.iter().sum();
        candidates
            .iter()
            .zip(weights)
            .filter(|(_, w)| *w > 0.0)
            .map(|(m, w)| visit(m.as_ref(), w / total))
            .collect()
    }

    fn choose(&mut self, game: &mut Game, me: PlayerId) -> (Option<Box<dyn Move>>, Vec<MoveVisit>) {
        let (chosen, label, _) = self.choose_with_analysis(game, me, false);
        (chosen, label)
    }

    fn choose_with_analysis(
        &mut self,
        game: &mut Game,
        me: PlayerId,
        capture_analysis: bool,
    ) -> (Option<Box<dyn Move>>, Vec<MoveVisit>, Option<GreedyJudgeAnalysis>) {
        if self.policy_plays {
            return (self.policy_move(game, me), Vec::new(), None);
        }
        let mut candidates = self.candidate_moves(game, me);
        if candidates.len() <= 1 {
            let analysis = if capture_analysis {
                let evals = candidates
                    .iter()
                    .map(|m| GreedyJudgeCandidate {
                        description: m.describe(&game.state),
                        move_type: format!("{:?}", m.move_type()),
                        target: m.target_idx().ok(),
                        value: 0.0,
                        is_best: true,
                        is_greedy: true,
                    })
                    .collect();
                Some(GreedyJudgeAnalysis {
                    margin: self.margin,
                    overrode_greedy: false,
                    evaluations: evals,
                })
            } else {
                None
            };
            return (candidates.pop(), Vec::new(), analysis);
        }

        let mut values = vec![f32::NEG_INFINITY; candidates.len()];
        let mut batch: Vec<RawFeatures> = Vec::new();
        let mut batch_slot: Vec<usize> = Vec::new();
        for (i, m) in candidates.iter().enumerate() {
            match self.rollout(game, m.as_ref(), me) {
                Some(Leaf::Terminal(v)) | Some(Leaf::Score(v)) => values[i] = v,
                Some(Leaf::Position(f)) => {
                    batch.push(f);
                    batch_slot.push(i);
                }
                None => {}
            }
        }
        if !batch.is_empty() {
            for (slot, (v, _, _)) in batch_slot.into_iter().zip(self.evaluator.evaluate(batch)) {
                values[slot] = v;
            }
        }

        // Greedy's own move is candidate 0 and keeps ties.
        let mut best = 0usize;
        for i in 1..values.len() {
            if values[i] > values[best] && values[i] > values[0] + self.margin {
                best = i;
            }
        }
        self.decisions += 1;
        self.weighed += candidates.len() as u64;
        self.overrides += (best != 0) as u64;
        if best != 0 && candidates[best].move_type() == MoveType::EndTurn {
            self.stops += 1;
            self.stops_by[candidates[0].move_type() as usize] += 1;
        }
        let analysis = if capture_analysis {
            let mut evaluations: Vec<GreedyJudgeCandidate> = candidates
                .iter()
                .zip(values.iter())
                .enumerate()
                .map(|(i, (m, &v))| GreedyJudgeCandidate {
                    description: m.describe(&game.state),
                    move_type: format!("{:?}", m.move_type()),
                    target: m.target_idx().ok(),
                    value: if v.is_finite() { v } else { -1.0 },
                    is_best: i == best,
                    is_greedy: i == 0,
                })
                .collect();
            evaluations.sort_by(|a, b| {
                b.is_best
                    .cmp(&a.is_best)
                    .then_with(|| b.value.total_cmp(&a.value))
            });
            Some(GreedyJudgeAnalysis {
                margin: self.margin,
                overrode_greedy: best != 0,
                evaluations,
            })
        } else {
            None
        };
        let label = self.label(&candidates, &values, best);
        (Some(candidates.swap_remove(best)), label, analysis)
    }

    /// Same contract as the search agents: the move to play and its policy target
    /// (`label`), which is empty when Greedy's move had nothing to be weighed against.
    pub fn select_move_with_decomposed_visits(
        &mut self,
        game: &mut Game,
        _move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<MoveVisit>) {
        let me = game.state.settings.current_player_turn_id;
        let (chosen, label) = self.choose(game, me);
        if chosen
            .as_ref()
            .is_some_and(|m| m.move_type() == MoveType::EndTurn)
        {
            self.turns += 1;
            self.banked += stars(&game.state, me) as i64;
        }
        (chosen, label)
    }
}

impl Drop for GreedyJudgeAgent<'_> {
    fn drop(&mut self) {
        if std::env::var("GREEDY_JUDGE_STATS").is_ok() {
            let stops_by: Vec<String> = self
                .stops_by
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(i, n)| format!("{:?}:{n}", MoveType::from(i as i32)))
                .collect();
            eprintln!(
                "GREEDY_JUDGE side={} k={} horizon={} margin={} decisions={} overrides={} weighed={} stops={} stops_by={} turns={} banked={} proposer={:?} second_net={} policy_plays={}",
                self.side,
                self.candidates,
                self.horizon,
                self.margin,
                self.decisions,
                self.overrides,
                self.weighed,
                self.stops,
                stops_by.join(","),
                self.turns,
                self.banked,
                self.proposer,
                self.proposer_net.is_some(),
                self.policy_plays
            );
        }
    }
}

/// The configuration that beat Greedy 182 of 200 (EXP_VALUE_004): what a game
/// someone is playing gets unless `GREEDY_JUDGE_K` / `_MARGIN` say otherwise.
pub const LIVE_CANDIDATES: usize = 16;
pub const LIVE_MARGIN: f32 = 0.05;

fn live_knobs(get: impl Fn(&str) -> Option<String>) -> (usize, f32) {
    (
        knob_from(&get, "GREEDY_JUDGE_K", 0, LIVE_CANDIDATES).max(1),
        knob_from(&get, "GREEDY_JUDGE_MARGIN", 0, LIVE_MARGIN),
    )
}

/// Candidates and margin `live_move` plays with.
pub fn live_settings() -> (usize, f32) {
    live_knobs(|k| std::env::var(k).ok())
}

/// `agent`'s move for the player to act, decided on that player's fog view as
/// the arena does, so the real game is neither seen through nor touched.
fn move_on_fog_view(agent: &mut GreedyJudgeAgent, game: &Game) -> Option<Box<dyn Move>> {
    let me = game.state.settings.current_player_turn_id;
    agent.select_move(&mut game.clone_for_mcts(me))
}

/// One candidate evaluated by `GreedyJudgeAgent` for the web analysis panel.
#[derive(Serialize, Clone, Debug)]
pub struct GreedyJudgeCandidate {
    pub description: String,
    pub move_type: String,
    pub target: Option<usize>,
    pub value: f32,
    pub is_best: bool,
    pub is_greedy: bool,
}

/// Serializable analysis payload for the web UI when `POLYFISH_SERVER_AGENT=greedy-judge`.
#[derive(Serialize, Clone, Debug)]
pub struct GreedyJudgeAnalysis {
    pub margin: f32,
    pub overrode_greedy: bool,
    pub evaluations: Vec<GreedyJudgeCandidate>,
}

/// The bot's move in a game someone is playing against it (the web server).
/// Needs `adversarial_search()` on, like every other use of this agent.
pub fn live_move(game: &Game, evaluator: &Evaluator) -> Option<Box<dyn Move>> {
    let mut agent = GreedyJudgeAgent::new(evaluator);
    (agent.candidates, agent.margin) = live_settings();
    move_on_fog_view(&mut agent, game)
}

/// Same as `live_move`, also returning candidate evaluations for the analysis panel.
pub fn live_move_with_analysis(
    game: &Game,
    evaluator: &Evaluator,
) -> (Option<Box<dyn Move>>, Option<GreedyJudgeAnalysis>) {
    let mut agent = GreedyJudgeAgent::new(evaluator);
    (agent.candidates, agent.margin) = live_settings();
    let me = game.state.settings.current_player_turn_id;
    let mut view = game.clone_for_mcts(me);
    let (chosen, _, analysis) = agent.choose_with_analysis(&mut view, me, true);
    (chosen, analysis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::eval_server::DummyEvalHandle;
    use crate::mapgen::{MapGenSettings, generate};
    use crate::types::{MapSize, MapType, ModeType, TribeType};

    fn fresh_game(seed: i64) -> Game {
        let mut game = Game::new();
        game.state = generate(MapGenSettings {
            size: MapSize::Tiny,
            map_type: MapType::Drylands,
            tribes: vec![TribeType::Imperius, TribeType::Bardur],
            seed,
            symmetric: true,
            ..Default::default()
        });
        game.state.settings.mode = ModeType::Domination;
        game.state.settings.max_turns = 6;
        game.post_load();
        game
    }

    fn fingerprint(game: &Game) -> String {
        let tribes: Vec<(i32, i32, usize, usize)> = game
            .state
            .tribes
            .values()
            .map(|t| (t.score, t.stars, t.units.len(), t.cities.len()))
            .collect();
        format!(
            "{} {} {:?} {} {}",
            game.state.settings.turn,
            game.state.settings.current_player_turn_id,
            tribes,
            state_to_cpu_features(&game.state, 1).unwrap().hash(),
            state_to_cpu_features(&game.state, 2).unwrap().hash(),
        )
    }

    fn agent(evaluator: &Evaluator, margin: f32, judge: Judge) -> GreedyJudgeAgent<'_> {
        GreedyJudgeAgent {
            evaluator,
            greedy: GreedyHeuristicAgent::new(),
            candidates: 4,
            horizon: 1,
            margin,
            judge,
            stop: Stop::Never,
            proposer: Proposer::Greedy,
            proposer_net: None,
            policy_plays: false,
            label_temp: 0.05,
            decisions: 0,
            overrides: 0,
            stops: 0,
            stops_by: [0; MOVE_TYPES],
            turns: 0,
            banked: 0,
            side: 0,
            weighed: 0,
        }
    }

    /// A side's own variable wins, the shared one is the fallback, and side 0 reads only the shared one.
    #[test]
    fn a_sides_knob_overrides_the_shared_one() {
        let vars = |k: &str| match k {
            "GREEDY_JUDGE_HORIZON" => Some("1".to_string()),
            "GREEDY_JUDGE_HORIZON_2" => Some("3".to_string()),
            "GREEDY_JUDGE_K_1" => Some("8".to_string()),
            "GREEDY_JUDGE_MARGIN" => Some("not a number".to_string()),
            _ => None,
        };
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_HORIZON", 0, 9), 1);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_HORIZON", 1, 9), 1);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_HORIZON", 2, 9), 3);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_K", 0, 4usize), 4);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_K", 1, 4usize), 8);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_K", 2, 4usize), 4);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_MARGIN", 1, 0.5f32), 0.5);
    }

    /// A judge that scores every board the same must leave plain Greedy,
    /// whether or not ending the turn is on offer.
    #[test]
    fn a_blind_judge_plays_greedys_game() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let greedy = GreedyHeuristicAgent::new();
        for (stop, proposer) in [
            (Stop::Never, Proposer::Greedy),
            (Stop::Spend, Proposer::Greedy),
            (Stop::Tail, Proposer::Greedy),
            (Stop::Never, Proposer::Policy),
            (Stop::Never, Proposer::Random),
        ] {
            let mut judged = agent(&evaluator, 0.0, Judge::Value);
            judged.stop = stop;
            judged.proposer = proposer;
            let (mut a, mut b) = (fresh_game(41), fresh_game(41));
            let mut moves = 0;
            while !crate::functions::is_game_over(&a.state) && moves < 400 {
                let ma = judged.select_move(&mut a).unwrap();
                let mb = greedy.select_move(&mut b).unwrap();
                assert!(
                    same_move(ma.as_ref(), mb.as_ref()),
                    "{stop:?} {proposer:?} diverged at move {moves}"
                );
                let _ = a.play_generated(ma.as_ref()).unwrap();
                let _ = b.play_generated(mb.as_ref()).unwrap();
                moves += 1;
            }
            assert!(moves > 40, "game ended after {moves} moves");
            assert_eq!(judged.overrides, 0);
            assert!(judged.decisions > 0);
        }
    }

    /// Purchases cost stars and steps do not; measuring must not move the game.
    #[test]
    fn spends_stars_tells_purchases_from_steps() {
        let _switches = crate::game::hold_switches();
        let greedy = GreedyHeuristicAgent::new();
        let mut game = fresh_game(46);
        let (mut bought, mut free) = (0, 0);
        for _ in 0..80 {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let me = game.state.settings.current_player_turn_id;
            let before = fingerprint(&game);
            for m in game.legal_moves() {
                let spends = spends_stars(&mut game, m.as_ref(), me);
                match m.move_type() {
                    MoveType::Research | MoveType::Summon => {
                        assert!(spends, "{:?} cost nothing", m.move_type());
                        bought += 1;
                    }
                    MoveType::Step | MoveType::EndTurn => {
                        assert!(!spends, "{:?} cost stars", m.move_type());
                        free += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(before, fingerprint(&game));
            let m = greedy.select_move(&mut game).unwrap();
            let _ = game.play_generated(m.as_ref()).unwrap();
        }
        assert!(bought > 0 && free > 0, "bought {bought}, free {free}");
    }

    /// `Spend` offers the stop exactly where Greedy's move costs stars; `Tail`
    /// only once nothing Greedy still values is free.
    #[test]
    fn the_stop_is_offered_where_the_mode_says() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let greedy = GreedyHeuristicAgent::new();
        let mut spend = agent(&evaluator, 0.0, Judge::None);
        let mut tail = agent(&evaluator, 0.0, Judge::None);
        spend.stop = Stop::Spend;
        tail.stop = Stop::Tail;
        let offered = |agent: &GreedyJudgeAgent, game: &mut Game, me| {
            let c = agent.candidate_moves(game, me);
            c.len() > 1 && c.last().unwrap().move_type() == MoveType::EndTurn
        };
        let (mut at_tail, mut mid_turn) = (0, 0);
        for seed in 47..52 {
            let mut game = fresh_game(seed);
            for _ in 0..300 {
                if crate::functions::is_game_over(&game.state) {
                    break;
                }
                let me = game.state.settings.current_player_turn_id;
                let before = fingerprint(&game);
                let own = greedy.select_move(&mut game).unwrap();
                let buying = own.move_type() != MoveType::EndTurn
                    && spends_stars(&mut game, own.as_ref(), me);
                let free_left = game.legal_moves().iter().any(|m| {
                    matches!(
                        m.move_type(),
                        MoveType::Step | MoveType::Attack | MoveType::Capture
                    ) && crate::ai::scoring::score_move(&game, m.as_ref()) > f32::NEG_INFINITY
                });
                let on_spend = offered(&spend, &mut game, me);
                let on_tail = offered(&tail, &mut game, me);
                assert_eq!(before, fingerprint(&game));
                assert_eq!(on_spend, buying);
                assert!(!on_tail || (on_spend && !free_left));
                at_tail += on_tail as u32;
                mid_turn += (on_spend && !on_tail) as u32;
                let _ = game.play_generated(own.as_ref()).unwrap();
            }
            if at_tail > 0 && mid_turn > 0 {
                break;
            }
        }
        assert!(
            at_tail > 0 && mid_turn > 0,
            "tail {at_tail}, mid-turn {mid_turn}"
        );
    }

    /// A judge that wants stars in hand can end a turn early only when the stop is on offer.
    #[test]
    fn a_banking_judge_stops_only_when_offered() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let play = |stop: Stop| {
            let mut judged = agent(&evaluator, 0.0, Judge::Bank);
            judged.stop = stop;
            let mut game = fresh_game(48);
            let (mut moves, mut ended, mut held) = (0, 0u64, 0i64);
            while !crate::functions::is_game_over(&game.state) && moves < 600 {
                let me = game.state.settings.current_player_turn_id;
                let m = judged.select_move(&mut game).unwrap();
                if m.move_type() == MoveType::EndTurn {
                    ended += 1;
                    held += stars(&game.state, me) as i64;
                }
                let _ = game.play_generated(m.as_ref()).unwrap();
                if m.move_type() == MoveType::EndTurn
                    && !crate::functions::is_game_over(&game.state)
                {
                    assert_ne!(game.state.settings.current_player_turn_id, me);
                }
                moves += 1;
            }
            assert!(ended > 4, "{stop:?}: {ended} turns");
            assert_eq!((judged.turns, judged.banked), (ended, held));
            assert_eq!(judged.stops, judged.stops_by.iter().sum::<u64>());
            assert_eq!(judged.stops_by[MoveType::EndTurn as usize], 0);
            (judged.stops, held as f64 / ended as f64)
        };
        let (never_stops, never_banked) = play(Stop::Never);
        let (tail_stops, tail_banked) = play(Stop::Tail);
        let (spend_stops, spend_banked) = play(Stop::Spend);
        assert_eq!(never_stops, 0);
        assert!(tail_stops > 0 && spend_stops > 0);
        assert!(
            tail_banked > never_banked && spend_banked > never_banked,
            "banked per turn: never {never_banked}, tail {tail_banked}, spend {spend_banked}"
        );
    }

    /// With no judge and no elimination in reach, nothing separates the candidates.
    #[test]
    fn no_judge_and_no_elimination_is_plain_greedy() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, 0.0, Judge::None);
        let mut game = fresh_game(45);
        let mut moves = 0;
        while !crate::functions::is_game_over(&game.state) && moves < 300 {
            let m = judged.select_move(&mut game).unwrap();
            let _ = game.play_generated(m.as_ref()).unwrap();
            moves += 1;
        }
        assert!(judged.decisions > 0);
        assert_eq!(judged.overrides, 0);
    }

    /// Rollouts are simulate-and-undo; a decision must not move the game.
    #[test]
    fn deciding_leaves_the_game_untouched() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, 0.0, Judge::Score);
        judged.stop = Stop::Spend;
        let mut game = fresh_game(42);
        for _ in 0..25 {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let before = fingerprint(&game);
            let m = judged.select_move(&mut game).unwrap();
            assert_eq!(before, fingerprint(&game));
            let _ = game.play_generated(m.as_ref()).unwrap();
        }
    }

    /// An unreachable margin pins the agent to Greedy whatever the judge says.
    #[test]
    fn an_infinite_margin_never_overrides() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, f32::INFINITY, Judge::Score);
        let greedy = GreedyHeuristicAgent::new();
        let mut game = fresh_game(43);
        for _ in 0..40 {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let want = greedy.select_move(&mut game).unwrap();
            let got = judged.select_move(&mut game).unwrap();
            assert!(same_move(got.as_ref(), want.as_ref()));
            let _ = game.play_generated(got.as_ref()).unwrap();
        }
        assert_eq!(judged.overrides, 0);
    }

    fn fresh_net() -> Arc<PolyZeroNet> {
        let varmap = candle_nn::VarMap::new();
        let vs = candle_nn::VarBuilder::from_varmap(
            &varmap,
            candle_core::DType::F32,
            &candle_core::Device::Cpu,
        );
        Arc::new(PolyZeroNet::new(vs).unwrap())
    }

    fn inline(net: &Arc<PolyZeroNet>) -> Evaluator {
        Evaluator::Inline(InlineEvalHandle::new(net.clone()))
    }

    fn judge_with_opinions() -> Evaluator {
        inline(&fresh_net())
    }

    fn is(m: &dyn Move, v: &MoveVisit) -> bool {
        let w = visit(m, 0.0);
        (w.move_type, w.source_idx, w.target_idx, w.structure_type)
            == (v.move_type, v.source_idx, v.target_idx, v.structure_type)
            && (w.unit_type, w.tech_type, w.ability_type, w.reward_type)
                == (v.unit_type, v.tech_type, v.ability_type, v.reward_type)
    }

    /// The label weighs each candidate by its value, alternatives handicapped by the margin:
    /// checked against hand-computed weights, a failed rollout, and temperature 0.
    #[test]
    fn the_label_weighs_candidates_by_handicapped_value() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, 0.05, Judge::Value);
        let moves: Vec<Box<dyn Move>> = fresh_game(50)
            .legal_moves()
            .into_iter()
            .filter(|m| m.move_type() != MoveType::EndTurn)
            .take(4)
            .collect();
        assert_eq!(moves.len(), 4);
        let weights = |label: &[MoveVisit]| -> Vec<f32> {
            moves
                .iter()
                .map(|m| {
                    label
                        .iter()
                        .find(|v| is(m.as_ref(), v))
                        .map_or(0.0, |v| v.visits)
                })
                .collect()
        };
        let close = |got: &[f32], want: [f32; 4]| {
            let total: f32 = want.iter().sum();
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w / total).abs() < 1e-5,
                    "got {got:?}, want {want:?} / {total}"
                );
            }
        };
        let e = |x: f32| x.exp();

        // An override: candidate 2 clears the margin over Greedy's move; candidate 3's rollout failed.
        let played = judged.label(&moves, &[0.10, 0.13, 0.25, f32::NEG_INFINITY], 2);
        assert_eq!(played.len(), 3);
        close(&weights(&played), [e(-2.0), e(-2.4), 1.0, 0.0]);

        // Greedy's move kept: candidate 1 is valued above it, but by less than the margin.
        let kept = judged.label(&moves, &[0.10, 0.13, 0.02, f32::NEG_INFINITY], 0);
        close(&weights(&kept), [1.0, e(-0.4), e(-2.6), 0.0]);

        judged.label_temp = 0.0;
        let one_hot = judged.label(&moves, &[0.10, 0.13, 0.25, f32::NEG_INFINITY], 2);
        assert_eq!(weights(&one_hot), [0.0, 0.0, 1.0, 0.0]);
    }

    /// Along a game the label is a distribution over the candidates weighed and no candidate
    /// outweighs the move played, whether or not Greedy was overridden; at temperature 0 it
    /// is the move played alone.
    #[test]
    fn the_label_follows_the_move_played() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, 0.0, Judge::Score);
        let mut game = fresh_game(44);
        let (mut labelled, mut shared, mut moves, mut one_hot_overrides) = (0, 0, 0, 0);
        while !crate::functions::is_game_over(&game.state) && moves < 300 {
            let one_hot = moves % 2 == 1;
            judged.label_temp = if one_hot { 0.0 } else { 200.0 };
            let before = fingerprint(&game);
            let overrides = judged.overrides;
            let (played, label) = judged.select_move_with_decomposed_visits(&mut game, 0);
            let played = played.unwrap();
            assert_eq!(before, fingerprint(&game));
            if one_hot && !label.is_empty() {
                assert!(label.len() == 1 && is(played.as_ref(), &label[0]));
                one_hot_overrides += judged.overrides - overrides;
            }
            if !label.is_empty() {
                let total: f32 = label.iter().map(|v| v.visits).sum();
                assert!((total - 1.0).abs() < 1e-4, "label sums to {total}");
                assert!(label.len() <= judged.candidates);
                let top = label.iter().map(|v| v.visits).fold(0.0f32, f32::max);
                let mine = label
                    .iter()
                    .find(|v| is(played.as_ref(), v))
                    .map_or(0.0, |v| v.visits);
                assert!(
                    mine >= top - 1e-6,
                    "the move played weighs {mine}, another {top}"
                );
                labelled += 1;
                shared += (label.len() > 1) as u32;
            }
            let _ = game.play_generated(played.as_ref()).unwrap();
            moves += 1;
        }
        assert!(
            one_hot_overrides > 0 && shared > 0,
            "overrides labelled one-hot {one_hot_overrides}, shared {shared}"
        );
        assert_eq!(labelled as u64, judged.decisions);
    }

    /// Plays a game checking that `by_policy` lists Greedy's move first and then the
    /// alternatives `priors` ranks highest, in its order.
    fn assert_ranked_by(by_policy: &GreedyJudgeAgent, priors: &Evaluator) {
        let greedy = GreedyHeuristicAgent::new();
        let by_score = agent(priors, 0.0, Judge::Value);
        let mut game = fresh_game(51);
        let (mut cut, mut differs) = (0, 0);
        for _ in 0..40 {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let me = game.state.settings.current_player_turn_id;
            let before = fingerprint(&game);
            let own = greedy.select_move(&mut game).unwrap();
            let got = by_policy.candidate_moves(&mut game, me);
            let scored = by_score.candidate_moves(&mut game, me);
            assert!(same_move(got[0].as_ref(), own.as_ref()));
            assert_eq!(got.len(), scored.len());

            let pool: Vec<Box<dyn Move>> = game
                .legal_moves()
                .into_iter()
                .filter(|m| {
                    m.move_type() != MoveType::EndTurn
                        && !same_move(m.as_ref(), own.as_ref())
                        && crate::ai::scoring::score_move(&game, m.as_ref()) > f32::NEG_INFINITY
                })
                .collect();
            if own.move_type() != MoveType::EndTurn && pool.len() > 3 {
                let features = state_to_cpu_features(&game.state, me).unwrap();
                let (_, _, policy) = priors.evaluate(vec![features]).pop().unwrap();
                let size = game.state.settings.size as usize;
                let log_probs = policy_composer::compute_move_log_probs_raw(&policy, &pool, size);
                let mut order: Vec<usize> = (0..pool.len()).collect();
                order.sort_by(|&a, &b| log_probs[b].partial_cmp(&log_probs[a]).unwrap());
                // Compared by prior, not by move: moves the head cannot tell apart tie.
                let prior = |m: &dyn Move| {
                    log_probs[pool.iter().position(|p| same_move(p.as_ref(), m)).unwrap()]
                };
                for (slot, &i) in order.iter().take(3).enumerate() {
                    let got_prior = prior(got[slot + 1].as_ref());
                    assert!(
                        (got_prior - log_probs[i]).abs() < 1e-4,
                        "slot {slot} holds prior {got_prior}, the policy's choice has {}",
                        log_probs[i]
                    );
                }
                cut += 1;
                differs += (1..4).any(|s| !same_move(got[s].as_ref(), scored[s].as_ref())) as u32;
            }
            assert_eq!(before, fingerprint(&game));
            let _ = game.play_generated(own.as_ref()).unwrap();
        }
        assert!(cut > 5 && differs > 0, "cut {cut}, differs {differs}");
    }

    /// With the policy proposing, Greedy's move stays first and the alternatives are the
    /// ones the judge's own policy head ranks highest, in its order.
    #[test]
    fn the_policy_proposer_ranks_the_alternatives() {
        let _switches = crate::game::hold_switches();
        let evaluator = judge_with_opinions();
        let mut by_policy = agent(&evaluator, 0.0, Judge::Value);
        by_policy.proposer = Proposer::Policy;
        assert_ranked_by(&by_policy, &evaluator);
    }

    /// Given a second network, its policy head ranks and the judge's own is not consulted.
    #[test]
    fn a_second_network_can_propose() {
        let _switches = crate::game::hold_switches();
        let (judge, proposer) = (judge_with_opinions(), fresh_net());
        let mut by_policy = agent(&judge, 0.0, Judge::Value);
        by_policy.proposer = Proposer::Policy;
        by_policy.proposer_net = Some(inline(&proposer));
        assert_ranked_by(&by_policy, &inline(&proposer));
    }

    /// `valued_moves` is the legal moves minus EndTurn and minus what Greedy masks, best first.
    #[test]
    fn valued_moves_leave_out_what_greedy_masks() {
        let _switches = crate::game::hold_switches();
        let greedy = GreedyHeuristicAgent::new();
        let mut game = fresh_game(53);
        game.state.settings.max_turns = 16;
        let score = |game: &Game, m: &dyn Move| crate::ai::scoring::score_move(game, m);
        let (mut masked_seen, mut moves) = (0, 0);
        while !crate::functions::is_game_over(&game.state) && moves < 400 {
            let valued = valued_moves(&game);
            let legal = game.legal_moves();
            let others = legal.iter().filter(|m| m.move_type() != MoveType::EndTurn);
            let masked = others
                .clone()
                .filter(|m| score(&game, m.as_ref()) == f32::NEG_INFINITY)
                .count();
            assert_eq!(valued.len() + masked, others.count());
            let scores: Vec<f32> = valued.iter().map(|m| score(&game, m.as_ref())).collect();
            assert!(scores.iter().all(|s| *s > f32::NEG_INFINITY));
            assert!(scores.windows(2).all(|w| w[0] >= w[1]), "not best first");
            assert!(valued.iter().all(|m| m.move_type() != MoveType::EndTurn));
            masked_seen += masked;
            let m = greedy.select_move(&mut game).unwrap();
            let _ = game.play_generated(m.as_ref()).unwrap();
            moves += 1;
        }
        assert!(masked_seen > 0, "no masked move in {moves} positions");
    }

    #[test]
    fn the_proposer_knob_reads_its_names() {
        assert_eq!(proposer_from("", false), Proposer::Greedy);
        assert_eq!(proposer_from("greedy", false), Proposer::Greedy);
        assert_eq!(proposer_from("", true), Proposer::Policy);
        assert_eq!(proposer_from("policy", false), Proposer::Policy);
        assert_eq!(proposer_from("random", false), Proposer::Random);
        assert_eq!(proposer_from("random", true), Proposer::Random);
    }

    #[test]
    #[should_panic(expected = "GREEDY_JUDGE_PROPOSER=randon")]
    fn a_misspelt_proposer_is_fatal() {
        proposer_from("randon", false);
    }

    /// Every item is kept, a seed always gives the same order, and each item is as
    /// likely as any other to land in each of the first places.
    #[test]
    fn the_shuffle_is_a_fair_repeatable_draw() {
        let items: Vec<u32> = (0..12).collect();
        assert_eq!(shuffled(items.clone(), 7), shuffled(items.clone(), 7));
        let mut landed = [[0u32; 12]; 3];
        for seed in 0..12_000u64 {
            let drawn = shuffled(items.clone(), seed);
            let mut sorted = drawn.clone();
            sorted.sort();
            assert_eq!(sorted, items);
            for (place, row) in landed.iter_mut().enumerate() {
                row[drawn[place] as usize] += 1;
            }
        }
        // 1,000 expected in each cell, standard deviation 30.
        for row in landed {
            assert!(row.iter().all(|n| (850..=1150).contains(n)), "{row:?}");
        }
    }

    /// With the random proposer Greedy's move stays first, the alternatives are drawn
    /// from every move Greedy values, and each position gets its own, repeatable draw.
    #[test]
    fn the_random_proposer_draws_from_every_valued_move() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let greedy = GreedyHeuristicAgent::new();
        let by_score = agent(&evaluator, 0.0, Judge::Value);
        let mut at_random = agent(&evaluator, 0.0, Judge::Value);
        at_random.proposer = Proposer::Random;
        let mut game = fresh_game(54);
        game.state.settings.max_turns = 16;
        let (mut cut, mut differs, mut past_the_cut) = (0, 0, 0);
        let (mut repeats, mut same_draw) = (0, 0);
        let mut last_draw: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut moves = 0;
        while !crate::functions::is_game_over(&game.state) && moves < 400 {
            let me = game.state.settings.current_player_turn_id;
            let before = fingerprint(&game);
            let own = greedy.select_move(&mut game).unwrap();
            let got = at_random.candidate_moves(&mut game, me);
            let again = at_random.candidate_moves(&mut game, me);
            let scored = by_score.candidate_moves(&mut game, me);
            assert_eq!(before, fingerprint(&game));
            assert!(same_move(got[0].as_ref(), own.as_ref()));
            assert_eq!(got.len(), scored.len());
            let same = |a: &[Box<dyn Move>], b: &[Box<dyn Move>]| {
                a.iter()
                    .zip(b)
                    .all(|(x, y)| same_move(x.as_ref(), y.as_ref()))
            };
            assert!(same(&got, &again), "one position, two draws");

            // Greedy's order of the alternatives, which is what the draw is made from.
            let pool: Vec<Box<dyn Move>> = valued_moves(&game)
                .into_iter()
                .filter(|m| !same_move(m.as_ref(), own.as_ref()))
                .collect();
            let ranks: Vec<usize> = got[1..]
                .iter()
                .map(|m| pool.iter().position(|p| same_move(p.as_ref(), m.as_ref())))
                .map(|rank| rank.expect("offered a move Greedy does not value"))
                .collect();
            let mut distinct = ranks.clone();
            distinct.sort();
            distinct.dedup();
            assert_eq!(distinct.len(), ranks.len(), "a move was offered twice");
            if pool.len() >= at_random.candidates {
                cut += 1;
                differs += !same(&got, &scored) as u32;
                past_the_cut += ranks.iter().any(|&r| r >= at_random.candidates - 1) as u32;
                if let Some(last) = last_draw.insert(pool.len(), ranks.clone()) {
                    repeats += 1;
                    same_draw += (last == ranks) as u32;
                }
            }
            let _ = game.play_generated(own.as_ref()).unwrap();
            moves += 1;
        }
        assert!(
            cut > 40 && differs * 10 > cut * 8 && past_the_cut * 10 > cut * 6,
            "cut {cut}, differs {differs}, past the cut {past_the_cut}"
        );
        assert!(
            repeats > 20 && same_draw * 4 < repeats,
            "of {repeats} positions with as many moves as an earlier one, {same_draw} repeated its draw"
        );
    }

    /// Playing alone, the policy takes its first choice among the moves Greedy values
    /// and ends the turn exactly where Greedy does.
    #[test]
    fn the_policy_alone_plays_its_first_choice() {
        let _switches = crate::game::hold_switches();
        let net = fresh_net();
        let evaluator = inline(&net);
        let greedy = GreedyHeuristicAgent::new();
        let mut alone = agent(&evaluator, 0.0, Judge::Value);
        alone.policy_plays = true;
        let mut game = fresh_game(52);
        let (mut chose, mut left_greedy, mut ended) = (0, 0, 0);
        for _ in 0..120 {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let me = game.state.settings.current_player_turn_id;
            let before = fingerprint(&game);
            let own = greedy.select_move(&mut game).unwrap();
            let (played, label) = alone.select_move_with_decomposed_visits(&mut game, 0);
            let played = played.unwrap();
            assert_eq!(before, fingerprint(&game));
            assert!(label.is_empty());
            if own.move_type() == MoveType::EndTurn {
                assert_eq!(played.move_type(), MoveType::EndTurn);
                ended += 1;
            } else {
                let pool = valued_moves(&game);
                let features = state_to_cpu_features(&game.state, me).unwrap();
                let (_, _, policy) = evaluator.evaluate(vec![features]).pop().unwrap();
                let size = game.state.settings.size as usize;
                let log_probs = policy_composer::compute_move_log_probs_raw(&policy, &pool, size);
                let best = log_probs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let at = pool
                    .iter()
                    .position(|p| same_move(p.as_ref(), played.as_ref()));
                let at = at.expect("the move played is not one Greedy values");
                assert!(
                    (log_probs[at] - best).abs() < 1e-4,
                    "played prior {}, the best is {best}",
                    log_probs[at]
                );
                chose += (pool.len() > 1) as u32;
                left_greedy += !same_move(played.as_ref(), own.as_ref()) as u32;
            }
            let _ = game.play_generated(played.as_ref()).unwrap();
        }
        assert!(
            chose > 20 && left_greedy > 0 && ended > 2,
            "chose {chose}, left Greedy {left_greedy}, turns ended {ended}"
        );
        assert_eq!(alone.decisions, 0);
    }

    /// The score judge is a real signal, so with no margin it must sometimes disagree with Greedy.
    #[test]
    fn the_score_judge_overrides_sometimes() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, 0.0, Judge::Score);
        let mut game = fresh_game(44);
        let mut moves = 0;
        while !crate::functions::is_game_over(&game.state) && moves < 300 {
            let m = judged.select_move(&mut game).unwrap();
            let _ = game.play_generated(m.as_ref()).unwrap();
            moves += 1;
        }
        assert!(
            judged.overrides > 0,
            "no override in {} decisions",
            judged.decisions
        );
    }

    #[test]
    fn a_live_game_defaults_to_the_measured_bot() {
        assert_eq!(live_knobs(|_| None), (LIVE_CANDIDATES, LIVE_MARGIN));
        let set = |k: &str| match k {
            "GREEDY_JUDGE_K" => Some("8".to_string()),
            "GREEDY_JUDGE_MARGIN" => Some("0.1".to_string()),
            _ => None,
        };
        assert_eq!(live_knobs(set), (8, 0.1));
    }

    /// The live move is the one chosen on the mover's fog view, which is not always
    /// the one full sight would choose, and asking for it leaves the game as it was.
    #[test]
    fn the_live_move_is_decided_on_the_fog_view() {
        let _switches = crate::game::hold_switches();
        crate::game::set_adversarial_search(true);
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut live = agent(&evaluator, 0.0, Judge::Score);
        let mut check = agent(&evaluator, 0.0, Judge::Score);
        let mut game = fresh_game(55);
        game.state.settings.max_turns = 16;
        let (mut moves, mut untouched, mut on_the_view, mut fog_mattered) = (0, 0, 0, 0);
        while !crate::functions::is_game_over(&game.state) && moves < 400 {
            let me = game.state.settings.current_player_turn_id;
            let before = fingerprint(&game);
            let chosen = move_on_fog_view(&mut live, &game).unwrap();
            untouched += (before == fingerprint(&game)) as u32;
            let on_view = check.select_move(&mut game.clone_for_mcts(me)).unwrap();
            on_the_view += same_move(chosen.as_ref(), on_view.as_ref()) as u32;
            let with_full_sight = check.select_move(&mut game.clone()).unwrap();
            fog_mattered += !same_move(chosen.as_ref(), with_full_sight.as_ref()) as u32;
            let _ = game.play_generated(chosen.as_ref()).unwrap();
            moves += 1;
        }
        crate::game::set_adversarial_search(false);
        assert!(moves > 60, "game ended after {moves} moves");
        assert_eq!((untouched, on_the_view), (moves, moves));
        assert!(
            fog_mattered > 0,
            "full sight chose the same move {moves} times"
        );
    }
}
