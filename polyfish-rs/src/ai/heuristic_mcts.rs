use crate::ai::evaluator;
use crate::ai::mcts::{MctsAnalysis, MctsNodeData, MoveEvaluation};
use crate::game::Game;
use crate::moves::{EndTurnMove, Move};
use crate::states::PlayerId;
use crate::types::MoveType;

pub struct HeuristicMctsAgent {
    pub iterations: usize,
    pub exploration_constant: f32,
    /// See `mcts_common::next_search_rng`. This agent is the greedy teacher and
    /// the UI's analysis engine, so its randomness reaches training data.
    rng: std::cell::RefCell<rand::rngs::SmallRng>,
}

struct Node {
    visits: f32,
    value: f32,
    children: Vec<Node>,
    move_to_here: Option<Box<dyn Move>>,
    untried_moves: Option<Vec<Box<dyn Move>>>,
}

impl Node {
    fn new(move_to_here: Option<Box<dyn Move>>, game: &mut Game) -> Self {
        let is_end_turn = move_to_here
            .as_ref()
            .map_or(false, |m| m.move_type() == MoveType::EndTurn);

        let untried = if game.state.settings._game_over || is_end_turn {
            None
        } else {
            let book_moves = crate::ai::book::Book::recommend(game);

            let mut filtered = if !book_moves.is_empty() {
                // If we have book recommendations, strictly follow them
                book_moves
            } else {
                game.legal_moves()
            };

            // Move Ordering: Sort by heuristic score ascending (best moves at the end for .pop())
            filtered.sort_by(|a, b| {
                let score_a = crate::ai::scoring::score_move(game, a.as_ref());
                let score_b = crate::ai::scoring::score_move(game, b.as_ref());
                score_a
                    .partial_cmp(&score_b)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            // Suppress moves with NEG_INFINITY score if other moves exist
            if filtered
                .iter()
                .any(|m| crate::ai::scoring::score_move(game, m.as_ref()) > f32::NEG_INFINITY)
            {
                filtered.retain(|m| {
                    crate::ai::scoring::score_move(game, m.as_ref()) > f32::NEG_INFINITY
                });
            }

            Some(filtered)
        };

        Self {
            visits: 0.0,
            value: 0.0,
            children: Vec::new(),
            move_to_here,
            untried_moves: untried,
        }
    }

    fn uct_select_child(&mut self, c: f32) -> &mut Node {
        let parent_visits = self.visits;
        self.children
            .iter_mut()
            .max_by(|a, b| {
                let a_val = if a.visits > 0.0 {
                    (a.value / a.visits) + c * (parent_visits.ln() / a.visits).sqrt()
                } else {
                    f32::INFINITY
                };
                let b_val = if b.visits > 0.0 {
                    (b.value / b.visits) + c * (parent_visits.ln() / b.visits).sqrt()
                } else {
                    f32::INFINITY
                };
                a_val.partial_cmp(&b_val).unwrap()
            })
            .unwrap()
    }

    fn is_fully_expanded(&self) -> bool {
        match &self.untried_moves {
            Some(v) => v.is_empty(),
            None => true,
        }
    }
}

/// Zero-search heuristic teacher: one movegen + one `score_move` pass per
/// move, policy = softmax over scores. This is the same distribution
/// `blend_heuristic_prior` injects into Gumbel roots, produced ~1000x cheaper
/// than the rollout MCTS — built for bulk imitation-corpus generation.
pub struct GreedyHeuristicAgent {
    rng: std::cell::RefCell<rand::rngs::SmallRng>,
    /// Kinds of move this agent will not play while they score below EndTurn,
    /// the line `scoring.rs` prices moves against. `Hold::NONE`: all are played.
    pub hold: Hold,
}

/// Kinds of move scored below EndTurn that a holding Greedy refuses to play.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hold(u8);

impl Hold {
    pub const NONE: Hold = Hold(0);
    pub const RESEARCH: Hold = Hold(1);
    pub const ATTACK: Hold = Hold(2);
    pub const DESTROY: Hold = Hold(4);
    pub const FOREST: Hold = Hold(8);
    pub const DISBAND: Hold = Hold(16);
    pub const OTHER: Hold = Hold(32);
    pub const ALL: Hold = Hold(63);

    /// Comma-separated `research,attack,destroy,forest,disband,other`, or `all`.
    pub fn parse(kinds: &str) -> Result<Hold, String> {
        let mut hold = Hold::NONE;
        for kind in kinds.split(',').map(str::trim).filter(|k| !k.is_empty()) {
            hold.0 |= match kind {
                "research" => Hold::RESEARCH,
                "attack" => Hold::ATTACK,
                "destroy" => Hold::DESTROY,
                "forest" => Hold::FOREST,
                "disband" => Hold::DISBAND,
                "other" => Hold::OTHER,
                "all" => Hold::ALL,
                _ => return Err(format!("unknown hold kind '{kind}'")),
            }
            .0;
        }
        Ok(hold)
    }

    /// `GREEDY_HOLD_KINDS`, or every kind when it is unset. Panics on a kind it does not know.
    pub fn from_env() -> Hold {
        match std::env::var("GREEDY_HOLD_KINDS") {
            Ok(kinds) => Hold::parse(&kinds).expect("GREEDY_HOLD_KINDS"),
            Err(_) => Hold::ALL,
        }
    }

    /// The kind `m` belongs to.
    pub fn of(m: &dyn Move) -> Hold {
        use crate::types::AbilityType;
        match m.move_type() {
            MoveType::Research => Hold::RESEARCH,
            MoveType::Attack => Hold::ATTACK,
            MoveType::Ability => match m.ability_type() {
                Ok(AbilityType::Destroy) => Hold::DESTROY,
                Ok(
                    AbilityType::ClearForest | AbilityType::GrowForest | AbilityType::BurnForest,
                ) => Hold::FOREST,
                Ok(AbilityType::Disband) => Hold::DISBAND,
                _ => Hold::OTHER,
            },
            _ => Hold::OTHER,
        }
    }

    pub fn refuses(self, m: &dyn Move) -> bool {
        self.0 & Hold::of(m).0 != 0
    }
}

impl Default for GreedyHeuristicAgent {
    fn default() -> Self {
        Self::new()
    }
}

/// Softmax temperature over raw `score_move` values. At 1.0 the 40+-point
/// score bands make the distribution one-hot; 5.0 keeps the best move
/// dominant while preserving the ordering of runners-up (a ~10-point gap ≈
/// 7:1 odds), which is real signal for the policy head to learn.
const GREEDY_SOFTMAX_TEMP: f32 = 5.0;

impl GreedyHeuristicAgent {
    pub fn new() -> Self {
        Self {
            rng: std::cell::RefCell::new(crate::ai::mcts_common::next_search_rng()),
            hold: Hold::NONE,
        }
    }

    pub fn with_hold(mut self, hold: Hold) -> Self {
        self.hold = hold;
        self
    }

    /// Pin this agent's RNG stream, for a test or a replayable experiment.
    pub fn with_search_seed(self, seed: u64) -> Self {
        use rand::SeedableRng;
        *self.rng.borrow_mut() = rand::rngs::SmallRng::seed_from_u64(seed);
        self
    }

    pub fn select_move(&self, game: &mut Game) -> Option<Box<dyn Move>> {
        self.select_move_with_decomposed_visits(game, usize::MAX).0
    }

    /// Same contract as the search agents' training-data API: played move +
    /// per-move weights (softmax probabilities stand in for visit counts —
    /// downstream normalizes to a distribution either way). Samples the
    /// played move from the softmax for early-game diversity, argmax after.
    pub fn select_move_with_decomposed_visits(
        &self,
        game: &mut Game,
        move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<crate::ai::mcts_types::MoveVisit>) {
        use crate::ai::mcts_types::MoveVisit;

        let mut moves = game.legal_moves();
        let can_end = moves.iter().any(|m| m.move_type() == MoveType::EndTurn);
        // Mirror the search backends' root EndTurn suppression (skipped in
        // teacher-corpus mode; see `game::end_turn_retained`).
        let has_other = moves.iter().any(|m| m.move_type() != MoveType::EndTurn);
        if has_other && !crate::game::end_turn_retained() {
            moves.retain(|m| m.move_type() != MoveType::EndTurn);
        }
        if moves.is_empty() {
            return (Some(Box::new(EndTurnMove)), Vec::new());
        }

        // Suppress moves with NEG_INFINITY score if other moves exist
        if moves
            .iter()
            .any(|m| crate::ai::scoring::score_move(game, m.as_ref()) > f32::NEG_INFINITY)
        {
            moves.retain(|m| crate::ai::scoring::score_move(game, m.as_ref()) > f32::NEG_INFINITY);
        } else if !crate::game::end_turn_retained() {
            // All remaining candidate moves are suppressed/worthless (e.g. zero-utility research).
            // End the turn rather than executing junk actions.
            return (Some(Box::new(EndTurnMove)), Vec::new());
        }

        if self.hold != Hold::NONE && can_end && !crate::game::end_turn_retained() {
            let end_turn = crate::ai::scoring::score_move(game, &EndTurnMove);
            moves.retain(|m| {
                crate::ai::scoring::score_move(game, m.as_ref()) >= end_turn
                    || !self.hold.refuses(m.as_ref())
            });
            if moves.is_empty() {
                return (Some(Box::new(EndTurnMove)), Vec::new());
            }
        }

        let scores: Vec<f32> = moves
            .iter()
            .map(|m| crate::ai::scoring::score_move(game, m.as_ref()))
            .collect();
        let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if !max_score.is_finite() {
            return (Some(Box::new(EndTurnMove)), Vec::new());
        }

        let probs: Vec<f32> = {
            let exps: Vec<f32> = scores
                .iter()
                .map(|&s| {
                    if s == f32::NEG_INFINITY {
                        0.0
                    } else {
                        ((s - max_score) / GREEDY_SOFTMAX_TEMP).exp()
                    }
                })
                .collect();
            let sum: f32 = exps.iter().sum();
            if sum > 0.0 && sum.is_finite() {
                exps.iter().map(|e| e / sum).collect()
            } else {
                vec![1.0 / moves.len() as f32; moves.len()]
            }
        };

        let visits: Vec<MoveVisit> = moves
            .iter()
            .zip(&probs)
            .map(|(m, &p)| MoveVisit {
                move_type: m.move_type(),
                visits: p,
                source_idx: m.source_idx().ok(),
                target_idx: m.target_idx().ok(),
                structure_type: m.structure_type().ok(),
                unit_type: m.unit_type().ok(),
                tech_type: m.tech_type().ok(),
                ability_type: m.ability_type().ok(),
                reward_type: m.reward_type().ok(),
            })
            .collect();

        let chosen = if move_count < crate::ai::mcts_zero::ZeroMctsAgent::TEMPERATURE_MOVE_THRESHOLD
            && moves.len() > 1
        {
            use rand::distr::{Distribution, weighted::WeightedIndex};
            WeightedIndex::new(&probs)
                .ok()
                .map(|d| d.sample(&mut *self.rng.borrow_mut()))
        } else {
            None
        };
        let idx = chosen.unwrap_or_else(|| {
            probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0)
        });

        (Some(moves.swap_remove(idx)), visits)
    }
}

/// Uniform-random legal-move agent. Exists as the fixed 0-Elo anchor for the
/// rating ladder (`elo.py`): it never changes, so every rating ever computed
/// against it stays comparable across runs and architectures.
/// Uniform-random play. The ladder's Elo-0 floor, so its stream is worth
/// pinning for a reproducible gauge reading.
pub struct RandomAgent {
    rng: std::cell::RefCell<rand::rngs::SmallRng>,
}

impl Default for RandomAgent {
    fn default() -> Self {
        Self::new()
    }
}

impl RandomAgent {
    pub fn new() -> Self {
        Self {
            rng: std::cell::RefCell::new(crate::ai::mcts_common::next_search_rng()),
        }
    }

    /// Pin this agent's RNG stream, for a test or a replayable experiment.
    pub fn with_search_seed(self, seed: u64) -> Self {
        use rand::SeedableRng;
        *self.rng.borrow_mut() = rand::rngs::SmallRng::seed_from_u64(seed);
        self
    }

    pub fn select_move(&self, game: &mut Game) -> Option<Box<dyn Move>> {
        self.select_move_with_decomposed_visits(game, usize::MAX).0
    }

    /// Mirrors the other backends' root EndTurn suppression so "random" means
    /// random play, not random early turn-ending.
    pub fn select_move_with_decomposed_visits(
        &self,
        game: &mut Game,
        _move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<crate::ai::mcts_types::MoveVisit>) {
        use crate::ai::mcts_types::MoveVisit;
        use rand::Rng;

        let mut moves = game.legal_moves();
        let has_other = moves.iter().any(|m| m.move_type() != MoveType::EndTurn);
        if has_other && !crate::game::end_turn_retained() {
            moves.retain(|m| m.move_type() != MoveType::EndTurn);
        }
        if moves.is_empty() {
            return (Some(Box::new(EndTurnMove)), Vec::new());
        }

        let p = 1.0 / moves.len() as f32;
        let visits: Vec<MoveVisit> = moves
            .iter()
            .map(|m| MoveVisit {
                move_type: m.move_type(),
                visits: p,
                source_idx: m.source_idx().ok(),
                target_idx: m.target_idx().ok(),
                structure_type: m.structure_type().ok(),
                unit_type: m.unit_type().ok(),
                tech_type: m.tech_type().ok(),
                ability_type: m.ability_type().ok(),
                reward_type: m.reward_type().ok(),
            })
            .collect();

        let idx = self.rng.borrow_mut().random_range(0..moves.len());
        (Some(moves.swap_remove(idx)), visits)
    }
}

impl HeuristicMctsAgent {
    pub fn new(iterations: usize) -> Self {
        Self::with_exploration(iterations, 0.6)
    }

    pub fn with_exploration(iterations: usize, exploration_constant: f32) -> Self {
        Self {
            iterations,
            exploration_constant,
            rng: std::cell::RefCell::new(crate::ai::mcts_common::next_search_rng()),
        }
    }

    /// Pin this agent's RNG stream, for a test or a replayable experiment.
    pub fn with_search_seed(self, seed: u64) -> Self {
        use rand::SeedableRng;
        *self.rng.borrow_mut() = rand::rngs::SmallRng::seed_from_u64(seed);
        self
    }

    pub fn select_move(&self, game: &mut Game) -> Option<Box<dyn Move>> {
        let (best_move, _) = self.select_move_with_analysis(game);
        best_move
    }

    /// Build the root (EndTurn filtered out when other moves exist, to
    /// encourage acting before passing) and run the configured number of
    /// search iterations. Returns (root, filtered_end_turn).
    fn run_root_search(&self, game: &mut Game) -> (Node, bool) {
        let player_id = game.state.settings.current_player_turn_id;
        let mut root = Node::new(None, game);

        let mut filtered_end_turn = false;
        if let Some(moves) = &mut root.untried_moves {
            let has_other_moves = moves.iter().any(|m| m.move_type() != MoveType::EndTurn);
            if has_other_moves && !crate::game::end_turn_retained() {
                moves.retain(|m| m.move_type() != MoveType::EndTurn);
                filtered_end_turn = true;
            }
        }

        for _ in 0..self.iterations {
            self.search_iteration(game, &mut root, player_id);
        }
        (root, filtered_end_turn)
    }

    /// Network-free analogue of the NN agents' training-data API: returns the
    /// played move plus root visit counts (the policy target), sampling by
    /// visits for early-game diversity at the same threshold the Zero agent
    /// uses. Lets self_play generate imitation corpora from the heuristic.
    pub fn select_move_with_decomposed_visits(
        &self,
        game: &mut Game,
        move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<crate::ai::mcts_types::MoveVisit>) {
        use crate::ai::mcts_types::MoveVisit;

        let (root, filtered_end_turn) = self.run_root_search(game);

        let visits: Vec<MoveVisit> = root
            .children
            .iter()
            .filter_map(|child| {
                let m = child.move_to_here.as_ref()?;
                Some(MoveVisit {
                    move_type: m.move_type(),
                    visits: child.visits,
                    source_idx: m.source_idx().ok(),
                    target_idx: m.target_idx().ok(),
                    structure_type: m.structure_type().ok(),
                    unit_type: m.unit_type().ok(),
                    tech_type: m.tech_type().ok(),
                    ability_type: m.ability_type().ok(),
                    reward_type: m.reward_type().ok(),
                })
            })
            .collect();

        let sampled_idx = if move_count
            < crate::ai::mcts_zero::ZeroMctsAgent::TEMPERATURE_MOVE_THRESHOLD
            && root.children.len() > 1
        {
            use rand::distr::{Distribution, weighted::WeightedIndex};
            let weights: Vec<f32> = root.children.iter().map(|c| c.visits.max(0.0)).collect();
            // All-zero weights error out; fall through to argmax below.
            WeightedIndex::new(&weights)
                .ok()
                .map(|dist| dist.sample(&mut *self.rng.borrow_mut()))
        } else {
            None
        };

        let best_move = match sampled_idx {
            Some(i) => root
                .children
                .into_iter()
                .nth(i)
                .and_then(|n| n.move_to_here),
            None => root
                .children
                .into_iter()
                .max_by(|a, b| a.visits.partial_cmp(&b.visits).unwrap())
                .and_then(|n| n.move_to_here),
        };

        if best_move.is_none() && filtered_end_turn {
            return (Some(Box::new(EndTurnMove)), visits);
        }
        (best_move, visits)
    }

    pub fn select_move_with_analysis(
        &self,
        game: &mut Game,
    ) -> (Option<Box<dyn Move>>, MctsAnalysis) {
        let (root, filtered_end_turn) = self.run_root_search(game);

        // Analysis extraction
        let mut evaluations: Vec<MoveEvaluation> = root
            .children
            .iter()
            .filter_map(|child| {
                let m = child.move_to_here.as_ref()?;
                let json = m.serialize();

                let src = json
                    .get("src")
                    .and_then(|v| v.as_i64())
                    .map(|v| v as i32)
                    .or_else(|| {
                        json.get("tileIndex")
                            .and_then(|v| v.as_i64())
                            .map(|v| v as i32)
                    })
                    .unwrap_or(-1);

                let target = json
                    .get("target")
                    .and_then(|v| v.as_i64())
                    .map(|v| v as i32)
                    .unwrap_or(src);

                let win_rate = if child.visits > 0.0 {
                    child.value / child.visits
                } else {
                    0.0
                };

                Some(MoveEvaluation {
                    src,
                    target,
                    visits: child.visits,
                    win_rate,
                    move_type: m.move_type(),
                    description: m.describe(&game.state),
                })
            })
            .collect();

        evaluations.sort_by(|a, b| b.visits.partial_cmp(&a.visits).unwrap());

        // Extract principal variation (best line) by following most-visited children
        let mut pv = Vec::new();
        let mut current = &root;
        for _ in 0..10 {
            if current.children.is_empty() {
                break;
            }
            let best_child = current
                .children
                .iter()
                .max_by(|a, b| a.visits.partial_cmp(&b.visits).unwrap());
            match best_child {
                Some(child) if child.visits > 0.0 => {
                    if let Some(m) = &child.move_to_here {
                        pv.push(m.describe(&game.state));
                    }
                    current = child;
                }
                _ => break,
            }
        }

        let analysis = MctsAnalysis {
            evaluations,
            total_iterations: self.iterations,
            principal_variation: pv,
            tree: Some(Self::build_tree_data(&root, &game.state, 0)),
        };

        let mut best_move = root
            .children
            .into_iter()
            .max_by(|a, b| a.visits.partial_cmp(&b.visits).unwrap())
            .and_then(|n| n.move_to_here);

        if best_move.is_none() && filtered_end_turn {
            best_move = Some(Box::new(EndTurnMove));
        }

        (best_move, analysis)
    }

    fn search_iteration(&self, game: &mut Game, node: &mut Node, pov: PlayerId) -> f32 {
        // 1. Selection
        if node.is_fully_expanded() && !node.children.is_empty() {
            let child = node.uct_select_child(self.exploration_constant);
            if let Some(m) = &child.move_to_here {
                if let Some(undo) = game.simulate_generated(m.as_ref()) {
                    let val = self.search_iteration(game, child, pov);
                    undo(&mut game.state);

                    // Update stats
                    node.visits += 1.0;
                    node.value += val;
                    return val;
                }
            }
        }

        // 2. Expansion
        if let Some(untried) = &mut node.untried_moves {
            if !untried.is_empty() {
                let m = untried.pop().unwrap();
                if let Some(undo) = game.simulate_generated(m.as_ref()) {
                    let mut child = Node::new(Some(m), game);
                    let val = self.simulate_to_turn_end(game, pov);
                    undo(&mut game.state);

                    child.visits = 1.0;
                    child.value = val;
                    node.children.push(child);

                    node.visits += 1.0;
                    node.value += val;
                    return val;
                }
            }
        }

        // Terminal or Stalled
        let val = self.simulate_to_turn_end(game, pov);
        node.visits += 1.0;
        node.value += val;
        val
    }

    /// Greedy rollout to the end of the current turn, then evaluate.
    /// Instead of evaluating mid-turn states (which punishes the start of
    /// multi-step plans), we greedily pick the best-scored move until the
    /// turn changes or EndTurn is played, then evaluate at the turn boundary.
    fn simulate_to_turn_end(&self, game: &mut Game, pov: PlayerId) -> f32 {
        let start_turn = game.state.settings.turn;
        let current_player = game.state.settings.current_player_turn_id;
        let mut undos: Vec<crate::actions::UndoCallback> = Vec::new();
        let max_rollout = 30; // Safety cap to prevent infinite loops

        for _ in 0..max_rollout {
            // Stop if turn changed (EndTurn was played) or game over
            if game.state.settings.turn != start_turn
                || game.state.settings.current_player_turn_id != current_player
                || game.state.settings._game_over
            {
                break;
            }

            let mut moves = game.legal_moves();
            if moves.is_empty() {
                break;
            }

            // If EndTurn is the only move, play it and stop
            if moves.len() == 1 && moves[0].move_type() == crate::types::MoveType::EndTurn {
                if let Some(undo) = game.simulate_generated(moves.remove(0).as_ref()) {
                    undos.push(undo);
                }
                break;
            }

            // Remove EndTurn from candidates (we want to play all useful moves first)
            moves.retain(|m| m.move_type() != crate::types::MoveType::EndTurn);
            if moves.is_empty() {
                break;
            }

            // Suppress moves with NEG_INFINITY score if other moves exist
            if moves
                .iter()
                .any(|m| crate::ai::scoring::score_move(game, m.as_ref()) > f32::NEG_INFINITY)
            {
                moves.retain(|m| {
                    crate::ai::scoring::score_move(game, m.as_ref()) > f32::NEG_INFINITY
                });
            } else {
                // All remaining candidate moves are worthless; end the turn rollout
                break;
            }

            // Pick the highest-scored move greedily
            let best_idx = moves
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    let sa = crate::ai::scoring::score_move(game, a.as_ref());
                    let sb = crate::ai::scoring::score_move(game, b.as_ref());
                    sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
                .unwrap_or(0);

            let best_move = moves.swap_remove(best_idx);
            if let Some(undo) = game.simulate_generated(best_move.as_ref()) {
                undos.push(undo);
            } else {
                break; // Move failed, stop rollout
            }
        }

        // Evaluate at turn boundary
        let score = evaluator::evaluate_state(&game.state, pov);

        // Undo all rollout moves
        while let Some(undo) = undos.pop() {
            undo(&mut game.state);
        }

        // Score is already clamped -1.0 to 1.0 in evaluate_state.
        // Map linearly to 0.0 - 1.0 for MCTS value
        (score + 1.0) / 2.0
    }

    fn build_tree_data(
        node: &Node,
        state: &crate::states::GameState,
        depth: usize,
    ) -> MctsNodeData {
        let description = if let Some(m) = &node.move_to_here {
            m.describe(state)
        } else {
            "Root".to_string()
        };

        // Recursively build children, limiting depth to avoid huge JSONs
        let mut children: Vec<MctsNodeData> = if depth < 8 {
            node.children
                .iter()
                .map(|child| Self::build_tree_data(child, state, depth + 1))
                .collect()
        } else {
            Vec::new()
        };

        // Sort by visits (descending) and take top 5 to keep it readable
        children.sort_by(|a, b| {
            b.visits
                .partial_cmp(&a.visits)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if children.len() > 5 {
            children.truncate(5);
        }

        MctsNodeData {
            visits: node.visits,
            value: node.value,
            move_description: description,
            children,
        }
    }
}

pub struct StateDiffGreedyAgent;

impl StateDiffGreedyAgent {
    pub fn select_move(&self, game: &mut Game) -> Option<Box<dyn Move>> {
        let mut moves = game.legal_moves();
        if moves.is_empty() {
            return Some(Box::new(crate::moves::EndTurnMove));
        }

        let has_other = moves
            .iter()
            .any(|m| m.move_type() != crate::types::MoveType::EndTurn);
        if has_other && !crate::game::end_turn_retained() {
            moves.retain(|m| m.move_type() != crate::types::MoveType::EndTurn);
        }

        let pid = game.state.settings.current_player_turn_id;
        let mut best_move = None;
        let mut best_score = f32::NEG_INFINITY;

        for m in moves.into_iter() {
            // Execute directly on state — no enemy turns, no history, no FOW.
            // This is O(1) overhead vs simulate_move/play_move which both run
            // through the full game loop (including enemy turn cycling).
            if let Ok(result) = m.execute(&mut game.state, crate::moves::MoveExecution::INTERNAL) {
                let score = crate::ai::evaluator::player::evaluate_player(&game.state, pid);
                (result.undo)(&mut game.state);

                if score > best_score {
                    best_score = score;
                    best_move = Some(m);
                }
            }
        }

        best_move.or_else(|| Some(Box::new(crate::moves::EndTurnMove)))
    }

    pub fn select_move_with_decomposed_visits(
        &self,
        game: &mut Game,
        _move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<crate::ai::mcts_types::MoveVisit>) {
        (self.select_move(game), Vec::new())
    }
}

#[cfg(test)]
mod teacher_end_turn_tests {
    use super::*;
    use crate::mapgen::{MapGenSettings, generate};
    use crate::types::{MapSize, TribeType};

    fn fresh_game() -> Game {
        let settings = MapGenSettings {
            size: MapSize::Tiny,
            tribes: vec![TribeType::Imperius, TribeType::Bardur],
            seed: 12345,
            ..Default::default()
        };
        let mut game = Game::new();
        game.state = generate(settings);
        game.post_load();
        game
    }

    /// One test, not two: the teacher flags are process-global, so a second
    /// test would race this one on the same atomics under the parallel runner.
    /// Covers both modes plus restoration.
    #[test]
    fn teacher_end_turn_flag_controls_candidate_set() {
        let _switches = crate::game::hold_switches();
        // Legacy: strip EndTurn whenever another move exists.
        crate::game::set_teacher_keep_end_turn(false);
        let mut game_a = fresh_game();
        let agent_a = GreedyHeuristicAgent::new();
        let (mv_a, visits_a) = agent_a.select_move_with_decomposed_visits(&mut game_a, 0);
        assert!(mv_a.is_some());
        assert!(
            visits_a.iter().all(|v| v.move_type != MoveType::EndTurn),
            "legacy mode must not export EndTurn as a teacher candidate"
        );

        // Teacher-corpus mode: EndTurn retained and carrying target mass.
        // Requires adversarial search (see `game::end_turn_retained`).
        crate::game::set_adversarial_search(true);
        crate::game::set_teacher_keep_end_turn(true);
        let mut game_b = fresh_game();
        let agent_b = GreedyHeuristicAgent::new();
        let (mv_b, visits_b) = agent_b.select_move_with_decomposed_visits(&mut game_b, 0);
        assert!(mv_b.is_some());
        let et = visits_b
            .iter()
            .find(|v| v.move_type == MoveType::EndTurn)
            .expect("EndTurn must be a candidate in teacher mode");
        // `score_move` scores EndTurn at 0.0; other moves score higher, so it
        // gets real (non-zero) softmax mass without dominating.
        assert!(et.visits > 0.0, "EndTurn must carry non-zero target weight");

        // Restore process-global state for any later test.
        crate::game::set_teacher_keep_end_turn(false);
        crate::game::set_adversarial_search(false);
    }
}

#[cfg(test)]
mod hold_tests {
    use super::*;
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
        game.post_load();
        game
    }

    fn score(game: &Game, m: &dyn Move) -> f32 {
        crate::ai::scoring::score_move(game, m)
    }

    /// Moves played below EndTurn's score, and turns ended with such a move still legal.
    fn play(agent: &GreedyHeuristicAgent, seed: i64, moves: usize) -> (usize, usize) {
        let (below, held) = play_by_kind(agent, seed, moves);
        (below.len(), held)
    }

    /// The same, with the kind of each move played below EndTurn's score.
    fn play_by_kind(agent: &GreedyHeuristicAgent, seed: i64, moves: usize) -> (Vec<Hold>, usize) {
        let mut game = fresh_game(seed);
        let (mut below, mut held) = (Vec::new(), 0);
        for _ in 0..moves {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let m = agent.select_move(&mut game).unwrap();
            if m.move_type() == MoveType::EndTurn {
                held += game.legal_moves().iter().any(|o| {
                    o.move_type() != MoveType::EndTurn
                        && score(&game, o.as_ref()) > f32::NEG_INFINITY
                }) as usize;
            } else if score(&game, m.as_ref()) < 0.0 {
                below.push(Hold::of(m.as_ref()));
            }
            let _ = game.play_generated(m.as_ref()).unwrap();
        }
        (below, held)
    }

    #[test]
    fn hold_kinds_parse() {
        assert_eq!(Hold::parse("").unwrap(), Hold::NONE);
        assert_eq!(Hold::parse("all").unwrap(), Hold::ALL);
        assert_eq!(
            Hold::parse("research,attack,destroy,forest,disband,other").unwrap(),
            Hold::ALL
        );
        assert_eq!(Hold::parse(" destroy , forest ").unwrap().0, 12);
        assert!(Hold::parse("destory").is_err());
    }

    /// Refusing one kind removes exactly that kind from the moves played below EndTurn.
    #[test]
    fn hold_refuses_only_the_kinds_named() {
        let _switches = crate::game::hold_switches();
        for m in fresh_game(60).legal_moves() {
            let want = match m.move_type() {
                MoveType::Research => Hold::RESEARCH,
                MoveType::Step | MoveType::Summon | MoveType::EndTurn => Hold::OTHER,
                _ => continue,
            };
            assert_eq!(Hold::of(m.as_ref()), want, "{:?}", m.move_type());
        }
        let (plain, _) = play_by_kind(&GreedyHeuristicAgent::new(), 60, 900);
        let mut kinds: Vec<Hold> = Vec::new();
        for k in plain {
            if !kinds.contains(&k) {
                kinds.push(k);
            }
        }
        assert!(kinds.len() >= 2, "plain Greedy played only {kinds:?} below EndTurn");
        for &refused in &kinds {
            let agent = GreedyHeuristicAgent::new().with_hold(refused);
            let (below, _) = play_by_kind(&agent, 60, 900);
            assert!(!below.contains(&refused), "{refused:?} was still played");
            assert!(!below.is_empty(), "refusing {refused:?} stopped every kind");
        }
    }

    /// Plain Greedy plays moves its own scoring puts below EndTurn; with `hold` it never does.
    #[test]
    fn hold_never_plays_below_end_turn() {
        let _switches = crate::game::hold_switches();
        let (mut plain_below, mut hold_held) = (0, 0);
        for seed in 60..62 {
            let (below, held) = play(&GreedyHeuristicAgent::new(), seed, 700);
            assert_eq!(held, 0, "plain Greedy ended a turn early at seed {seed}");
            plain_below += below;
            let (below, held) = play(&GreedyHeuristicAgent::new().with_hold(Hold::ALL), seed, 700);
            assert_eq!(below, 0, "hold played a move below EndTurn at seed {seed}");
            hold_held += held;
        }
        assert!(plain_below > 0, "plain Greedy never went below EndTurn");
        assert!(hold_held > 0, "hold never had a turn to end early");
    }

    /// The two agents are the same player until plain Greedy's first move below EndTurn.
    #[test]
    fn hold_is_greedy_until_the_first_move_below_end_turn() {
        let _switches = crate::game::hold_switches();
        let plain = GreedyHeuristicAgent::new();
        let hold = GreedyHeuristicAgent::new().with_hold(Hold::ALL);
        let mut game = fresh_game(61);
        for step in 0..1500 {
            assert!(
                !crate::functions::is_game_over(&game.state),
                "no move below EndTurn in {step} moves"
            );
            let a = plain.select_move(&mut game).unwrap();
            let b = hold.select_move(&mut game).unwrap();
            if a.move_type() != MoveType::EndTurn && score(&game, a.as_ref()) < 0.0 {
                assert_eq!(b.move_type(), MoveType::EndTurn, "step {step}");
                return;
            }
            assert_eq!(a.serialize(), b.serialize(), "diverged at step {step}");
            let _ = game.play_generated(a.as_ref()).unwrap();
        }
        panic!("no move below EndTurn in 1500 moves");
    }
}
