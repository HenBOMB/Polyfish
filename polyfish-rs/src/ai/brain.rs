use crate::ai::eval_server::Evaluator;
use crate::ai::gumbel_mcts::GumbelMctsAgent;
use crate::ai::mcts_types::MoveVisit;
use crate::ai::mcts_zero::ZeroMctsAgent;
use crate::game::Game;
use crate::moves::{Move, generate_legal_moves};

/// Which search backend `Brain` should use to select moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchBackend {
    Zero,
    Gumbel {
        k: usize,
    },
    /// Network-free heuristic MCTS (`heuristic_mcts.rs`). Used to generate
    /// imitation/bootstrap corpora — the evaluator is never called.
    Heuristic,
    /// Zero-search softmax over `ordering::score_move` — the fastest teacher
    /// for bulk imitation corpora. No evaluator, no tree.
    Greedy,
    StateDiffGreedy,
    /// Uniform-random legal moves. The fixed 0-Elo anchor for `elo.py`.
    Random,
}

impl Default for SearchBackend {
    fn default() -> Self {
        SearchBackend::Zero
    }
}

/// Backend choice as parsed from CLI args (clap needs a unit-ish enum; the
/// Gumbel `k` is supplied separately via `--gumbel-k`).
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchBackendArg {
    Zero,
    Gumbel,
    Heuristic,
    Greedy,
    StateDiffGreedy,
    Random,
}

impl From<SearchBackendArg> for SearchBackend {
    fn from(arg: SearchBackendArg) -> Self {
        match arg {
            SearchBackendArg::Zero => SearchBackend::Zero,
            SearchBackendArg::Gumbel => SearchBackend::Gumbel { k: 16 },
            SearchBackendArg::Heuristic => SearchBackend::Heuristic,
            SearchBackendArg::Greedy => SearchBackend::Greedy,
            SearchBackendArg::StateDiffGreedy => SearchBackend::StateDiffGreedy,
            SearchBackendArg::Random => SearchBackend::Random,
        }
    }
}

// class brain
pub struct Brain<'a> {
    pub evaluator: &'a Evaluator,
    pub max_iterations: usize,
    pub backend: SearchBackend,
    /// Per-game virtual-loss mini-batch size (leaves coalesced per NN call
    /// within a single game's search). `None` keeps each agent's own
    /// default. Cross-game batching (`EvalServer`) supplies GPU efficiency
    /// independently of this, so self-play can shrink it toward sequential
    /// per-game search without losing throughput.
    pub leaf_batch: Option<usize>,
    /// Lazily-built concrete search agent, held across calls so the agent can
    /// keep its MCTS tree between consecutive same-player searches (structure-
    /// only root-shift reuse; see `gumbel_mcts.rs`). Built once on the first
    /// `think_*` call from `backend` / `evaluator` / `max_iterations` /
    /// `leaf_batch`. The borrow is of the underlying `Evaluator` for lifetime
    /// `'a` (a `Copy` shared reference), not of `self`, so storing it here is
    /// not self-referential.
    agent: Option<SearchAgent<'a>>,
    /// Weight for blending the `ordering::score_move` heuristic prior into the
    /// Gumbel backend's root priors. `None` = pure network policy. Ignored by the Zero backend.
    prior_heuristic_weight: Option<f32>,
    /// β on σ(completed-Q) in the Gumbel backend's exported policy targets.
    /// `None` = 1.0 (full paper behavior). Ignored by other backends.
    policy_target_q_weight: Option<f32>,
    /// β_tree on σ(completed-Q) inside the Gumbel search (selection, halving
    /// re-rank, final recommendation). `None` = 1.0. Ignored by other backends.
    tree_q_weight: Option<f32>,
    /// Set by `request_trace`; consumed (and cleared) by the next
    /// `think_decomposed` call, which arms the underlying agent's tracer.
    pending_trace: bool,
    search_seed: Option<u64>,
}

/// Internal enum wrapping whichever concrete agent the configured backend
/// produced. Matched once per `think_decomposed` / `think_with_stats` call.
///
/// Exposed publicly so `arena.rs` can dispatch over backends without
/// duplicating the enum.
pub enum SearchAgent<'a> {
    Zero(ZeroMctsAgent<'a>),
    Gumbel(GumbelMctsAgent<'a>),
    Heuristic(crate::ai::heuristic_mcts::HeuristicMctsAgent),
    Greedy(crate::ai::heuristic_mcts::GreedyHeuristicAgent),
    StateDiffGreedy(crate::ai::heuristic_mcts::StateDiffGreedyAgent),
    Random(crate::ai::heuristic_mcts::RandomAgent),
}

impl<'a> SearchAgent<'a> {
    pub fn with_search_seed(self, seed: u64) -> Self {
        match self {
            Self::Zero(a) => Self::Zero(a.with_search_seed(seed)),
            Self::Gumbel(a) => Self::Gumbel(a.with_search_seed(seed)),
            Self::Heuristic(a) => Self::Heuristic(a.with_search_seed(seed)),
            Self::Greedy(a) => Self::Greedy(a.with_search_seed(seed)),
            Self::Random(a) => Self::Random(a.with_search_seed(seed)),
            Self::StateDiffGreedy(_) => self,
        }
    }

    pub fn select_move(&mut self, game: &mut Game) -> Option<Box<dyn Move>> {
        match self {
            SearchAgent::Zero(a) => a.select_move(game),
            SearchAgent::Gumbel(a) => a.select_move(game),
            SearchAgent::Heuristic(a) => a.select_move(game),
            SearchAgent::Greedy(a) => a.select_move(game),
            SearchAgent::StateDiffGreedy(a) => a.select_move(game),
            SearchAgent::Random(a) => a.select_move(game),
        }
    }

    pub fn select_study_move(
        &mut self,
        game: &mut Game,
        decision: &crate::Decision<'_>,
    ) -> Option<Box<dyn Move>> {
        let live = Some(decision.search_moves());
        match self {
            Self::Zero(a) => a.select_move_at_root(game, live),
            Self::Gumbel(a) => a.select_move_at_root(game, live),
            Self::Heuristic(a) => a.select_visits_at_root(game, usize::MAX, live).0,
            Self::Greedy(a) => a.select_visits_at_root(game, usize::MAX, live).0,
            Self::StateDiffGreedy(a) => a.select_move_at_root(game, live),
            Self::Random(a) => a.select_visits_at_root(game, live).0,
        }
    }

    fn select_move_with_decomposed_visits(
        &mut self,
        game: &mut Game,
        move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<MoveVisit>) {
        match self {
            SearchAgent::Zero(a) => a.select_move_with_decomposed_visits(game, move_count),
            SearchAgent::Gumbel(a) => a.select_move_with_decomposed_visits(game, move_count),
            SearchAgent::Heuristic(a) => a.select_move_with_decomposed_visits(game, move_count),
            SearchAgent::Greedy(a) => a.select_move_with_decomposed_visits(game, move_count),
            SearchAgent::StateDiffGreedy(a) => {
                a.select_move_with_decomposed_visits(game, move_count)
            }
            SearchAgent::Random(a) => a.select_move_with_decomposed_visits(game, move_count),
        }
    }

    fn select_move_with_stats(&mut self, game: &mut Game) -> (Option<Box<dyn Move>>, Vec<f32>) {
        match self {
            SearchAgent::Zero(a) => a.select_move_with_stats(game),
            SearchAgent::Gumbel(a) => a.select_move_with_stats(game),
            // No NN priors to report stats over; the move is all callers need.
            SearchAgent::Heuristic(a) => (a.select_move(game), Vec::new()),
            SearchAgent::Greedy(a) => (a.select_move(game), Vec::new()),
            SearchAgent::StateDiffGreedy(a) => (a.select_move(game), Vec::new()),
            SearchAgent::Random(a) => (a.select_move(game), Vec::new()),
        }
    }

    /// Arm decision-trace capture for the next search. No-op for backends
    /// other than Gumbel (the only one self-play's diagnostics target).
    fn arm_trace(&mut self) {
        if let SearchAgent::Gumbel(a) = self {
            a.arm_trace();
        }
    }

    fn take_trace(&mut self) -> Option<crate::ai::decision_trace::DecisionTrace> {
        match self {
            SearchAgent::Gumbel(a) => a.take_trace(),
            _ => None,
        }
    }

    /// The most recently completed search's root value (see
    /// `GumbelMctsAgent::last_root_value`). `None` for backends other than
    /// Gumbel — they don't produce a TD-compatible bootstrap value.
    fn last_root_value(&self) -> Option<f32> {
        match self {
            SearchAgent::Gumbel(a) => a.last_root_value(),
            _ => None,
        }
    }

    /// Clear the cached root value from the previous search. Useful when
    /// an early return (e.g. forced move) bypasses the search engine but
    /// keeps the agent alive for tree reuse.
    fn clear_last_root_value(&mut self) {
        if let SearchAgent::Gumbel(a) = self {
            a.clear_last_root_value();
        }
    }

    /// KL(visits ‖ prior) of the most recent search (Gumbel only) — see
    /// `GumbelMctsAgent::last_search_kl`.
    fn last_search_kl(&self) -> Option<f32> {
        match self {
            SearchAgent::Gumbel(a) => a.last_search_kl(),
            _ => None,
        }
    }
}

/// Construct the concrete search agent for a backend, borrowing `evaluator`.
pub fn make_search_agent(
    backend: SearchBackend,
    evaluator: &Evaluator,
    iterations: usize,
    leaf_batch: Option<usize>,
    prior_heuristic_weight: Option<f32>,
    policy_target_q_weight: Option<f32>,
    tree_q_weight: Option<f32>,
) -> SearchAgent<'_> {
    match backend {
        SearchBackend::Zero => {
            let mut agent = ZeroMctsAgent::new(evaluator, iterations);
            if let Some(b) = leaf_batch {
                agent.batch_size = b;
            }
            SearchAgent::Zero(agent)
        }
        SearchBackend::Gumbel { k } => {
            let mut agent = GumbelMctsAgent::new(evaluator, iterations, k);
            if let Some(b) = leaf_batch {
                agent.batch_size = b;
            }
            if let Some(w) = prior_heuristic_weight {
                agent.prior_heuristic_weight = w;
            }
            if let Some(b) = policy_target_q_weight {
                agent.policy_target_q_weight = b;
            }
            if let Some(b) = tree_q_weight {
                agent.tree_q_weight = b;
            }
            SearchAgent::Gumbel(agent)
        }
        SearchBackend::Heuristic => SearchAgent::Heuristic(
            crate::ai::heuristic_mcts::HeuristicMctsAgent::new(iterations),
        ),
        SearchBackend::Greedy => {
            SearchAgent::Greedy(crate::ai::heuristic_mcts::GreedyHeuristicAgent::new())
        }
        SearchBackend::StateDiffGreedy => {
            SearchAgent::StateDiffGreedy(crate::ai::heuristic_mcts::StateDiffGreedyAgent)
        }
        SearchBackend::Random => SearchAgent::Random(crate::ai::heuristic_mcts::RandomAgent::new()),
    }
}

impl<'a> Brain<'a> {
    pub fn new(evaluator: &'a Evaluator, max_iterations: usize) -> Self {
        Self {
            evaluator,
            max_iterations,
            backend: SearchBackend::default(),
            leaf_batch: None,
            agent: None,
            prior_heuristic_weight: None,
            policy_target_q_weight: None,
            tree_q_weight: None,
            pending_trace: false,
            search_seed: None,
        }
    }

    pub fn with_backend(
        evaluator: &'a Evaluator,
        max_iterations: usize,
        backend: SearchBackend,
    ) -> Self {
        Self {
            evaluator,
            max_iterations,
            backend,
            leaf_batch: None,
            agent: None,
            prior_heuristic_weight: None,
            policy_target_q_weight: None,
            tree_q_weight: None,
            pending_trace: false,
            search_seed: None,
        }
    }

    /// Pin the agent's stream before its first search, independent of actor scheduling.
    pub fn with_search_seed(mut self, seed: u64) -> Self {
        self.search_seed = Some(seed);
        self
    }

    /// Override the per-game virtual-loss mini-batch size (see `--leaf-batch`
    /// in self_play). Builder-style: chain after `with_backend`.
    pub fn with_leaf_batch(mut self, leaf_batch: usize) -> Self {
        self.leaf_batch = Some(leaf_batch);
        self
    }

    /// Override the prior heuristic weight. Builder style: chain after `with_backend`.
    pub fn with_prior_heuristic_weight(mut self, prior_heuristic_weight: f32) -> Self {
        self.prior_heuristic_weight = Some(prior_heuristic_weight);
        self
    }

    /// Override β on σ(Q) in exported policy targets. Builder style: chain
    /// after `with_backend`.
    pub fn with_policy_target_q_weight(mut self, policy_target_q_weight: f32) -> Self {
        self.policy_target_q_weight = Some(policy_target_q_weight);
        self
    }

    /// Override β_tree on σ(Q) inside the search. Builder style: chain after
    /// `with_backend`.
    pub fn with_tree_q_weight(mut self, tree_q_weight: f32) -> Self {
        self.tree_q_weight = Some(tree_q_weight);
        self
    }

    fn _get_iterations(&self, turn: i32, legal_move_count: usize) -> usize {
        let mut iterations = self.max_iterations;

        if legal_move_count == 1 {
            return 0;
        }

        if legal_move_count < 4 {
            iterations = 10;
        } else if turn < 3 || legal_move_count < 10 {
            iterations = 25;
        } else if turn < 6 || legal_move_count < 20 {
            iterations = 50;
        } else if turn < 10 || legal_move_count < 30 {
            iterations = 80;
        }

        iterations
    }

    /// Build the concrete agent once and reuse it across calls so the agent
    /// can carry its MCTS tree between consecutive same-player searches.
    /// Returns `None` when there is exactly one legal move (no search needed).
    fn think(&mut self, move_count: usize) -> Option<&mut SearchAgent<'a>> {
        if move_count == 1 {
            return None;
        }

        if self.agent.is_none() {
            let agent = make_search_agent(
                self.backend,
                self.evaluator,
                self.max_iterations,
                self.leaf_batch,
                self.prior_heuristic_weight,
                self.policy_target_q_weight,
                self.tree_q_weight,
            );
            self.agent = Some(match self.search_seed {
                Some(seed) => agent.with_search_seed(seed),
                None => agent,
            });
        }
        self.agent.as_mut()
    }

    pub fn think_decomposed(
        &mut self,
        game: &Game,
        move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<MoveVisit>) {
        let moves = generate_legal_moves(&game.state);
        self.think_decomposed_with_root(game, &moves, move_count, false)
    }

    pub fn think_decomposed_from_decision(
        &mut self,
        decision: &crate::Decision<'_>,
        move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<MoveVisit>) {
        self.think_decomposed_with_root(decision.game(), decision.search_moves(), move_count, false)
    }

    pub fn think_study(
        &mut self,
        decision: &crate::Decision<'_>,
        move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<MoveVisit>) {
        self.think_decomposed_with_root(decision.game(), decision.search_moves(), move_count, true)
    }

    fn think_decomposed_with_root(
        &mut self,
        game: &Game,
        moves: &[Box<dyn Move>],
        move_count: usize,
        study: bool,
    ) -> (Option<Box<dyn Move>>, Vec<MoveVisit>) {
        // Read-and-clear before `self.think` below, which mutably borrows
        // `self.agent` for the rest of this call — `self` can't be touched
        // again (e.g. to clear this flag) while that borrow is live.
        let want_trace = self.pending_trace;
        self.pending_trace = false;

        let agent = self.think(moves.len());

        if agent.is_none() {
            if let Some(a) = &mut self.agent {
                a.clear_last_root_value();
            }
            return (
                moves.first().map(|m| dyn_clone::clone_box(m.as_ref())),
                Vec::new(),
            );
        }

        let agent = agent.unwrap();
        if want_trace {
            agent.arm_trace();
        }
        let mut view = game.clone_for_mcts(game.current_player_id());
        if !study {
            return agent.select_move_with_decomposed_visits(&mut view, move_count);
        }
        let live = Some(moves);
        match agent {
            SearchAgent::Zero(a) => a.select_visits_at_root(&mut view, move_count, live),
            SearchAgent::Gumbel(a) => a.select_visits_at_root(&mut view, move_count, live),
            SearchAgent::Heuristic(a) => a.select_visits_at_root(&mut view, move_count, live),
            SearchAgent::Greedy(a) => a.select_visits_at_root(&mut view, move_count, live),
            SearchAgent::StateDiffGreedy(a) => (a.select_move_at_root(&mut view, live), Vec::new()),
            SearchAgent::Random(a) => a.select_visits_at_root(&mut view, live),
        }
    }

    /// Request that the next `think_decomposed` call capture a decision
    /// trace (see decision_trace.rs). Consumed by that call whether or not
    /// it actually finds a trace worth taking.
    pub fn request_trace(&mut self) {
        self.pending_trace = true;
    }

    /// Retrieve the trace captured by the most recent `think_decomposed`
    /// call, if `request_trace` was called beforehand and search actually
    /// reached a final selection.
    pub fn take_trace(&mut self) -> Option<crate::ai::decision_trace::DecisionTrace> {
        self.agent.as_mut().and_then(SearchAgent::take_trace)
    }

    /// The most recent `think_decomposed` call's search-backed root value
    /// (a TD bootstrap target under the reward-aware Gumbel backup), if that
    /// call actually ran a search. `None` for non-Gumbel backends or when no
    /// agent has searched yet.
    pub fn last_root_value(&self) -> Option<f32> {
        self.agent.as_ref().and_then(SearchAgent::last_root_value)
    }

    /// The most recent search's KL(visit dist ‖ prior) — the "is search
    /// adding information beyond the policy" health metric. `None` for
    /// non-Gumbel backends or when no real search ran.
    pub fn last_search_kl(&self) -> Option<f32> {
        self.agent.as_ref().and_then(SearchAgent::last_search_kl)
    }

    pub fn think_with_stats(&mut self, game: &Game) -> (Option<Box<dyn Move>>, Vec<f32>) {
        let moves = generate_legal_moves(&game.state);
        self.think_with_stats_root(game, &moves)
    }

    pub fn think_with_stats_from_decision(
        &mut self,
        decision: &crate::Decision<'_>,
    ) -> (Option<Box<dyn Move>>, Vec<f32>) {
        self.think_with_stats_root(decision.game(), decision.search_moves())
    }

    fn think_with_stats_root(
        &mut self,
        game: &Game,
        moves: &[Box<dyn Move>],
    ) -> (Option<Box<dyn Move>>, Vec<f32>) {
        let want_trace = self.pending_trace;
        self.pending_trace = false;

        let agent = self.think(moves.len());

        if agent.is_none() {
            if let Some(a) = &mut self.agent {
                a.clear_last_root_value();
            }
            return (
                moves.first().map(|m| dyn_clone::clone_box(m.as_ref())),
                Vec::new(),
            );
        }

        let agent = agent.unwrap();
        if want_trace {
            agent.arm_trace();
        }

        let mut mcts_game = game.clone_for_mcts(game.current_player_id());
        agent.select_move_with_stats(&mut mcts_game)
    }
}

/// Floor on the in-tree turn horizon: below two turns the search cannot see
/// past its own EndTurn, so a plan is never worth starting.
pub const MIN_TURNS_AHEAD: i32 = 2;

/// Cap on the in-tree turn horizon. `settings.turn` advances once per full
/// turn order in both search modes, so this counts the *root player's* own
/// turns either way — adversarial search buys the same depth for ~2x the plies.
pub const MAX_TURNS_AHEAD: i32 = 5;

/// Game turns the MCTS tree may look ahead from `current_turn`, never past the
/// game's own end. Monotonically non-increasing in `current_turn`.
pub fn max_turns_ahead(current_turn: i32, max_turns: i32) -> i32 {
    (max_turns - current_turn).clamp(MIN_TURNS_AHEAD, MAX_TURNS_AHEAD)
}

#[cfg(test)]
#[path = "brain_study_tests.rs"]
mod study_tests;
