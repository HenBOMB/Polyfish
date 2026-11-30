//! EXP_ELO_033: adversarial turn-level MCTS over macro directives (Stage 2 of
//! the macro-search redesign). Nodes are turn boundaries, edges are
//! `MacroGoal` directives executed by the deterministic executor, and — the
//! upgrade over the Stage-1 lookahead — the OPPONENT's turns are searched
//! adversarially instead of ghost-scripted. Two-player only; negamax backup
//! over the antisymmetric heuristic `evaluate_state`.

use crate::ai::macro_agent::{
    CandidateClass, MacroLeaf, MacroParams, enumerate_candidates, enumerate_candidates_with_belief,
};
use crate::ai::macro_exec::{self, TurnCounters};
use crate::ai::oracle_macro::{
    LaneState, MacroGoal, OrderKind, Stance, StanceCommit, commit_macro_goal, compute_macro_goal,
};
use crate::ai::search::mcts_common::VIRTUAL_LOSS;
use crate::game::Game;
use crate::moves::Move;
use crate::states::{GameState, PlayerId};
use super::macro_belief;

/// Single-game deep inspection (not a standing feature, not sampled): when
/// `POLYFISH_PLY_TRACE=<path>` is set, `MacroMctsAgent::select_move` appends
/// one JSONL row per REAL ply decision — the turn's committed goal, every
/// legal candidate move `rank_view` scored (already-computed, no extra
/// search cost), and which one was actually chosen. Unlike the training
/// harvest probes elsewhere in this file, this fires once per real ply only
/// (not once per internal rollout `expand()` call), so a whole game is a few
/// hundred rows — no sampling needed, no write-storm risk.
fn ply_trace_path() -> Option<&'static str> {
    static PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PATH.get_or_init(|| std::env::var("POLYFISH_PLY_TRACE").ok())
        .as_deref()
}

/// EXP_ELO_119: `POLYFISH_DEBUG_TURN_GOAL=1` eprintln's the REAL committed
/// `MacroGoal` for every real-turn commit. The only faithful way to learn
/// what a turn's goal actually was -- a standalone probe's own
/// `commit_macro_goal` reconstruction does not reliably match (misses the
/// EXP_ELO_038 `recent_goals` continuation candidates and any belief-driven
/// ballot entries). Cached env read, no-op cost when unset.
fn turn_goal_debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("POLYFISH_DEBUG_TURN_GOAL").is_ok())
}

/// EXP_ELO_165 diagnostic: one line per decision where a net-synthesized
/// candidate was offered, reporting whether it won. Env-gated, same
/// pattern as `turn_goal_debug`, no-op when unset -- grep the count from
/// stderr rather than adding new cross-game aggregation plumbing.
fn net_candidate_debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("POLYFISH_DEBUG_NET_CANDIDATE").is_ok())
}

/// Value-head-calibration diagnostic (Sep 7 2026): `POLYFISH_MACRO_ROOT_OWN_VALUE=1`
/// enables one extra forward pass per real ply to populate
/// `MacroMctsAgent::last_root_own_value` -- the RAW, pre-search value-head
/// output, which `--dump-value-calib`'s `raw_value` field has always silently
/// fallen back away from under this backend (see `SearchAgent::
/// last_root_own_value`'s Gumbel-only match arm). Off by default: zero cost,
/// byte-identical production behavior when unset.
fn macro_root_own_value_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("POLYFISH_MACRO_ROOT_OWN_VALUE").as_deref() == Ok("1"))
}

fn dump_ply_decision(
    path: &str,
    turn: i32,
    player: PlayerId,
    goal: &MacroGoal,
    candidates: Vec<serde_json::Value>,
    unit_goals: Vec<serde_json::Value>,
    chosen: &dyn Move,
    micro_trace: &[crate::ai::search::micro_mcts::MicroChildTrace],
) {
    let row = serde_json::json!({
        "turn": turn,
        "player": player,
        "goal": {
            "stance": format!("{:?}", goal.stance),
            "orders": goal.orders.iter()
                .map(|(kind, t)| serde_json::json!([format!("{kind:?}"), t]))
                .collect::<Vec<_>>(),
        },
        "candidates": candidates,
        // Per-unit-goal design (Aug 2026): what each unit is trying to do
        // right now, as a queryable fact -- the actual deliverable this
        // whole design exists for.
        "unit_goals": unit_goals,
        "chosen": {
            "move_type": format!("{:?}", chosen.move_type()),
            "move": chosen.serialize(),
        },
        // Debug traceability (Sep 7 2026): micro-mcts's own root-seed prior
        // vs. post-search visits/Q per candidate it considered -- empty when
        // micro-mcts didn't run. `candidates` above is `rank_view`'s scores
        // BEFORE micro touches them; this is what micro did with them.
        "micro": micro_trace.iter().map(|c| serde_json::json!({
            "move": c.mv,
            "prior": c.prior,
            "visits": c.visits,
            "q": c.q,
        })).collect::<Vec<_>>(),
    });
    if let Ok(s) = serde_json::to_string(&row) {
        use std::io::Write;
        if let Ok(mut fh) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(fh, "{s}");
        }
    }
}

/// Single-search deep inspection (not a standing feature): when
/// `POLYFISH_MACRO_ROLLOUT_TRACE=<path>` is set, `MacroMctsSearch::expand`
/// appends one JSONL row per simulated node it creates — `parent` plus the
/// turn/mover/directive that produced it, and the ROOT PLAYER's own city
/// ownership at that simulated point. Built to answer a concrete question
/// the aggregate root_q/visits can't: walking down one specific root
/// candidate's simulated rollout, does the adversarial opponent ever
/// actually take one of the root player's cities, or does the simulated
/// future never reproduce the danger a real opponent found? `parent` alone
/// is enough to reconstruct any node's full ancestry (and therefore which
/// root edge it descends from) by walking the chain back to node 0 in
/// post-processing — no need to track that redundantly here.
pub(crate) fn macro_rollout_trace_path() -> Option<&'static str> {
    static PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PATH.get_or_init(|| std::env::var("POLYFISH_MACRO_ROLLOUT_TRACE").ok())
        .as_deref()
}

pub(crate) fn dump_rollout_node(
    path: &str,
    node_idx: usize,
    parent: usize,
    turn: i32,
    mover: PlayerId,
    goal: &MacroGoal,
    pov: PlayerId,
    state: &crate::states::GameState,
) {
    let pov_cities: Vec<i32> = state
        .tribes
        .get(&pov)
        .map(|t| t.cities.iter().map(|c| c.idx).collect())
        .unwrap_or_default();
    let row = serde_json::json!({
        "node_idx": node_idx,
        "parent": parent,
        "turn": turn,
        "mover": mover,
        "directive": {
            "stance": format!("{:?}", goal.stance),
            "orders": goal.orders.iter()
                .map(|(kind, t)| serde_json::json!([format!("{kind:?}"), t]))
                .collect::<Vec<_>>(),
        },
        "pov_cities": pov_cities,
    });
    if let Ok(s) = serde_json::to_string(&row) {
        use std::io::Write;
        if let Ok(mut fh) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(fh, "{s}");
        }
    }
}

/// Micro-mcts Phase 0 (throughput/cache-hit probe, not a standing feature):
/// how many extra synthetic single-leaf `eval_server` requests this process
/// has issued, and how many of the probe's own hypothetical continuations
/// failed to simulate. Always-on atomics, mirroring `RANK_PLIES_CALLS`
/// (macro_exec.rs) -- zero cost when the probe's env var is unset, since
/// `run_micro_probe` returns before either is touched.
pub static MICRO_PROBE_EVALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MICRO_PROBE_SIM_FAILURES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn micro_probe_sims() -> Option<usize> {
    static SIMS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *SIMS.get_or_init(|| {
        std::env::var("POLYFISH_MICRO_PROBE_SIMS")
            .ok()
            .and_then(|s| s.parse().ok())
    })
}

fn micro_probe_depth() -> usize {
    static DEPTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| {
        std::env::var("POLYFISH_MICRO_PROBE_DEPTH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1)
    })
}

/// Micro-mcts Phase 0: measure the throughput/cache-hit cost of network-leaf
/// evals a bounded within-turn search would generate, BEFORE building any
/// real search tree. When `POLYFISH_MICRO_PROBE_SIMS=<n>` is set, issues `n`
/// extra synthetic `eval_server` calls per REAL ply against up-to-`depth`-ply
/// hypothetical continuations of the already-committed turn.
///
/// Real-trajectory-only and strictly read-only w.r.t. everything but its own
/// disposable clone: never mutates `ranked`, `view`, `game`, or any of the
/// agent's persistent state, and never changes which move is actually
/// played. Composed `simulate_move`/undo across a turn is NOT safe (see
/// `cross_end_turn`'s documented panic, gumbel_mcts/rounds.rs) -- this walks
/// forward on a disposable clone instead and never calls undo, the same
/// idiom `MacroMctsSearch::expand` already uses for rollout nodes.
#[allow(clippy::too_many_arguments)]
fn run_micro_probe(
    evaluator: &crate::ai::eval_server::Evaluator,
    view: &Game,
    pov: PlayerId,
    goal: &MacroGoal,
    lane_state: &LaneState,
    counters: TurnCounters,
    lambda: f32,
    unit_goals: &crate::ai::search::unit_goals::UnitGoalStore,
    eco_plan: Option<&crate::ai::eco_plan_commit::EcoPlanCommit>,
    ranked: &[(f32, Box<dyn Move>)],
) {
    let Some(sims) = micro_probe_sims() else {
        return;
    };
    let top_n = ranked.len().min(4);
    if top_n < 2 || matches!(ranked[0].1.move_type(), crate::types::MoveType::EndTurn) {
        return;
    }
    let depth = micro_probe_depth().max(1);
    for i in 0..sims {
        // Vary (idx, walk_depth) jointly, not idx alone -- else most sims
        // converge on identical leaves via deterministic continuation,
        // self-inflating the eval cache's hit rate instead of measuring it.
        let idx = i % top_n;
        let walk_depth = 1 + (i / top_n) % depth;
        let forced = ranked[idx].1.as_ref();
        if matches!(forced.move_type(), crate::types::MoveType::EndTurn) {
            continue;
        }
        let mut probe_game = view.clone();
        if probe_game.simulate_generated(forced).is_none() {
            MICRO_PROBE_SIM_FAILURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let mut probe_lane = lane_state.clone();
        let mut probe_counters = counters;
        probe_counters.count(forced);
        let mut ok = true;
        for _ in 1..walk_depth {
            if probe_game.state.settings.current_player_turn_id != pov {
                break;
            }
            // rank_view, not raw rank_plies: byte-for-byte the same per-ply
            // sequence the real decision uses, for free -- EXCEPT when a
            // `PlyRanker` is loaded, in which case `select_move`'s real
            // decision uses `net_root::rank_view_net_or_cpu` instead and
            // this probe no longer mirrors it exactly (diagnostic-only,
            // measures eval-cache hit-rate behavior, not real game quality,
            // so left on the CPU path deliberately rather than updated).
            let mut next = crate::ai::macro_agent::rank_view(
                &mut probe_game,
                pov,
                goal,
                &mut probe_lane,
                &mut probe_counters,
                lambda,
                Some(unit_goals),
                eco_plan,
            );
            if next.is_empty() {
                break;
            }
            let (_, mv) = next.swap_remove(0);
            if matches!(mv.move_type(), crate::types::MoveType::EndTurn) {
                break;
            }
            if probe_game.simulate_generated(mv.as_ref()).is_none() {
                ok = false;
                break;
            }
            probe_counters.count(mv.as_ref());
        }
        if !ok {
            continue;
        }
        if let Ok(feats) = crate::ai::features::state_to_cpu_features_goal(
            &probe_game.state,
            pov,
            None,
            Some(goal),
        ) {
            let _ = evaluator.evaluate(vec![feats]);
            MICRO_PROBE_EVALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // probe_game drops here -- no undo call anywhere in this function.
    }
}

/// UCT exploration on [0,1]-mapped values, dialed to the MEASURED root q01
/// spread between directives (0.01–0.06, smoke probe 2026-08-12): at c=0.6
/// (and even the HeuristicMctsAgent 0.6 precedent) the bonus is 6–30x the
/// signal and visits stay uniform. 0.05 makes a 0.03 q01 gap decisive within
/// ~10 visits while genuine ties still split evenly.
pub(crate) const EXPLORATION: f32 = 0.05;

/// Tree depth cap in game turns from the root — beyond it a node is scored by
/// the leaf evaluator instead of expanded.
pub(crate) const TURN_DEPTH_CAP: i32 = 8;

fn other(p: PlayerId) -> PlayerId {
    if p == 1 { 2 } else { 1 }
}

fn seat(p: PlayerId) -> usize {
    (p != 1) as usize
}

/// Approximate a seat's whole-game purchase counters from the (fogged) state:
/// techs discovered after turn 0 (starting techs — Basic + the tribe tech —
/// are stamped turn 0 by mapgen; ruin grants are counted too, an acceptable
/// over-count). Keeps the tech caps binding for the in-tree opponent instead
/// of letting it out-research reality.
pub fn derive_counters(state: &GameState, player: PlayerId) -> TurnCounters {
    let Some(tribe) = state.tribes.get(&player) else {
        return TurnCounters::default();
    };
    let bought: Vec<_> = tribe
        .tech_vanilla
        .iter()
        .filter(|t| t.discovered && t.discovered_turn > 0)
        .collect();
    let tier3 = bought
        .iter()
        .filter(|t| {
            crate::settings::technology::get_technology_setting(t.tech_type).tier == Some(3)
        })
        .count() as u32;
    TurnCounters {
        techs_bought: bought.len() as u32,
        tier3_bought: tier3,
    }
}

/// Terminal value from `perspective`'s side by score comparison — the same
/// convention the backup expects of `evaluate_state` at that node.
pub(crate) fn terminal_value(state: &GameState, perspective: PlayerId) -> f32 {
    let my = state.tribes.get(&perspective).map(|t| t.score).unwrap_or(0);
    let opp = state
        .tribes
        .iter()
        .filter(|(id, _)| **id != perspective)
        .map(|(_, t)| t.score)
        .max()
        .unwrap_or(0);
    if my > opp {
        1.0
    } else if my < opp {
        -1.0
    } else {
        0.0
    }
}

/// One tree node = one turn boundary. `player` is the acting player BY
/// ALTERNATION from the root (not read from the state — a game that ends
/// mid-edge leaves `current_player_turn_id` unreliable). Every value stored
/// or computed at a node is from `player`'s perspective; the backup negates
/// once per level (negamax).
struct Node {
    game: Game,
    player: PlayerId,
    counters: [TurnCounters; 2],
    lane_states: [LaneState; 2],
    candidates: Vec<MacroGoal>,
    children: Vec<Option<usize>>,
    edge_visits: Vec<f32>,
    edge_values: Vec<f32>,
    /// EXP_ELO_036b: potential-based edge reward w·(φ(s',g)−φ(s,g)) from the
    /// EDGE OWNER's perspective; nonzero only on the root player's edges.
    edge_shape: Vec<f32>,
    visits: f32,
    /// Terminal (game over) or depth-capped leaf value, from `player`'s
    /// perspective; computed once (the executor and evaluator are
    /// deterministic within a process).
    frozen_value: Option<f32>,
    /// The edge that produced this node: who executed the turn, and the
    /// directive they executed. `None` at the root. This is the one piece of
    /// committed-directive truth a leaf can have without searching.
    from: Option<(PlayerId, MacroGoal)>,
    /// Root-only PUCT-style prior over `candidates`, decoded from the macro
    /// policy head's (stance, order) prediction at this node's state and
    /// pre-scaled by `MacroParams::root_prior_w`. Empty for every non-root
    /// node and for the root when the weight is 0.0 (the default) — in both
    /// cases `select_edge` runs the original plain-UCT path unchanged.
    edge_prior: Vec<f32>,
    /// EXP_ELO_125 (piece 4): cached `pi_rollout_value` estimate for an edge
    /// that was frozen (never got a real child `Node` / never called
    /// `execute_turn`) — populated the first time `rollout_nn_w` freezes
    /// that edge, so a re-visit reuses the cached value instead of paying a
    /// fresh eval-server round trip. `None` for every edge with a real
    /// child, and for every edge before it's ever been frozen.
    edge_frozen: Vec<Option<f32>>,
    /// Wave-batching (leaf_batch): per-edge virtual loss charged when a
    /// descent claims this edge as a pending (not yet backed up) leaf
    /// within the current wave, removed by `backup` once the real result
    /// lands. Zero outside an in-flight wave -- always zero at
    /// `leaf_batch == 1`, since a charge is applied and removed within one
    /// descent before the next one starts. `select_edge` reduces to plain
    /// UCT byte-for-byte whenever every entry here is 0.0.
    edge_virtual_loss: Vec<f32>,
    /// Sum of `edge_virtual_loss`, mirroring `visits` for the UCT
    /// exploration term's `ln_n`/`sqrt_n`. Zero whenever `edge_virtual_loss`
    /// is all-zero.
    virtual_visits: f32,
    /// Synthetic, FOW-honest world state for branch-local materialization.
    branch_belief: Option<macro_belief::BranchBelief>,
}

impl Node {
    fn new(
        game: Game,
        player: PlayerId,
        counters: [TurnCounters; 2],
        mut lane_states: [LaneState; 2],
        root_turn: i32,
        k: usize,
        from: Option<(PlayerId, MacroGoal)>,
        leaf_fn: &dyn Fn(&crate::states::GameState, PlayerId, u32) -> f32,
        // EXP_ELO_170/171: what `player` committed to the last time they
        // acted in this tree (two plies back) -- `None` at the root and at
        // every node's first-ever ply, `Some` everywhere `tree_continuation`
        // is on and `player` has an ancestor edge of their own. See
        // `expand_execute`'s doc comment for how this gets derived for free
        // from `Node.from` with zero new persistent state.
        own_last_goal: Option<&MacroGoal>,
        branch_belief: Option<macro_belief::BranchBelief>,
    ) -> Self {
        let frozen_value = if game.state.settings._game_over {
            Some(terminal_value(&game.state, player))
        } else if game.state.settings.turn - root_turn >= TURN_DEPTH_CAP {
            Some(leaf_fn(
                &game.state,
                player,
                counters[seat(player)].tier3_bought,
            ))
        } else {
            None
        };
        let candidates = if frozen_value.is_some() {
            Vec::new()
        } else {
            let base = compute_macro_goal(&game.state, player, counters[seat(player)].tier3_bought);
            // A node IS a turn boundary, so the Tier-1 selector belongs here —
            // for BOTH seats. The executor plies below only observe, so
            // without this the simulated opponent would play laneless for the
            // whole rollout (no lane techs, no preferred-unit pricing) and
            // the tree would evaluate futures the real game never produces.
            let s = seat(player);
            crate::ai::oracle_macro::observe_lane_state(&game.state, player, &mut lane_states[s]);
            crate::ai::oracle_macro::select_lane(&game.state, player, &mut lane_states[s], None);
            let belief = branch_belief.as_ref().and_then(|b| b.candidate_belief_for(player));
            let mut cands: Vec<MacroGoal> = enumerate_candidates_with_belief(
                &game.state,
                player,
                base,
                counters[seat(player)],
                k,
                belief,
            )
            .into_iter()
            .map(|(g, _)| g)
            .collect();
            // EXP_ELO_170/171: re-offer the player's own last in-tree
            // commitment (mirrors `select_move`'s real-ply Continuation
            // block, macro_mcts.rs ~1679) so a sustained multi-turn plan is
            // an explicit candidate at every depth, not just a coincidence
            // of `compute_macro_goal` re-deriving the same thing.
            if let Some(last) = own_last_goal {
                let mut cand = last.clone();
                cand.orders.retain(|(kind, t)| {
                    *kind != OrderKind::Expand || !fog_order_dead(&game.state, *t, player)
                });
                cand.orders.sort();
                if !cands.contains(&cand) {
                    cands.push(cand);
                }
            }
            cands
        };
        let n = candidates.len();
        Node {
            game,
            player,
            counters,
            lane_states,
            candidates,
            children: vec![None; n],
            edge_visits: vec![0.0; n],
            edge_values: vec![0.0; n],
            edge_shape: vec![0.0; n],
            visits: 0.0,
            frozen_value,
            from,
            edge_prior: Vec::new(),
            edge_frozen: vec![None; n],
            edge_virtual_loss: vec![0.0; n],
            virtual_visits: 0.0,
            branch_belief,
        }
    }

    /// UCT over edges on [0,1]-mapped Q; unvisited edges first, in candidate
    /// order (base first) — ALWAYS, regardless of `edge_prior`. A first
    /// version let the prior reorder cold-start too, but `argmax(w·p)` picks
    /// the same edge for every `w > 0` — that reordering was a hard on/off
    /// switch, not a dial, and with only `sims`=16-64 split across a handful
    /// of candidates, cold start alone can dominate the whole tree's visit
    /// budget. Measured: `root_prior_w=0.05` regressed nearly as hard as
    /// `1.0` (EXP_ELO_067 sweep, Aug 21) — the smoking gun for exactly this.
    /// Cold start now stays prior-agnostic on principle (byte-identical to
    /// plain UCT at this stage, prior or not); once every edge has a visit,
    /// the exploration score gets a PUCT-style `prior/(1+n)` bonus on top of
    /// the existing UCT term (added, not replacing it), which IS genuinely
    /// continuous in `root_prior_w` — this is the only place the prior acts.
    fn select_edge(&self) -> usize {
        // Cold start checks EFFECTIVE (real + virtual) visits: within one
        // wave, an edge already claimed by an earlier descent (but not yet
        // backed up) reads as "visited" here, so the next descent moves on
        // to the next unvisited edge instead of repeating the same pick.
        // All-zero virtual loss (always true at leaf_batch==1) makes this
        // identical to a plain `edge_visits[i] == 0.0` check.
        if let Some(i) = (0..self.edge_visits.len())
            .find(|&i| self.edge_visits[i] + self.edge_virtual_loss[i] == 0.0)
        {
            return i;
        }
        let eff_n = self.visits + self.virtual_visits;
        let ln_n = eff_n.max(1.0).ln();
        let sqrt_n = eff_n.max(1.0).sqrt();
        let mut best = 0;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..self.candidates.len() {
            // A pending (not-yet-backed-up) visit is scored as a loss --
            // value -1, the pessimistic end of the [-1,1] negamax range --
            // same convention as `mcts_common::VIRTUAL_LOSS`. Zero virtual
            // loss makes `ev`/`q01`/`score` reduce byte-for-byte to the
            // plain-UCT formula this replaced.
            let ev = self.edge_visits[i] + self.edge_virtual_loss[i];
            let q01 = ((self.edge_values[i] - self.edge_virtual_loss[i]) / ev + 1.0) / 2.0;
            let mut score = q01 + EXPLORATION * (ln_n / ev).sqrt();
            if let Some(&p) = self.edge_prior.get(i) {
                score += p * sqrt_n / (1.0 + ev);
            }
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }
}

/// Decode the macro policy head's marginalized (stance[4], order[3·H·W])
/// prediction into a per-candidate prior, mirroring `self_play.rs`'s
/// `macro_policy_targets` in reverse: that function sums visit-mass INTO
/// stance/order; this scores each candidate's (stance, orders) choice
/// AGAINST the predicted marginals. Orders were never trained as a joint
/// distribution (each (kind, target) slot is an independent sigmoid), so a
/// candidate with multiple orders is scored by their geometric mean, not
/// product — a plain product would shrink toward 0 with every extra order
/// regardless of how well each one matches, penalizing goals for having
/// more concurrent orders rather than for being a worse match. Returns a
/// distribution over `candidates` (sums to 1); falls back to uniform if the
/// decoded scores are degenerate (all ~0 or non-finite).
fn decode_macro_prior(
    stance_probs: &[f32],
    order_maps: &[f32],
    candidates: &[MacroGoal],
    map_size: usize,
) -> Vec<f32> {
    let board = map_size * map_size;
    let mut raw: Vec<f32> = candidates
        .iter()
        .map(|g| {
            let stance_p = stance_probs
                .get(g.stance as usize)
                .copied()
                .unwrap_or(0.0)
                .max(1e-6);
            if g.orders.is_empty() {
                return stance_p;
            }
            let log_sum: f32 = g
                .orders
                .iter()
                .map(|&(kind, target)| {
                    let idx = kind as usize * board
                        + usize::try_from(target)
                            .unwrap_or(0)
                            .min(board.saturating_sub(1));
                    order_maps.get(idx).copied().unwrap_or(0.0).max(1e-6).ln()
                })
                .sum();
            let geo_mean = (log_sum / g.orders.len() as f32).exp();
            stance_p * geo_mean
        })
        .collect();
    let total: f32 = raw.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        let n = candidates.len().max(1);
        return vec![1.0 / n as f32; candidates.len()];
    }
    for r in raw.iter_mut() {
        *r /= total;
    }
    raw
}

/// EXP_ELO_165: instead of only using the macro policy head's (stance,
/// order) prediction to reweight the scripted ballot (`decode_macro_prior`),
/// synthesize ONE new candidate directly from it, so search can consider
/// (and truth-check via real simulation, same as every scripted candidate)
/// a directive the scripted enumerator never proposed. Mirrors the FIRST
/// candidate's order-kind shape (by convention the scripted base,
/// `enumerate_candidates_with_belief`'s `out[0]`) so the result is
/// structurally identical to an already-known-valid candidate — only the
/// target tile per order kind and the stance are replaced with the net's
/// own top choice. Stance argmax is restricted to {Grow, Arm, Unlock}
/// (index 3, Save, needs a real `save_target` from `eco_plan` this
/// function has no access to; a Save candidate without one is not a
/// coherent goal, so it's excluded rather than constructed wrong).
/// Returns `None` when there's nothing to mirror, the decoded target
/// would be out of bounds, or the result duplicates an existing candidate.
fn net_proposed_candidate(
    stance_probs: &[f32],
    order_maps: &[f32],
    existing: &[MacroGoal],
    map_size: usize,
) -> Option<MacroGoal> {
    let board = map_size * map_size;
    let base = existing.first()?;
    let net_stance = stance_probs
        .iter()
        .take(3)
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| match i {
            0 => Stance::Grow,
            1 => Stance::Arm,
            _ => Stance::Unlock,
        })?;
    let mut orders: Vec<(OrderKind, i32)> = Vec::with_capacity(base.orders.len());
    for &(kind, _) in &base.orders {
        let start = kind as usize * board;
        let slice = order_maps.get(start..start + board)?;
        let target = slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as i32)?;
        orders.push((kind, target));
    }
    orders.sort();
    let candidate = MacroGoal {
        orders,
        stance: net_stance,
        save_target: None,
        prepare: base.prepare,
    };
    if existing.iter().any(|g| *g == candidate) {
        return None;
    }
    Some(candidate)
}

/// Search telemetry from the last `run` call (smoke instrumentation).
#[derive(Clone, Debug, Default)]
pub struct MacroMctsStats {
    pub nodes: usize,
    pub max_depth: usize,
    pub effective_map_particles: u32,
    pub root_visit_max_share: f32,
    /// Mean value of the WINNING root edge, from the root player's
    /// perspective — the turn-level analogue of Gumbel's root value, used as
    /// the TD bootstrap. `None` when the winning edge was never backed up.
    pub root_q: Option<f32>,
    /// Spread (max − min) of the backed-up edge means over visited root
    /// edges — the value difference the tree must resolve to prefer one
    /// directive over another. `None` when fewer than two edges were backed.
    pub root_q_spread: Option<f32>,
    /// First step toward a macro policy head (Stage 3b): the root's own
    /// candidate ballot and post-search visit counts, parallel arrays.
    /// Populated regardless of leaf kind — a heuristic-leaf tree's visit
    /// distribution is still real behavior-cloning supervision. Raw, not
    /// pre-encoded into any (stance/order/target) head shape yet: encoding
    /// decisions wait until there's real data to design against.
    pub root_candidates: Vec<MacroGoal>,
    pub root_visits: Vec<f32>,
    /// EXP_ELO_165: index into `root_candidates`/`root_visits` of the
    /// net-synthesized candidate (`net_proposed_candidate`), if one was
    /// added this decision. `None` when `net_candidates_w == 0.0`, or the
    /// eval call failed, or the synthesized candidate duplicated an
    /// existing one. Lets a caller check `root_visits[i]` (did search take
    /// it seriously) and whether the final `pick` equals `i` (did it win)
    /// without re-deriving the candidate itself.
    pub net_candidate_index: Option<usize>,
    /// Count of branch-local high-confidence hypotheses materialized while
    /// expanding this root. Zero is meaningful: the threshold never fired.
    pub branch_capital_materializations: u32,
    pub branch_village_materializations: u32,
    pub branch_revealed_tiles: u32,
    pub branch_resource_reveals: u32,
    pub branch_capital_refutations: u32,
    pub branch_capital_confirmations: u32,
    pub branch_village_confirmations: u32,
    pub branch_unit_materializations: u32,
    pub branch_belief_candidate_nodes: u32,
    pub branch_belief_candidates: u32,
}

fn mean_particle_q(rows: &[Vec<Option<f32>>]) -> Vec<Option<f32>> {
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    (0..width)
        .map(|idx| {
            let mut total = 0.0;
            let mut count = 0usize;
            for row in rows {
                if let Some(q) = row.get(idx).and_then(|q| *q) {
                    total += q;
                    count += 1;
                }
            }
            (count > 0).then_some(total / count as f32)
        })
        .collect()
}

fn best_particle_q(means: &[Option<f32>]) -> usize {
    means
        .iter()
        .enumerate()
        .filter_map(|(idx, q)| q.map(|q| (idx, q)))
        .max_by(|(left_idx, left_q), (right_idx, right_q)| {
            left_q
                .total_cmp(right_q)
                .then_with(|| right_idx.cmp(left_idx))
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

fn merge_particle_stats(total: &mut MacroMctsStats, sample: &MacroMctsStats) {
    total.nodes += sample.nodes;
    total.max_depth = total.max_depth.max(sample.max_depth);
    total.effective_map_particles += sample.effective_map_particles;
    if total.root_candidates.is_empty() {
        total.root_candidates = sample.root_candidates.clone();
        total.root_visits = vec![0.0; sample.root_visits.len()];
        total.net_candidate_index = sample.net_candidate_index;
    } else {
        assert_eq!(total.root_candidates, sample.root_candidates);
        assert_eq!(total.net_candidate_index, sample.net_candidate_index);
    }
    if total.root_visits.len() < sample.root_visits.len() {
        total.root_visits.resize(sample.root_visits.len(), 0.0);
    }
    for (dst, src) in total.root_visits.iter_mut().zip(&sample.root_visits) {
        *dst += src;
    }
    total.branch_capital_materializations += sample.branch_capital_materializations;
    total.branch_village_materializations += sample.branch_village_materializations;
    total.branch_revealed_tiles += sample.branch_revealed_tiles;
    total.branch_resource_reveals += sample.branch_resource_reveals;
    total.branch_capital_refutations += sample.branch_capital_refutations;
    total.branch_capital_confirmations += sample.branch_capital_confirmations;
    total.branch_village_confirmations += sample.branch_village_confirmations;
    total.branch_unit_materializations += sample.branch_unit_materializations;
    total.branch_belief_candidate_nodes += sample.branch_belief_candidate_nodes;
    total.branch_belief_candidates += sample.branch_belief_candidates;
}

pub struct MacroMctsSearch<'a> {
    nodes: Vec<Node>,
    /// Root player: the only player whose edges earn Δφ shaping rewards.
    pov: PlayerId,
    /// Stage 3: leaf scoring — heuristic `evaluate_state`, or the trained
    /// value head when `leaf == Net` (macro-distilled model, EXP_ELO_039).
    eval: &'a crate::ai::eval_server::Evaluator,
    leaf: crate::ai::macro_agent::MacroLeaf,
    pub stats: MacroMctsStats,
}

/// Leaf value from `player`'s perspective. Net mode paints the SCRIPTED base
/// goal for the leaf player (the committed directive is unknowable before
/// the choice — a registered approximation) and reads win_value only
/// (`.1` progress is stubbed 0.0 on tch/metal). Falls back to the heuristic
/// on any feature/eval failure.
fn leaf_value(
    eval: &crate::ai::eval_server::Evaluator,
    leaf: crate::ai::macro_agent::MacroLeaf,
    state: &crate::states::GameState,
    player: PlayerId,
    tier3: u32,
    // The edge that produced this state: (the player who executed the turn,
    // the directive they executed). `None` at the root. Only `NetAsymPaint`
    // reads it — for that player the committed directive is KNOWN, which is
    // the one painting inference can align with training for free.
    from: Option<(PlayerId, &MacroGoal)>,
) -> f32 {
    use crate::ai::macro_agent::MacroLeaf;
    let aligned = leaf == MacroLeaf::NetAsymPaint;
    let net = |p: PlayerId| -> Option<f32> {
        let scripted;
        let goal = match from {
            Some((mover, g)) if aligned && mover == p => g,
            _ => {
                scripted = compute_macro_goal(state, p, tier3);
                &scripted
            }
        };
        crate::ai::features::state_to_cpu_features_goal(state, p, None, Some(goal))
            .ok()
            .and_then(|f| eval.evaluate(vec![f]).first().map(|r| r.0))
    };
    match leaf {
        MacroLeaf::Net => {
            if let Some(v) = net(player) {
                return v;
            }
        }
        // Both perspectives, halved: makes the zero-sum identity the negamax
        // backup assumes hold BY CONSTRUCTION, at two forwards per leaf.
        MacroLeaf::NetAsym | MacroLeaf::NetAsymPaint => {
            let opp: PlayerId = if player == 1 { 2 } else { 1 };
            if let (Some(a), Some(b)) = (net(player), net(opp)) {
                return (a - b) / 2.0;
            }
        }
        MacroLeaf::Heuristic => {}
        MacroLeaf::HeuristicV2 => return crate::ai::evaluate_state_v2(state, player),
    }
    crate::ai::evaluate_state(state, player)
}

/// One in-flight Path-B leaf within a wave: not yet backed up, waiting on
/// its batched eval result. `count` lets a wave's repeat pick of the exact
/// same (parent, edge) — a real, expected occurrence at low `k`/high
/// `leaf_batch` — back up its one real result multiple times instead of
/// re-extracting duplicate feature rows.
struct PendingLeaf {
    parent: usize,
    edge: usize,
    path: Vec<(usize, usize)>,
    feat_offset: usize,
    count: u32,
}

/// Outcome of one `descend_once` call.
enum DescendOutcome {
    /// A real value is already known — `backup` runs immediately.
    Resolved(f32),
    /// Queued into the wave (new `PendingLeaf`, or a repeat pick that
    /// bumped an existing one's `count`) — resolved later by `resolve_wave`.
    Deferred,
}

impl<'a> MacroMctsSearch<'a> {
    /// Run `sims` simulations from `root_game` (the acting player's fogged
    /// view) and return the winning root directive index. Root candidate 0
    /// must be the committed script base; ties break toward it.
    pub fn run(
        root_game: &Game,
        pov: PlayerId,
        root_candidates: Vec<MacroGoal>,
        own_counters: TurnCounters,
        own_lane_state: &LaneState,
        params: &MacroParams,
        evaluator: &crate::ai::eval_server::Evaluator,
    ) -> (usize, MacroMctsStats) {
        Self::run_with_branch_belief(
            root_game,
            pov,
            root_candidates,
            own_counters,
            own_lane_state,
            params,
            evaluator,
            None,
            |_| {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_with_belief_world(
        root_game: &Game,
        pov: PlayerId,
        root_candidates: Vec<MacroGoal>,
        own_counters: TurnCounters,
        own_lane_state: &LaneState,
        params: &MacroParams,
        evaluator: &crate::ai::eval_server::Evaluator,
        belief: crate::ai::belief::BeliefState,
    ) -> (usize, MacroMctsStats) {
        let max_particles = params.map_particles.max(1);
        let min_sims_per_particle = root_candidates.len().saturating_add(1).max(1);
        let particle_count = max_particles.min(
            (params.sims.max(1) / min_sims_per_particle)
                .max(1),
        );
        if !params.tree_belief_materialization || particle_count == 1 {
            return Self::run_with_branch_belief(
                root_game,
                pov,
                root_candidates,
                own_counters,
                own_lane_state,
                params,
                evaluator,
                Some(belief),
                |_| {},
            );
        }

        let total_sims = params.sims.max(1);
        let base_sims = total_sims / particle_count;
        let extra_sims = total_sims % particle_count;
        let mut total = MacroMctsStats::default();
        let mut q_rows = Vec::with_capacity(particle_count);
        for particle in 0..particle_count {
            let mut particle_params = *params;
            particle_params.sims = base_sims + usize::from(particle < extra_sims);
            particle_params.map_particles = 1;
            let mut q_row = Vec::new();
            let (_, sample) = Self::run_with_branch_belief_particle(
                root_game,
                pov,
                root_candidates.clone(),
                own_counters,
                own_lane_state,
                &particle_params,
                evaluator,
                Some(belief.clone()),
                particle as i32 + 1,
                |search| {
                    let root = &search.nodes[0];
                    q_row = root
                        .edge_visits
                        .iter()
                        .enumerate()
                        .map(|(idx, visits)| {
                            (*visits > 0.0).then_some(root.edge_values[idx] / visits)
                        })
                        .collect();
                },
            );
            merge_particle_stats(&mut total, &sample);
            q_rows.push(q_row);
        }

        let means = mean_particle_q(&q_rows);
        let best = best_particle_q(&means);
        total.root_q = means.get(best).and_then(|q| q.map(|q| q.clamp(-1.0, 1.0)));
        let backed: Vec<f32> = means.iter().filter_map(|q| *q).collect();
        total.root_q_spread = if backed.len() > 1 {
            Some(
                backed.iter().copied().fold(f32::MIN, f32::max)
                    - backed.iter().copied().fold(f32::MAX, f32::min),
            )
        } else {
            None
        };
        let visits: f32 = total.root_visits.iter().sum();
        total.root_visit_max_share = if visits > 0.0 {
            total.root_visits.iter().copied().fold(0.0, f32::max) / visits
        } else {
            0.0
        };
        return (best, total);
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn run_with(
        root_game: &Game,
        pov: PlayerId,
        root_candidates: Vec<MacroGoal>,
        own_counters: TurnCounters,
        own_lane_state: &LaneState,
        params: &MacroParams,
        evaluator: &crate::ai::eval_server::Evaluator,
        inspect: impl FnOnce(&MacroMctsSearch),
    ) -> (usize, MacroMctsStats) {
        Self::run_with_branch_belief(
            root_game,
            pov,
            root_candidates,
            own_counters,
            own_lane_state,
            params,
            evaluator,
            None,
            inspect,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_branch_belief(
        root_game: &Game,
        pov: PlayerId,
        root_candidates: Vec<MacroGoal>,
        own_counters: TurnCounters,
        own_lane_state: &LaneState,
        params: &MacroParams,
        evaluator: &crate::ai::eval_server::Evaluator,
        belief: Option<crate::ai::belief::BeliefState>,
        inspect: impl FnOnce(&MacroMctsSearch),
    ) -> (usize, MacroMctsStats) {
        Self::run_with_branch_belief_particle(
            root_game,
            pov,
            root_candidates,
            own_counters,
            own_lane_state,
            params,
            evaluator,
            belief,
            0,
            inspect,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_branch_belief_particle(
        root_game: &Game,
        pov: PlayerId,
        root_candidates: Vec<MacroGoal>,
        own_counters: TurnCounters,
        own_lane_state: &LaneState,
        params: &MacroParams,
        evaluator: &crate::ai::eval_server::Evaluator,
        belief: Option<crate::ai::belief::BeliefState>,
        particle_salt: i32,
        inspect: impl FnOnce(&MacroMctsSearch),
    ) -> (usize, MacroMctsStats) {
        let mut sanitized_root;
        let root_game = if params.tree_belief_materialization && belief.is_some() {
            sanitized_root = root_game.clone();
            macro_belief::BranchBelief::sanitize_fog_view(&mut sanitized_root.state, pov);
            &sanitized_root
        } else {
            root_game
        };
        debug_assert_eq!(
            root_game.state.tribes.len(),
            2,
            "macro MCTS is 2-player only"
        );
        let root_turn = root_game.state.settings.turn;
        let mut counters = [TurnCounters::default(); 2];
        counters[seat(pov)] = own_counters;
        counters[seat(other(pov))] = derive_counters(&root_game.state, other(pov));
        let mut lane_states: [LaneState; 2] = Default::default();
        lane_states[seat(pov)] = own_lane_state.clone();

        let leaf = params.leaf;
        // The root has no incoming edge, so no committed directive is known
        // for it — every leaf read there falls back to the scripted painting.
        let leaf_fn = move |s: &crate::states::GameState, p: PlayerId, t3: u32| {
            leaf_value(evaluator, leaf, s, p, t3, None)
        };
        // `own_last_goal: None` -- the root has no in-tree ancestor to
        // continue from, and its candidate list is unconditionally
        // overwritten by `root.candidates = root_candidates` immediately
        // below, so computing a real continuation candidate here would be
        // pure waste even if it had one.
        let mut root = Node::new(
            root_game.clone(),
            pov,
            counters,
            lane_states,
            root_turn,
            params.k,
            None,
            &leaf_fn,
            None,
            None,
        );
        root.candidates = root_candidates;
        let has_branch_belief = params.tree_belief_materialization && belief.is_some();
        if has_branch_belief {
            root.branch_belief = belief.map(|belief| {
                macro_belief::BranchBelief::new_with_salt(
                    belief,
                    &root.game.state,
                    particle_salt,
                )
            });
        }

        // War-room item 3 + EXP_ELO_165: one shared eval call for both root
        // PUCT-prior injection and net-candidate synthesis — either wanting
        // it is enough to pay for it. EXP_ELO_066: the first version of this
        // painted the scripted base goal here, matching `leaf_value`'s
        // fallback convention — but that convention was WRONG for this
        // specific head. Every existing macro_stance/macro_order training
        // row is painted with the search's own COMMITTED (post-search,
        // already-chosen) goal, so the head partly learned to echo its own
        // input rather than predict blind, and painting anything at the
        // root (which by definition has no committed goal yet) fed it an
        // out-of-distribution input — measured as a real −18.75pp
        // regression, not a weak prior. The fix is training-side (repaint
        // those label rows `None` = goal-blind) and this call must paint
        // the SAME way for the two to agree once retrained. Both weights at
        // 0.0 skips the eval call entirely, byte-identical to plain UCT.
        let mut net_eval: Option<(Vec<f32>, Vec<f32>)> = None;
        if (params.root_prior_w > 0.0 || params.net_candidates_w > 0.0)
            && !root.candidates.is_empty()
        {
            if let Ok(feats) =
                crate::ai::features::state_to_cpu_features_goal(&root_game.state, pov, None, None)
            {
                if let Some(result) = evaluator.evaluate(vec![feats]).into_iter().next() {
                    if let (Some(stance), Some(order)) =
                        (result.2.macro_stance.clone(), result.2.macro_order.clone())
                    {
                        net_eval = Some((stance, order));
                    }
                }
            }
        }

        // EXP_ELO_165: synthesize one new candidate from the net's own
        // (stance, order) prediction and add it to the ballot BEFORE sizing
        // the per-edge arrays below, so it's a real, fully-searched root
        // edge like every scripted candidate — not a post-hoc addition.
        let mut net_candidate_index: Option<usize> = None;
        if params.net_candidates_w > 0.0 {
            if let Some((stance, order)) = &net_eval {
                let map_size = root_game.state.settings.size as usize;
                if let Some(candidate) =
                    net_proposed_candidate(stance, order, &root.candidates, map_size)
                {
                    net_candidate_index = Some(root.candidates.len());
                    root.candidates.push(candidate);
                }
            }
        }

        let n = root.candidates.len();
        root.children = vec![None; n];
        root.edge_visits = vec![0.0; n];
        root.edge_values = vec![0.0; n];
        root.edge_shape = vec![0.0; n];
        root.edge_frozen = vec![None; n];
        root.edge_virtual_loss = vec![0.0; n];
        root.virtual_visits = 0.0;

        if params.root_prior_w > 0.0 && n > 0 {
            if let Some((stance, order)) = &net_eval {
                let map_size = root_game.state.settings.size as usize;
                let prior = decode_macro_prior(stance, order, &root.candidates, map_size);
                root.edge_prior = prior.iter().map(|p| p * params.root_prior_w).collect();
            }
        }

        let mut search = MacroMctsSearch {
            nodes: vec![root],
            pov,
            eval: evaluator,
            leaf,
            stats: MacroMctsStats {
                net_candidate_index,
                effective_map_particles: u32::from(has_branch_belief),
                ..MacroMctsStats::default()
            },
        };
        // leaf_batch=1 (the default) makes this identical to a plain
        // `for _ in 0..sims { search.simulate(...) }` loop, one wave per
        // sim. leaf_batch>1 collects that many Path-B leaves per wave
        // before making one batched eval call -- see `collect_wave`'s doc.
        let total_sims = params.sims.max(1);
        let batch = params.leaf_batch.max(1);
        let mut done = 0usize;
        while done < total_sims {
            let want = (total_sims - done).min(batch);
            let (immediate, pending, features) = search.collect_wave(0, root_turn, params, want);
            done += immediate as usize;
            if !pending.is_empty() {
                done += pending.iter().map(|p| p.count as usize).sum::<usize>();
                search.resolve_wave(pending, features, root_turn, params);
            }
        }
        inspect(&search);

        let root = &search.nodes[0];
        let mut best = 0;
        for i in 1..root.edge_visits.len() {
            if root.edge_visits[i] > root.edge_visits[best] {
                best = i;
            }
        }
        search.stats.nodes = search.nodes.len();
        search.stats.root_visit_max_share = if root.visits > 0.0 {
            root.edge_visits.iter().cloned().fold(0.0, f32::max) / root.visits
        } else {
            0.0
        };
        search.stats.root_q = if root.edge_visits[best] > 0.0 {
            Some((root.edge_values[best] / root.edge_visits[best]).clamp(-1.0, 1.0))
        } else {
            None
        };
        let backed: Vec<f32> = (0..root.candidates.len())
            .filter(|&i| root.edge_visits[i] > 0.0)
            .map(|i| root.edge_values[i] / root.edge_visits[i])
            .collect();
        search.stats.root_q_spread = if backed.len() > 1 {
            let hi = backed.iter().cloned().fold(f32::MIN, f32::max);
            let lo = backed.iter().cloned().fold(f32::MAX, f32::min);
            Some(hi - lo)
        } else {
            None
        };
        search.stats.root_candidates = root.candidates.clone();
        search.stats.root_visits = root.edge_visits.clone();
        (best, search.stats)
    }

    /// `run` plus a per-edge root dump on stdout (smoke instrumentation only).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn run_probed(
        root_game: &Game,
        pov: PlayerId,
        root_candidates: Vec<MacroGoal>,
        own_counters: TurnCounters,
        own_lane_state: &LaneState,
        params: &MacroParams,
        evaluator: &crate::ai::eval_server::Evaluator,
    ) -> (usize, MacroMctsStats) {
        let cands_dbg: Vec<String> = root_candidates
            .iter()
            .map(|c| format!("{:?}/{}ord", c.stance, c.orders.len()))
            .collect();
        let (best, stats) = Self::run_with(
            root_game,
            pov,
            root_candidates,
            own_counters,
            own_lane_state,
            params,
            evaluator,
            |s| {
                let root = &s.nodes[0];
                for i in 0..root.candidates.len() {
                    let q = if root.edge_visits[i] > 0.0 {
                        root.edge_values[i] / root.edge_visits[i]
                    } else {
                        f32::NAN
                    };
                    println!(
                        "    edge {i} [{}]: visits={} q={q:+.4} shape={:+.4}",
                        cands_dbg[i], root.edge_visits[i], root.edge_shape[i]
                    );
                }
            },
        );
        (best, stats)
    }

    /// One descent: walk UCT edges until an unexpanded edge, expand it (one
    /// `execute_turn` on a fresh clone), then back the child's value up the
    /// path with one negation per level.
    fn simulate(&mut self, root_idx: usize, root_turn: i32, params: &MacroParams) {
        let (_immediate, pending, features) = self.collect_wave(root_idx, root_turn, params, 1);
        if !pending.is_empty() {
            self.resolve_wave(pending, features, root_turn, params);
        }
    }

    /// Negamax unwind with edge-shaping rewards: `times` lets a wave's
    /// deduped repeat pick of the SAME (parent, edge) back up its one real
    /// result `times` times at once, instead of re-deriving it per pick.
    /// `times=1` is character-for-character today's (pre-wave-batching)
    /// loop. Removing `VIRTUAL_LOSS * times` here is always paired with an
    /// equal charge made during the descent that produced this exact
    /// `path` (see `descend_once`) — charged unconditionally on every edge
    /// walked, whether the descent resolved immediately or was deferred to
    /// a wave, so the charge/remove pairing holds regardless of which.
    fn backup(&mut self, path: &[(usize, usize)], mut value: f32, times: u32) {
        for &(pidx, e) in path.iter().rev() {
            // Negamax with edge rewards: the child's value arrives from the
            // child's perspective; the edge belongs to the parent, so
            // v(parent) = r(edge) − v(child). r is 0 on opponent edges,
            // reducing to the plain negation this replaced (EXP_ELO_036b).
            value = self.nodes[pidx].edge_shape[e] - value;
            let node = &mut self.nodes[pidx];
            node.visits += times as f32;
            node.edge_visits[e] += times as f32;
            node.edge_values[e] += value * times as f32;
            node.edge_virtual_loss[e] -= VIRTUAL_LOSS * times as f32;
            node.virtual_visits -= VIRTUAL_LOSS * times as f32;
        }
        self.stats.max_depth = self.stats.max_depth.max(path.len());
    }

    /// One full tree descent from `root_idx`: selects down (charging
    /// `VIRTUAL_LOSS` on every edge walked, unconditionally, mirroring
    /// Gumbel/Zero's own virtual-loss descent — the charge does not depend
    /// on how the descent ends, so `backup`'s removal is always exactly
    /// paired), then either resolves to a value immediately (frozen node,
    /// no-candidate leaf, cached `edge_frozen`, or a full Path-C
    /// `expand_execute` simulation — none of these need a batched eval) or
    /// defers to the wave (Path B eligible: queues a `PendingLeaf` and its
    /// feature row, or — a repeat pick of an edge another descent in this
    /// SAME wave already queued — just bumps that entry's `count`).
    fn descend_once(
        &mut self,
        root_idx: usize,
        root_turn: i32,
        params: &MacroParams,
        dedup: &mut std::collections::HashMap<(usize, usize), usize>,
        pending: &mut Vec<PendingLeaf>,
        features: &mut Vec<crate::ai::features::RawFeatures>,
    ) -> (Vec<(usize, usize)>, DescendOutcome) {
        let mut path: Vec<(usize, usize)> = Vec::new();
        let mut idx = root_idx;
        loop {
            if let Some(v) = self.nodes[idx].frozen_value {
                return (path, DescendOutcome::Resolved(v));
            }
            if self.nodes[idx].candidates.is_empty() {
                let n = &self.nodes[idx];
                let v = leaf_value(
                    self.eval,
                    self.leaf,
                    &n.game.state,
                    n.player,
                    n.counters[seat(n.player)].tier3_bought,
                    n.from.as_ref().map(|(p, g)| (*p, g)),
                );
                return (path, DescendOutcome::Resolved(v));
            }
            let e = self.nodes[idx].select_edge();
            path.push((idx, e));
            let node = &mut self.nodes[idx];
            node.edge_virtual_loss[e] += VIRTUAL_LOSS;
            node.virtual_visits += VIRTUAL_LOSS;
            if let Some(child) = self.nodes[idx].children[e] {
                idx = child;
                continue;
            }
            // EXP_ELO_125 (piece 4): an edge frozen by the cheap NN
            // estimator on a previous visit -- reuse the cached value
            // instead of re-querying the eval server every time.
            if let Some(v) = self.nodes[idx].edge_frozen[e] {
                return (path, DescendOutcome::Resolved(v));
            }
            if let Some(&pi) = dedup.get(&(idx, e)) {
                pending[pi].count += 1;
                return (path, DescendOutcome::Deferred);
            }
            let depth = path.len();
            if let Some(feat) = self.try_freeze_rollout(idx, e, depth, params) {
                let offset = features.len();
                features.push(feat);
                dedup.insert((idx, e), pending.len());
                pending.push(PendingLeaf {
                    parent: idx,
                    edge: e,
                    path: path.clone(),
                    feat_offset: offset,
                    count: 1,
                });
                return (path, DescendOutcome::Deferred);
            }
            let child = self.expand_execute(idx, e, root_turn, params);
            let cn = &self.nodes[child];
            let v = cn.frozen_value.unwrap_or_else(|| {
                leaf_value(
                    self.eval,
                    self.leaf,
                    &cn.game.state,
                    cn.player,
                    cn.counters[seat(cn.player)].tier3_bought,
                    cn.from.as_ref().map(|(p, g)| (*p, g)),
                )
            });
            return (path, DescendOutcome::Resolved(v));
        }
    }

    /// Collects up to `budget` simulations' worth of work in one wave:
    /// repeated `descend_once` calls, backing up immediate resolutions in
    /// place and accumulating Path-B-eligible leaves (plus their feature
    /// rows) for one batched eval call. Path C (`expand_execute`) is
    /// untouched by wave-batching — it resolves synchronously inside
    /// `descend_once` exactly as before. Returns the count of immediately-
    /// resolved sims plus whatever's left pending for `resolve_wave`.
    fn collect_wave(
        &mut self,
        root_idx: usize,
        root_turn: i32,
        params: &MacroParams,
        budget: usize,
    ) -> (u32, Vec<PendingLeaf>, Vec<crate::ai::features::RawFeatures>) {
        let mut immediate = 0u32;
        let mut pending: Vec<PendingLeaf> = Vec::new();
        let mut features: Vec<crate::ai::features::RawFeatures> = Vec::new();
        let mut dedup: std::collections::HashMap<(usize, usize), usize> =
            std::collections::HashMap::new();
        loop {
            let done = immediate as usize + pending.iter().map(|p| p.count as usize).sum::<usize>();
            if done >= budget {
                break;
            }
            let (path, outcome) = self.descend_once(
                root_idx,
                root_turn,
                params,
                &mut dedup,
                &mut pending,
                &mut features,
            );
            if let DescendOutcome::Resolved(v) = outcome {
                self.backup(&path, v, 1);
                immediate += 1;
            }
        }
        (immediate, pending, features)
    }

    /// The one batched `evaluator.evaluate()` call for a wave's pending
    /// Path-B leaves, then backs up each one's real result (`leaf.count`
    /// times, undoing exactly the virtual loss its `count` descents
    /// charged). A checkpoint that predates the rollout-value head returns
    /// `None` for every row — falls back to `expand_execute`'s full
    /// simulation per repeat pick, mirroring `descend_once`'s own
    /// Path-C-fallthrough for the non-wave-batched case.
    fn resolve_wave(
        &mut self,
        pending: Vec<PendingLeaf>,
        features: Vec<crate::ai::features::RawFeatures>,
        root_turn: i32,
        params: &MacroParams,
    ) {
        let results = self.eval.evaluate(features);
        for leaf in pending {
            match results
                .get(leaf.feat_offset)
                .and_then(|r| r.2.rollout_value)
            {
                Some(raw_value) => {
                    let v = -raw_value;
                    self.nodes[leaf.parent].edge_frozen[leaf.edge] = Some(v);
                    self.backup(&leaf.path, v, leaf.count);
                }
                None => {
                    for _ in 0..leaf.count {
                        let child = self.expand_execute(leaf.parent, leaf.edge, root_turn, params);
                        let cn = &self.nodes[child];
                        let v = cn.frozen_value.unwrap_or_else(|| {
                            leaf_value(
                                self.eval,
                                self.leaf,
                                &cn.game.state,
                                cn.player,
                                cn.counters[seat(cn.player)].tier3_bought,
                                cn.from.as_ref().map(|(p, g)| (*p, g)),
                            )
                        });
                        self.backup(&leaf.path, v, 1);
                    }
                }
            }
        }
    }

    /// EXP_ELO_125 (piece 4) gate + feature extraction only -- no eval call,
    /// no mutation. Returns the one feature row to price if `edge` is
    /// eligible for the cheap rollout estimator (depth-gated variance
    /// control; a candidate's goal is exactly as "uncommitted" here as at
    /// the root, so root-adjacent edges always get full `execute_turn`
    /// simulation instead). `None` when ineligible -- caller falls through
    /// to `expand_execute`'s full simulation, same as an eval/feature
    /// failure once the caller actually queries the evaluator.
    fn try_freeze_rollout(
        &self,
        parent: usize,
        edge: usize,
        depth: usize,
        params: &MacroParams,
    ) -> Option<crate::ai::features::RawFeatures> {
        if !(params.rollout_nn_w > 0.0 && depth > params.rollout_nn_min_depth) {
            return None;
        }
        let p = &self.nodes[parent];
        crate::ai::features::state_to_cpu_features_goal(
            &p.game.state,
            p.player,
            None,
            Some(&p.candidates[edge]),
        )
        .ok()
    }

    /// Full `execute_turn_net_greedy` simulation of `edge` off `parent`'s
    /// state, creating and linking in a real child `Node`. This is Path C
    /// (untouched by wave-batching) -- runs whenever `try_freeze_rollout`
    /// didn't apply or its eval call came back empty.
    fn expand_execute(
        &mut self,
        parent: usize,
        edge: usize,
        root_turn: i32,
        params: &MacroParams,
    ) -> usize {
        let (mut game, player, mut counters, mut lane_states, goal, parent_from, mut branch_belief) = {
            let p = &self.nodes[parent];
            (
                p.game.clone(),
                p.player,
                p.counters,
                p.lane_states.clone(),
                p.candidates[edge].clone(),
                p.from.clone(),
                p.branch_belief.as_ref().map(macro_belief::BranchBelief::fork),
            )
        };
        // EXP_ELO_170/171: `parent.from` already records (who acted, what
        // they committed) for the edge that produced `parent`. `Node.player`
        // strictly alternates by construction (`other(player)`, independent
        // of game state — see `Node`'s own doc comment), so the child about
        // to be created here (`other(player)`) is exactly the player named
        // in `parent_from`, whenever `parent_from` is `Some` -- i.e. this IS
        // "what did the child's own player commit to two plies back", for
        // free, with zero new persistent state or parent pointer.
        let child_own_last_goal: Option<&MacroGoal> = if params.tree_continuation {
            parent_from.as_ref().map(|(_, g)| g)
        } else {
            None
        };
        let s = seat(player);
        // EXP_ELO_036b: pre-move potential of THIS edge's directive, with one
        // GoalAux for both sides of the difference (the executor's
        // edge_snapshot pattern) — mixing directives or auxes across the
        // difference would mint reward on switches, not approach.
        let shape_pre = if params.shape_w != 0.0 && player == self.pov {
            let aux = crate::ai::oracle_macro::compute_goal_aux(
                &game.state,
                player,
                &goal,
                counters[s].techs_bought,
                counters[s].tier3_bought,
                Some(&lane_states[s]),
            );
            Some((
                crate::ai::reward::goal_potential(&game.state, player, &goal, Some(&aux)),
                aux,
            ))
        } else {
            None
        };
        // An executor anomaly leaves the state where it stopped; the node is
        // still scoreable, so treat it like any other boundary.
        //
        // Verdi, Sep 7 2026: rank_plies is gone from macro-mcts's own
        // root-candidate rollouts, unconditionally -- no env-var, no CPU
        // fallback. `execute_turn`/`execute_turn_recorded` (the old
        // rank_plies-driven path) stay untouched as functions since they're
        // still shared by `belief/mod.rs`'s fog-of-war rollouts and
        // `MacroLookaheadAgent::replan`, but this call site no longer uses
        // them at all.
        let _ = crate::ai::search::net_root::execute_turn_net_greedy(
            &mut game,
            player,
            &goal,
            &mut lane_states[s],
            &mut counters[s],
            self.eval,
        );
        if let Some(branch) = &mut branch_belief {
            let (stats, observations) = branch.materialize_child(&mut game);
            self.stats.branch_capital_materializations += stats.capital as u32;
            self.stats.branch_village_materializations += stats.village as u32;
            self.stats.branch_revealed_tiles += observations.revealed;
            self.stats.branch_resource_reveals += observations.resource_revealed;
            self.stats.branch_capital_refutations += observations.capital_refuted;
            self.stats.branch_capital_confirmations += observations.capital_confirmed;
            self.stats.branch_village_confirmations += observations.village_confirmed;
            self.stats.branch_unit_materializations += observations.unit_materialized;
        }
        let shape = match &shape_pre {
            Some((pre, aux)) => {
                let post = crate::ai::reward::goal_potential(&game.state, player, &goal, Some(aux));
                params.shape_w * (post - pre)
            }
            None => 0.0,
        };
        let leaf = self.leaf;
        let eval = self.eval;
        // The child's depth-capped value (computed inside `Node::new`) gets the
        // same edge context every other leaf read of this node will get.
        let from = (player, goal.clone());
        let leaf_fn = move |s: &crate::states::GameState, p: PlayerId, t3: u32| {
            leaf_value(eval, leaf, s, p, t3, Some((from.0, &from.1)))
        };
        let child = Node::new(
            game,
            other(player),
            counters,
            lane_states,
            root_turn,
            params.k,
            Some((player, goal.clone())),
            &leaf_fn,
            child_own_last_goal,
            branch_belief,
        );
        if child.branch_belief.is_some() && child.player == self.pov {
            self.stats.branch_belief_candidate_nodes += 1;
            self.stats.branch_belief_candidates += child.candidates.len() as u32;
        }
        let child_idx = self.nodes.len();
        self.nodes.push(child);
        self.nodes[parent].children[edge] = Some(child_idx);
        self.nodes[parent].edge_shape[edge] = shape;
        if let Some(path) = macro_rollout_trace_path() {
            let child_state = &self.nodes[child_idx].game.state;
            dump_rollout_node(
                path,
                child_idx,
                parent,
                child_state.settings.turn,
                player,
                &goal,
                self.pov,
                child_state,
            );
        }
        child_idx
    }
}

/// Stage 2 agent: per-turn directive commit like the Stage-1 lookahead, but
/// the directive is chosen by the adversarial turn-level tree.
pub struct MacroMctsAgent<'a> {
    /// Stage 3: leaf evaluator when `params.leaf == Net` (idle otherwise).
    evaluator: &'a crate::ai::eval_server::Evaluator,
    params: MacroParams,
    stance_commit: StanceCommit,
    lane_state: LaneState,
    counters: TurnCounters,
    /// EXP_ELO_100: which Mine tiles currently partner a committed Forge
    /// hub, so real building can follow the SAME plan `eco_plan`'s joint
    /// frontier computes — the one real per-ply commit path only (see
    /// `scoring::score_move_with_unit_goals`'s doc comment).
    eco_plan_commit: crate::ai::eco_plan_commit::EcoPlanCommit,
    plan_key: Option<(i32, PlayerId)>,
    turn_goal: Option<MacroGoal>,
    pub divergent_turns: u32,
    pub planned_turns: u32,
    pub last_stats: MacroMctsStats,
    /// EXP_ELO_035: belief handed in by the harness each turn; consumed per
    /// `params.belief_mode` (World: materialize the plan view; Candidates:
    /// belief-conditioned root enumeration; Both; Off: ignored).
    pub belief: Option<crate::ai::belief::BeliefState>,
    pub mat_capital_turns: u32,
    pub mat_units: u32,
    pub branch_revealed_tiles: u32,
    pub branch_resource_reveals: u32,
    pub branch_capital_refutations: u32,
    pub branch_capital_confirmations: u32,
    pub branch_village_confirmations: u32,
    pub branch_capital_materializations: u32,
    pub branch_village_materializations: u32,
    pub branch_unit_materializations: u32,
    pub branch_belief_candidate_nodes: u32,
    pub branch_belief_candidates: u32,
    /// EXP_ELO_036/038: winning candidate class per planned turn, indexed by
    /// `CandidateClass as usize` (base/stance/real/attack/claim/contest/
    /// continuation).
    pub class_picks: [u32; crate::ai::macro_agent::CANDIDATE_CLASSES],
    /// Same belief fog-target re-picked on the very next planned turn
    /// (fresh claim/contest picks only; sustained plays show as
    /// Continuation picks since 038).
    pub belief_repicks: u32,
    last_belief_target: Option<i32>,
    /// EXP_ELO_038 (Verdi spec): the strategist's last picked directives —
    /// re-offered each plan as Continuation candidates. Continuity through
    /// informed selection; the 036b/037 forced base-injection is gone.
    recent_goals: std::collections::VecDeque<MacroGoal>,
    /// EXP_ELO_037: fog orders stripped from the live goal MID-TURN when a
    /// ply's own vision disconfirmed them (per-ply belief consumption).
    pub intra_strips: u32,
    /// Per-unit-goal design (Aug 2026): real-trajectory-only persistent
    /// EXPAND assignment, reconciled once per real ply in `select_move`.
    /// Never threaded into rollouts (Fork 2) -- rollouts stay on the
    /// ephemeral `None` path, byte-identical to before this field existed.
    unit_goals: crate::ai::search::unit_goals::UnitGoalStore,
    /// Micro-mcts root-advancement warm start (see `micro_mcts::
    /// MicroTreeCarry`). Reset whenever a new turn is planned or the
    /// predicted move didn't end up executed; otherwise carried ply to ply
    /// within the same turn so a search's unused depth isn't discarded.
    micro_carry: Option<crate::ai::search::micro_mcts::MicroTreeCarry>,
    /// This ply's micro-mcts root Q (`tree(V_net)`, the picked child's own
    /// backed-up value) -- telemetry only for now (see `micro_root_q`).
    /// `None` whenever micro-mcts didn't run this ply (too few candidates,
    /// disabled via `POLYFISH_MICRO_MCTS_SIMS=0`, or a lone EndTurn).
    last_micro_root_q: Option<f32>,
    /// EXP_ELO_155: this ply's post-search visit distribution over
    /// micro-mcts's root children (see `micro_search_pick`'s own doc) --
    /// what `select_move_with_decomposed_visits` distills into the policy
    /// training target instead of a one-hot label on the executed move.
    /// Empty under the exact same conditions as `last_micro_root_q` being
    /// `None` (micro-mcts didn't run this ply).
    last_micro_visits: Vec<crate::ai::mcts_types::MoveVisit>,
    /// Value-head-calibration diagnostic (Sep 7 2026): this ply's RAW,
    /// pre-search main-net value-head output at the (pre-move) root state,
    /// painted with the ply's own committed goal -- zero tree processing,
    /// unlike `last_micro_root_q`/`last_root_q_raw`. Only populated when
    /// `POLYFISH_MACRO_ROOT_OWN_VALUE=1` (see `macro_root_own_value_enabled`)
    /// -- `None` otherwise, byte-identical to today. Mirrors
    /// `GumbelMctsAgent::last_root_own_value`'s role for the macro-mcts
    /// backend, which never had an equivalent (see `SearchAgent::
    /// last_root_own_value`'s `_ => None` fallthrough this closes).
    last_root_own_value: Option<f32>,
}

/// EXP_ELO_038: how many recent picked directives stay on the ballot.
const RECENT_GOALS: usize = 3;

/// A fog-expansion order the observer's own vision has disconfirmed:
/// explored, not ours-with-city (achieved orders keep paying by 028's
/// achieved-holds-cap semantics), not capturable, not retakeable.
pub(crate) fn fog_order_dead(state: &crate::states::GameState, t: i32, pov: PlayerId) -> bool {
    let Some(tile) = state.tiles.get(&t) else {
        return true;
    };
    if !tile.explorers.contains(&pov) {
        return false;
    }
    if tile.owner == pov && crate::functions::get_city_at(state, t).is_some() {
        return false;
    }
    !crate::ai::oracle_macro::expand_target_valid(state, t, pov)
}

/// EXP_ELO_047 Phase A. One JSONL row per planned root: the same state read
/// under the two paintings that training and inference disagree about, plus
/// the antisymmetry check the Phase B negation depends on. Env-gated
/// (`POLYFISH_PAINT_PROBE=<path>`); no cost and no rows when unset.
fn paint_probe(
    eval: &crate::ai::eval_server::Evaluator,
    state: &crate::states::GameState,
    pov: PlayerId,
    scripted: &MacroGoal,
    committed: Option<&MacroGoal>,
    diverged: bool,
    stats: &MacroMctsStats,
) {
    let Ok(path) = std::env::var("POLYFISH_PAINT_PROBE") else {
        return;
    };
    let v = |p: PlayerId, g: &MacroGoal| -> Option<f32> {
        crate::ai::features::state_to_cpu_features_goal(state, p, None, Some(g))
            .ok()
            .and_then(|f| eval.evaluate(vec![f]).first().map(|r| r.0))
    };
    let opp: PlayerId = if pov == 1 { 2 } else { 1 };
    let opp_scripted = compute_macro_goal(state, opp, 0);
    let (Some(v_scripted), Some(v_committed), Some(v_opp)) = (
        v(pov, scripted),
        v(pov, committed.unwrap_or(scripted)),
        v(opp, &opp_scripted),
    ) else {
        return;
    };
    // Control for P3: the heuristic on the SAME (fogged) states. Fog alone
    // makes a view non-zero-sum for any evaluator, so the net's asymmetry is
    // only the net's insofar as it exceeds this.
    let h_pov = crate::ai::evaluate_state(state, pov);
    let h_opp = crate::ai::evaluate_state(state, opp);
    let f = |x: Option<f32>| x.map(|n| format!("{n:.5}")).unwrap_or("null".into());
    let row = format!(
        "{{\"turn\":{},\"pov\":{},\"diverged\":{},\"v_scripted\":{:.5},\"v_committed\":{:.5},\"v_opp\":{:.5},\"h_pov\":{:.5},\"h_opp\":{:.5},\"q_spread\":{},\"q_best\":{}}}\n",
        state.settings.turn,
        pov,
        diverged,
        v_scripted,
        v_committed,
        v_opp,
        h_pov,
        h_opp,
        f(stats.root_q_spread),
        f(stats.root_q),
    );
    use std::io::Write;
    if let Ok(mut fh) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = fh.write_all(row.as_bytes());
    }
}

/// EXP_ELO_048: does Tier 3 follow Tier 2? Re-executes this root's turn on
/// throwaway clones under three directives — the tree's pick, the scripted
/// base, and no directive at all — and reports how much the executed PLY
/// SEQUENCE actually changes. Env-gated (`POLYFISH_TIER_PROBE=<path>`).
fn tier_probe(
    view: &Game,
    pov: PlayerId,
    lane_state: &LaneState,
    counters: TurnCounters,
    lambda: f32,
    base: &MacroGoal,
    picked: &MacroGoal,
    diverged: bool,
) {
    let Ok(path) = std::env::var("POLYFISH_TIER_PROBE") else {
        return;
    };
    let run = |goal: &MacroGoal| -> (Vec<crate::ai::macro_exec::PlyRec>, Game) {
        let mut g = view.clone();
        let mut a = lane_state.clone();
        let mut c = counters;
        let mut rec = Vec::new();
        macro_exec::execute_turn_recorded(
            &mut g,
            pov,
            goal,
            &mut a,
            &mut c,
            lambda,
            Some(&mut rec),
        );
        (rec, g)
    };
    let (a, after_pick) = run(picked);
    let (b, _) = run(base);
    let (c, after_none) = run(&MacroGoal::default());
    // Multiset overlap on serialized moves: order-insensitive, so a reordered
    // but identical set of plies still reads as "the directive changed
    // nothing", which is the conservative direction for this question.
    let overlap =
        |x: &[crate::ai::macro_exec::PlyRec], y: &[crate::ai::macro_exec::PlyRec]| -> f32 {
            let mut pool: Vec<&String> = y.iter().map(|p| &p.mv).collect();
            let mut hit = 0usize;
            for p in x {
                if let Some(i) = pool.iter().position(|q| **q == p.mv) {
                    pool.remove(i);
                    hit += 1;
                }
            }
            let denom = x.len().max(y.len());
            if denom == 0 {
                1.0
            } else {
                hit as f32 / denom as f32
            }
        };
    // Star-spending plies only: Steps shuffle cheaply, but Research/Build/
    // Summon are where a turn's stars are actually committed — and the star
    // gate is the one intervention that ever moved wins (EXP_ELO_026).
    let spend = |v: &[crate::ai::macro_exec::PlyRec]| -> Vec<crate::ai::macro_exec::PlyRec> {
        v.iter()
            .filter(|p| matches!(p.kind.as_str(), "Research" | "Build" | "Summon"))
            .cloned()
            .collect()
    };
    let (sa, sb, sc) = (spend(&a), spend(&b), spend(&c));
    let flips_phi = a.iter().filter(|p| p.flip_no_phi).count();
    let flips_goal = a.iter().filter(|p| p.flip_no_goal).count();
    // Verdi's obedience test: for each order, how far is the nearest own unit
    // from its target BEFORE the turn vs AFTER — under the directive, and
    // under no directive at all. The control is the point: an order whose
    // target gets closer just as fast without the order was never followed,
    // it was coincided with.
    let size = view.state.settings.size;
    let dist = |state: &crate::states::GameState, target: i32| -> Option<i32> {
        let t = crate::coords::Coords::from_index(target, size);
        state
            .tribes
            .get(&pov)?
            .units
            .iter()
            .map(|u| u.coords.chebyshev_distance_to(&t))
            .min()
    };
    let owned = |state: &crate::states::GameState, target: i32| -> bool {
        state
            .tiles
            .get(&target)
            .map_or(false, |t| t.owner == pov as i32)
    };
    let orders: Vec<String> = picked
        .orders
        .iter()
        .map(|(kind, t)| {
            let f = |x: Option<i32>| x.map(|v| v.to_string()).unwrap_or("null".into());
            format!(
                "{{\"kind\":\"{kind:?}\",\"target\":{t},\"d_pre\":{},\"d_pick\":{},\"d_none\":{},\
\"owned_pre\":{},\"owned_pick\":{}}}",
                f(dist(&view.state, *t)),
                f(dist(&after_pick.state, *t)),
                f(dist(&after_none.state, *t)),
                owned(&view.state, *t),
                owned(&after_pick.state, *t),
            )
        })
        .collect();
    let row = format!(
        "{{\"turn\":{},\"pov\":{},\"diverged\":{},\"plies\":{},\"spend_plies\":{},\
\"overlap_pick_base\":{:.4},\"overlap_pick_none\":{:.4},\
\"spend_overlap_pick_base\":{:.4},\"spend_overlap_pick_none\":{:.4},\
\"flip_no_phi\":{},\"flip_no_goal\":{},\"orders\":[{}]}}\n",
        view.state.settings.turn,
        pov,
        diverged,
        a.len(),
        sa.len(),
        overlap(&a, &b),
        overlap(&a, &c),
        overlap(&sa, &sb),
        overlap(&sa, &sc),
        flips_phi,
        flips_goal,
        orders.join(","),
    );
    use std::io::Write;
    if let Ok(mut fh) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = fh.write_all(row.as_bytes());
    }
}

impl<'a> MacroMctsAgent<'a> {
    pub fn new(evaluator: &'a crate::ai::eval_server::Evaluator, params: MacroParams) -> Self {
        Self {
            evaluator,
            params,
            stance_commit: StanceCommit::default(),
            lane_state: LaneState::default(),
            counters: TurnCounters::default(),
            eco_plan_commit: crate::ai::eco_plan_commit::EcoPlanCommit::default(),
            plan_key: None,
            turn_goal: None,
            divergent_turns: 0,
            planned_turns: 0,
            last_stats: MacroMctsStats::default(),
            belief: None,
            mat_capital_turns: 0,
            mat_units: 0,
            branch_revealed_tiles: 0,
            branch_resource_reveals: 0,
            branch_capital_refutations: 0,
            branch_capital_confirmations: 0,
            branch_village_confirmations: 0,
            branch_capital_materializations: 0,
            branch_village_materializations: 0,
            branch_unit_materializations: 0,
            branch_belief_candidate_nodes: 0,
            branch_belief_candidates: 0,
            class_picks: [0; crate::ai::macro_agent::CANDIDATE_CLASSES],
            belief_repicks: 0,
            last_belief_target: None,
            recent_goals: std::collections::VecDeque::new(),
            intra_strips: 0,
            unit_goals: crate::ai::search::unit_goals::UnitGoalStore::default(),
            micro_carry: None,
            last_micro_root_q: None,
            last_micro_visits: Vec::new(),
            last_root_own_value: None,
        }
    }

    pub fn set_belief(&mut self, belief: crate::ai::belief::BeliefState) {
        self.belief = Some(belief);
    }

    /// The directive committed for the current turn — the goal that actually
    /// drove this ply, for feature painting (Stage 3: recorded features must
    /// carry the goal the agent pursued, not the scripted base).
    pub fn committed_goal(&self) -> Option<&MacroGoal> {
        self.turn_goal.as_ref()
    }

    /// Tier-1 state: the committed lane plus its tenure/budget/score
    /// bookkeeping — the top of the `ply <- order <- playstyle` attribution
    /// chain. The macro agent owns its own `LaneState`; the script
    /// path's copy (arena/self_play) is a different seat's.
    pub fn committed_playstyle(&self) -> &LaneState {
        &self.lane_state
    }

    /// Root value of this turn's committed directive, for the TD bootstrap.
    /// Only meaningful under a NET leaf — a heuristic-leaf Q is an
    /// `evaluate_state` number, and feeding that back into the value target
    /// would train the head toward the evaluator it is supposed to beat.
    pub fn last_root_value(&self) -> Option<f32> {
        match self.params.leaf {
            MacroLeaf::Net | MacroLeaf::NetAsym | MacroLeaf::NetAsymPaint => self.last_stats.root_q,
            MacroLeaf::Heuristic | MacroLeaf::HeuristicV2 => None,
        }
    }

    /// `root_q` with no leaf gate — the tree's backed-up value of the winning
    /// root edge whatever scored the leaves. Telemetry only: `last_root_value`
    /// stays the TD-label path.
    pub fn last_root_q_raw(&self) -> Option<f32> {
        self.last_stats.root_q
    }

    /// This ply's micro-mcts root Q (`tree(V_net)`) -- see
    /// `last_micro_root_q`'s field doc. Fresh every ply (unlike
    /// `last_root_q_raw`, which only updates once per turn), and available
    /// under every macro leaf kind since it is computed independently of
    /// which evaluator scores the macro tree's own leaves.
    pub fn micro_root_q(&self) -> Option<f32> {
        self.last_micro_root_q
    }

    /// This ply's micro-mcts post-search visit distribution -- see
    /// `last_micro_visits`'s field doc. Empty exactly when micro-mcts
    /// didn't run this ply (mirrors `micro_root_q`'s `None` condition).
    pub fn last_micro_visits(&self) -> &[crate::ai::mcts_types::MoveVisit] {
        &self.last_micro_visits
    }

    /// This ply's RAW pre-search value-head output -- see
    /// `last_root_own_value`'s field doc. `None` unless
    /// `POLYFISH_MACRO_ROOT_OWN_VALUE=1`.
    pub fn last_root_own_value(&self) -> Option<f32> {
        self.last_root_own_value
    }

    /// Companion to `SearchAgent::clear_last_root_value` (Gumbel-only today):
    /// a forced-move ply (no search runs at all) must not let a stale value
    /// from the PREVIOUS ply leak through `game.rs`'s unconditional
    /// `last_root_own_value()` read.
    pub fn clear_last_root_own_value(&mut self) {
        self.last_root_own_value = None;
    }

    /// The current turn's root ballot: candidate directives and the tree's
    /// own post-search visit count per candidate, parallel arrays. Available
    /// under every leaf kind (unlike `last_root_value`) — the visit
    /// distribution is real search output regardless of what scored the
    /// leaves. Empty before the first search of the run.
    pub fn last_root_ballot(&self) -> (&[MacroGoal], &[f32]) {
        (
            &self.last_stats.root_candidates,
            &self.last_stats.root_visits,
        )
    }

    pub fn select_move(&mut self, game: &mut Game) -> Option<Box<dyn Move>> {
        let pov = game.state.settings.current_player_turn_id;
        let key = (game.state.settings.turn, pov);
        if self.plan_key != Some(key) {
            // A new turn invalidates any micro-mcts subtree from the last
            // one — it was built off a different goal/lane/state entirely.
            self.micro_carry = None;
            use crate::ai::macro_agent::{BeliefMode, CandidateClass};
            let mut view0 = game.clone_for_mcts(pov);
            if self.params.tree_belief_materialization && self.belief.is_some() {
                macro_belief::BranchBelief::sanitize_fog_view(&mut view0.state, pov);
            }
            let use_world = matches!(
                self.params.belief_mode,
                BeliefMode::World | BeliefMode::Both
            );
            let use_cand = matches!(
                self.params.belief_mode,
                BeliefMode::Candidates | BeliefMode::Both
            );
            if self.params.tree_belief_materialization && !use_world {
                if let Some(belief) = &self.belief {
                    let _ = crate::ai::belief::materialize_branch_units(&mut view0, belief);
                }
            }
            if use_world {
                if let Some(b) = &self.belief {
                    let st = crate::ai::belief::materialize_into(&mut view0, b);
                    if st.capital {
                        self.mat_capital_turns += 1;
                    }
                    self.mat_units += st.ghost_units + st.residual_units;
                }
            }
            let base = commit_macro_goal(
                &view0.state,
                pov,
                &mut self.stance_commit,
                self.counters.tier3_bought,
            );
            // EXP_ELO_100: once per real turn, same gate as everything else
            // here — the Mine-lane scoring signal `rank_view` reads below
            // (real ply AND every simulated rollout that reuses this same
            // committed snapshot) must not go stale mid-turn or recompute
            // per candidate (`enumerate_empire` costs single-digit ms).
            self.eco_plan_commit.update(&view0.state, pov);
            // Tier 1, once per turn: score every lane and commit one. The
            // executor plies below only OBSERVE, so the lane stays the
            // turn's identity instead of drifting ply to ply. In-tree turns
            // inherit this lane rather than re-selecting (v1).
            crate::ai::oracle_macro::observe_lane_state(&view0.state, pov, &mut self.lane_state);
            crate::ai::oracle_macro::select_lane(&view0.state, pov, &mut self.lane_state, None);
            let mut tagged = crate::ai::macro_agent::enumerate_candidates_with_belief(
                &view0.state,
                pov,
                base.clone(),
                self.counters,
                self.params.k,
                if use_cand { self.belief.as_ref() } else { None },
            );
            // EXP_ELO_038 (Verdi spec): the strategist's last picked
            // directives join the ballot — continuity through informed
            // selection, never injection. Orders the evidence has since
            // killed are stripped before the offer; duplicates of candidates
            // already on the ballot vanish.
            for g in self.recent_goals.iter().rev() {
                let mut cand = g.clone();
                cand.orders.retain(|(kind, t)| {
                    *kind != crate::ai::oracle_macro::OrderKind::Expand
                        || !fog_order_dead(&view0.state, *t, pov)
                });
                cand.orders.sort();
                if !tagged.iter().any(|(x, _)| *x == cand) {
                    tagged.push((cand, CandidateClass::Continuation));
                }
            }
            let candidates: Vec<MacroGoal> = tagged.iter().map(|(g, _)| g.clone()).collect();
            let (pick, stats) = if self.params.tree_belief_materialization {
                self.belief.as_ref().map(|belief| {
                    MacroMctsSearch::run_with_belief_world(
                        &view0,
                        pov,
                        candidates.clone(),
                        self.counters,
                        &self.lane_state,
                        &self.params,
                        self.evaluator,
                        belief.clone(),
                    )
                })
            } else {
                None
            }
            .unwrap_or_else(|| {
                MacroMctsSearch::run(
                    &view0,
                    pov,
                    candidates.clone(),
                    self.counters,
                    &self.lane_state,
                    &self.params,
                    self.evaluator,
                )
            });
            self.last_stats = stats;
            self.branch_revealed_tiles += self.last_stats.branch_revealed_tiles;
            self.branch_resource_reveals += self.last_stats.branch_resource_reveals;
            self.branch_capital_refutations += self.last_stats.branch_capital_refutations;
            self.branch_capital_confirmations += self.last_stats.branch_capital_confirmations;
            self.branch_village_confirmations += self.last_stats.branch_village_confirmations;
            self.branch_capital_materializations += self.last_stats.branch_capital_materializations;
            self.branch_village_materializations += self.last_stats.branch_village_materializations;
            self.branch_unit_materializations += self.last_stats.branch_unit_materializations;
            self.branch_belief_candidate_nodes += self.last_stats.branch_belief_candidate_nodes;
            self.branch_belief_candidates += self.last_stats.branch_belief_candidates;
            self.planned_turns += 1;
            if pick != 0 {
                self.divergent_turns += 1;
            }
            if net_candidate_debug() {
                if let Some(idx) = self.last_stats.net_candidate_index {
                    let visits = self.last_stats.root_visits.get(idx).copied().unwrap_or(0.0);
                    eprintln!(
                        "NET_CANDIDATE_DEBUG turn={} pov={pov} offered=1 picked={} visits={visits}",
                        view0.state.settings.turn,
                        (pick == idx) as u8
                    );
                }
            }
            let picked_class = tagged.get(pick).map(|(_, c)| *c);
            if let Some(c) = picked_class {
                self.class_picks[c as usize] += 1;
            }
            // Plan-stability: the same belief fog-target winning consecutive
            // planned turns means units aren't being yanked mid-approach.
            let belief_target = match picked_class {
                Some(CandidateClass::ClaimSafe) | Some(CandidateClass::Contest) => {
                    tagged.get(pick).and_then(|(g, _)| {
                        g.orders
                            .iter()
                            .find(|o| !base.orders.contains(o))
                            .map(|(_, t)| *t)
                    })
                }
                _ => None,
            };
            if belief_target.is_some() && belief_target == self.last_belief_target {
                self.belief_repicks += 1;
            }
            self.last_belief_target = belief_target;
            // EXP_ELO_165: `pick` can index PAST `candidates`' own length
            // when it's the net-synthesized candidate (appended inside
            // `run_with`, never part of this locally-built `candidates`
            // vec) -- `self.last_stats.root_candidates` is the tree's own
            // final ballot (`run_with` copies `root.candidates` into it
            // verbatim, net candidate included), so it's always the correct
            // source of truth for `pick`, unlike the local `candidates` var.
            self.turn_goal = self.last_stats.root_candidates.get(pick).cloned();
            // EXP_ELO_119: a standalone probe's own `commit_macro_goal`
            // reconstruction (fresh StanceCommit/LaneState) does not
            // reliably reproduce this turn's REAL committed goal -- ballot
            // candidates 5-8 alone (EXP_ELO_038 continuations from
            // `self.recent_goals`) have no fresh-recompute equivalent. This
            // is the only ground truth for "what did the real search
            // actually commit to," one line, env-gated, no-op when unset.
            if turn_goal_debug() {
                eprintln!(
                    "TURN_GOAL_DEBUG turn={} pov={pov} pick={pick} goal={:?}",
                    view0.state.settings.turn, self.turn_goal
                );
            }
            paint_probe(
                self.evaluator,
                &view0.state,
                pov,
                &base,
                self.turn_goal.as_ref(),
                pick != 0,
                &self.last_stats,
            );
            if let Some(g) = self.turn_goal.as_ref() {
                tier_probe(
                    &view0,
                    pov,
                    &self.lane_state,
                    self.counters,
                    self.params.lambda,
                    &base,
                    g,
                    pick != 0,
                );
            }
            // EXP_ELO_038: remember what we chose — tomorrow's ballot
            // includes it.
            if let Some(g) = &self.turn_goal {
                self.recent_goals.push_back(g.clone());
                while self.recent_goals.len() > RECENT_GOALS {
                    self.recent_goals.pop_front();
                }
            }
            self.plan_key = Some(key);
        }
        let mut view = game.clone_for_mcts(pov);
        // EXP_ELO_037 rule 1: per-ply belief consumption — this ply's fresh
        // view may have disconfirmed a fog order mid-turn (the directive was
        // the only thing not consuming per-move belief updates). Strip dead
        // fog orders from the LIVE goal now, not at the next plan.
        if let Some(g) = self.turn_goal.as_mut() {
            let before = g.orders.len();
            g.orders.retain(|(kind, t)| {
                *kind != crate::ai::oracle_macro::OrderKind::Expand
                    || !fog_order_dead(&view.state, *t, pov)
            });
            let stripped = before - g.orders.len();
            if stripped > 0 {
                self.intra_strips += stripped as u32;
            }
        }
        let goal = self.turn_goal.clone().unwrap_or_default();
        self.last_root_own_value = macro_root_own_value_enabled()
            .then(|| {
                crate::ai::features::state_to_cpu_features_goal(&view.state, pov, None, Some(&goal))
                    .ok()
                    .and_then(|f| {
                        self.evaluator
                            .evaluate(vec![f])
                            .into_iter()
                            .next()
                            .map(|r| r.0)
                    })
            })
            .flatten();
        let unit_status = crate::ai::search::unit_goals::reconcile_unit_goals(
            &view.state,
            pov,
            &goal,
            &mut self.unit_goals,
        );
        let (mut ranked, net_derived) = crate::ai::search::net_root::rank_view_net_or_cpu(
            &mut view,
            pov,
            &goal,
            &mut self.lane_state,
            &mut self.counters,
            self.params.lambda,
            Some(&self.unit_goals),
            Some(&self.eco_plan_commit),
            self.evaluator,
        );
        let mut pending_micro_carry: Option<(
            serde_json::Value,
            crate::ai::search::micro_mcts::MicroTreeCarry,
        )> = None;
        self.last_micro_root_q = None;
        self.last_micro_visits.clear();
        // Debug traceability (Verdi, Sep 7 2026): root-seed prior vs.
        // post-search visits/Q per candidate, threaded into the
        // POLYFISH_PLY_TRACE dump below. Empty whenever micro-mcts didn't
        // run (params off, or nothing to search).
        let mut micro_child_trace: Vec<crate::ai::search::micro_mcts::MicroChildTrace> = Vec::new();
        if let Some(mut micro_params) = crate::ai::search::micro_mcts::micro_mcts_params() {
            micro_params.c_puct = crate::ai::search::micro_mcts::turn_conditional_c_puct(
                game.state.settings.turn,
                micro_params.c_puct,
            );
            let star_gate =
                crate::ai::oracle_macro::tech_discipline_active(&view.state, pov, &goal);
            let aux = crate::ai::search::goal_aux::compute_goal_aux(
                &view.state,
                pov,
                &goal,
                self.counters.techs_bought,
                self.counters.tier3_bought,
                Some(&self.lane_state),
            );
            let (pick, next_carry, picked_q, child_trace, visit_dist) =
                crate::ai::search::micro_mcts::micro_search_pick(
                    &view,
                    pov,
                    &goal,
                    &ranked,
                    &aux,
                    star_gate,
                    self.evaluator,
                    &micro_params,
                    self.micro_carry.take(),
                    net_derived,
                );
            self.last_micro_root_q = picked_q;
            self.last_micro_visits = visit_dist;
            micro_child_trace = child_trace;
            if let Some(idx) = pick {
                let predicted_key = ranked[idx].1.serialize();
                ranked.swap(0, idx);
                if let Some(carry) = next_carry {
                    pending_micro_carry = Some((predicted_key, carry));
                }
            }
        }
        run_micro_probe(
            self.evaluator,
            &view,
            pov,
            &goal,
            &self.lane_state,
            self.counters,
            self.params.lambda,
            &self.unit_goals,
            Some(&self.eco_plan_commit),
            &ranked,
        );
        if let Some(path) = ply_trace_path() {
            let turn = game.state.settings.turn;
            let candidates: Vec<serde_json::Value> = ranked
                .iter()
                .map(|(score, mv)| {
                    serde_json::json!({
                        "score": score,
                        "move_type": format!("{:?}", mv.move_type()),
                        "move": mv.serialize(),
                    })
                })
                .collect();
            let unit_goals_trace: Vec<serde_json::Value> = view
                .state
                .tribes
                .get(&pov)
                .map(|t| {
                    t.units
                        .iter()
                        .map(|u| {
                            let g = self.unit_goals.active(u.id);
                            serde_json::json!({
                                "unit_id": u.id,
                                "unit_type": format!("{:?}", u.unit_type),
                                "coords": u.coords.idx,
                                "goal": g.map(|g| serde_json::json!({
                                    "kind": format!("{:?}", g.kind),
                                    "target": g.target,
                                })),
                                "status": unit_status.get(&u.id).map(|s| format!("{s:?}")),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            let m = crate::ai::macro_agent::first_true_legal(game, ranked);
            self.micro_carry = pending_micro_carry
                .filter(|(key, _)| *key == m.serialize())
                .map(|(_, carry)| carry);
            dump_ply_decision(
                path,
                turn,
                pov,
                &goal,
                candidates,
                unit_goals_trace,
                m.as_ref(),
                &micro_child_trace,
            );
            self.counters.count(m.as_ref());
            return Some(m);
        }
        let m = crate::ai::macro_agent::first_true_legal(game, ranked);
        self.micro_carry = pending_micro_carry
            .filter(|(key, _)| *key == m.serialize())
            .map(|(_, carry)| carry);
        self.counters.count(m.as_ref());
        Some(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::eval_server::{DummyEvalHandle, Evaluator};
    use crate::ai::oracle_macro::{OrderKind, Stance};

    fn generated_game(seed: i64) -> Game {
        let mut game = Game::new();
        game.state = crate::mapgen::generate(crate::mapgen::MapGenSettings {
            size: crate::types::MapSize::Tiny,
            map_type: crate::types::MapType::Drylands,
            tribes: vec![
                crate::types::TribeType::Imperius,
                crate::types::TribeType::Bardur,
            ],
            seed,
            version: 115,
            symmetric: false,
        });
        game.post_load();
        game
    }

    #[test]
    fn particle_mean_prices_a_rare_payoff_by_its_frequency() {
        let means = mean_particle_q(&[
            vec![Some(1.0), Some(0.3)],
            vec![Some(0.0), Some(0.3)],
            vec![Some(0.0), Some(0.3)],
            vec![Some(0.0), Some(0.3)],
            vec![Some(0.0), Some(0.3)],
        ]);
        assert!((means[0].unwrap() - 0.2).abs() < 1e-6);
        assert_eq!(best_particle_q(&means), 1);
    }

    /// EXP_ELO_036b: the negamax-with-edge-rewards backup, checked against a
    /// hand computation on a prebuilt 4-node chain. A sign error here
    /// silently inverts the shaping incentive at alternating depths.
    /// Chain: n0(pov, r1) → n1(opp, 0) → n2(pov, r2) → n3(opp, frozen v).
    /// Hand: n2.Q = r2−v; n1.Q = v−r2; n0.Q = r1+r2−v. With w=0 (all r=0)
    /// the backup must reduce to the plain negation it replaced.
    #[test]
    fn shaped_backup_matches_hand_computation() {
        let game = generated_game(3);
        let root_turn = game.state.settings.turn;
        let params = MacroParams::default();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let heur =
            |s: &crate::states::GameState, p: PlayerId, _t3: u32| crate::ai::evaluate_state(s, p);
        let mk = |player: PlayerId, shape: f32, frozen: Option<f32>| {
            let mut n = Node::new(
                game.clone(),
                player,
                [TurnCounters::default(); 2],
                Default::default(),
                root_turn,
                1,
                None,
                &heur,
                None,
                None,
            );
            n.candidates = vec![MacroGoal::default()];
            n.children = vec![None];
            n.edge_visits = vec![0.0];
            n.edge_values = vec![0.0];
            n.edge_shape = vec![shape];
            n.edge_frozen = vec![None];
            n.edge_virtual_loss = vec![0.0];
            n.frozen_value = frozen;
            n
        };
        let (r1, r2, v) = (0.3f32, 0.2f32, 0.5f32);
        for (s1, s2, expect_root, expect_n1, expect_n2) in [
            (r1, r2, r1 + r2 - v, v - r2, r2 - v), // shaped
            (0.0, 0.0, -v, v, -v),                 // w=0 regression: plain negation
        ] {
            let mut search = MacroMctsSearch {
                nodes: vec![
                    mk(1, s1, None),
                    mk(2, 0.0, None),
                    mk(1, s2, None),
                    mk(2, 0.0, Some(v)),
                ],
                pov: 1,
                eval: &evaluator,
                leaf: crate::ai::macro_agent::MacroLeaf::Heuristic,
                stats: MacroMctsStats::default(),
            };
            search.nodes[0].children[0] = Some(1);
            search.nodes[1].children[0] = Some(2);
            search.nodes[2].children[0] = Some(3);
            search.simulate(0, root_turn, &params);
            assert!(
                (search.nodes[0].edge_values[0] - expect_root).abs() < 1e-6,
                "root Q {} != {expect_root}",
                search.nodes[0].edge_values[0]
            );
            assert!(
                (search.nodes[1].edge_values[0] - expect_n1).abs() < 1e-6,
                "n1 Q {} != {expect_n1}",
                search.nodes[1].edge_values[0]
            );
            assert!(
                (search.nodes[2].edge_values[0] - expect_n2).abs() < 1e-6,
                "n2 Q {} != {expect_n2}",
                search.nodes[2].edge_values[0]
            );
        }
    }

    /// EXP_ELO_170/171: `own_last_goal: Some` must add exactly one new
    /// candidate (the re-offered goal), never more, never fewer.
    #[test]
    fn node_new_offers_continuation_when_own_last_goal_present() {
        let game = generated_game(11);
        let root_turn = game.state.settings.turn;
        let heur =
            |s: &crate::states::GameState, p: PlayerId, _t3: u32| crate::ai::evaluate_state(s, p);
        let pov = game.state.settings.current_player_turn_id;
        let without = Node::new(
            game.clone(),
            pov,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            4,
            None,
            &heur,
            None,
            None,
        );
        let synthetic = MacroGoal {
            orders: vec![(OrderKind::Attack, 999_999)],
            stance: Stance::Arm,
            save_target: None,
            prepare: None,
        };
        assert!(
            !without.candidates.contains(&synthetic),
            "test setup: synthetic goal must be novel against the real ballot"
        );
        let with = Node::new(
            game.clone(),
            pov,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            4,
            None,
            &heur,
            Some(&synthetic),
            None,
        );
        assert_eq!(with.candidates.len(), without.candidates.len() + 1);
        assert!(with.candidates.contains(&synthetic));
    }

    /// `own_last_goal: None` must be a fully inert no-op -- two `None` calls
    /// on the same state produce byte-identical candidate lists.
    #[test]
    fn node_new_continuation_absent_when_own_last_goal_none() {
        let game = generated_game(11);
        let root_turn = game.state.settings.turn;
        let heur =
            |s: &crate::states::GameState, p: PlayerId, _t3: u32| crate::ai::evaluate_state(s, p);
        let pov = game.state.settings.current_player_turn_id;
        let n1 = Node::new(
            game.clone(),
            pov,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            4,
            None,
            &heur,
            None,
            None,
        );
        let n2 = Node::new(
            game.clone(),
            pov,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            4,
            None,
            &heur,
            None,
            None,
        );
        assert_eq!(n1.candidates, n2.candidates);
    }

    /// Re-offering a goal already on the ballot must not duplicate it.
    #[test]
    fn node_new_continuation_dedupes_against_existing() {
        let game = generated_game(11);
        let root_turn = game.state.settings.turn;
        let heur =
            |s: &crate::states::GameState, p: PlayerId, _t3: u32| crate::ai::evaluate_state(s, p);
        let pov = game.state.settings.current_player_turn_id;
        let without = Node::new(
            game.clone(),
            pov,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            4,
            None,
            &heur,
            None,
            None,
        );
        let dup = without.candidates[0].clone();
        let with = Node::new(
            game.clone(),
            pov,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            4,
            None,
            &heur,
            Some(&dup),
            None,
        );
        assert_eq!(
            with.candidates.len(),
            without.candidates.len(),
            "re-offering an existing candidate must not duplicate it"
        );
    }

    /// EXP_ELO_170/171 end-to-end: `MacroParams::default()` keeps
    /// `tree_continuation` off, and a real 64-sim search with it off must
    /// match a search built from the bare struct default exactly -- the
    /// "off = byte-identical" contract every pre-existing test implicitly
    /// relies on. Enabling it must visibly grow at least one node's own
    /// candidate/edge count somewhere in the tree (cold start guarantees
    /// every edge gets >=1 visit, so a real added candidate anywhere
    /// strictly grows that node's total edge count).
    #[test]
    fn tree_continuation_default_off_is_byte_identical() {
        let game = generated_game(27);
        let pov = game.state.settings.current_player_turn_id;
        let view = game.clone_for_mcts(pov);
        let base = compute_macro_goal(&view.state, pov, 0);
        let cands = enumerate_candidates(&view.state, pov, base, TurnCounters::default(), 4);
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());

        assert!(!MacroParams::default().tree_continuation);

        let params_default = MacroParams {
            k: 4,
            sims: 64,
            leaf: crate::ai::macro_agent::MacroLeaf::Heuristic,
            ..MacroParams::default()
        };
        let total_edges = |params: &MacroParams| -> usize {
            let mut total = 0;
            let _ = MacroMctsSearch::run_with(
                &view,
                pov,
                cands.clone(),
                TurnCounters::default(),
                &LaneState::default(),
                params,
                &evaluator,
                |s| total = s.nodes.iter().map(|n| n.candidates.len()).sum(),
            );
            total
        };
        let off = total_edges(&params_default);
        let explicit_off = total_edges(&MacroParams {
            tree_continuation: false,
            ..params_default
        });
        assert_eq!(
            off, explicit_off,
            "explicit false must match the struct default exactly"
        );

        let on = total_edges(&MacroParams {
            tree_continuation: true,
            ..params_default
        });
        assert!(
            on > off,
            "enabling tree_continuation should grow total candidate count somewhere in a real rollout (off={off}, on={on})"
        );
    }

    #[test]
    fn tree_belief_materialization_is_opt_in_and_branch_local() {
        let game = generated_game(12);
        let pov = game.state.settings.current_player_turn_id;
        let own = game.state.tribes.get(&pov).unwrap().cities[0].idx;
        let view = game.clone_for_mcts(pov);
        let base = compute_macro_goal(&view.state, pov, 0);
        let cands = enumerate_candidates(&view.state, pov, base, TurnCounters::default(), 4);
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let params = MacroParams {
            sims: 16,
            tree_belief_materialization: true,
            ..MacroParams::default()
        };
        let belief = crate::ai::belief::BeliefState::new(11, 2, own, pov, other(pov));
        let mut branch_nodes = 0usize;
        let _ = MacroMctsSearch::run_with_branch_belief(
            &view,
            pov,
            cands,
            TurnCounters::default(),
            &LaneState::default(),
            &params,
            &evaluator,
            Some(belief),
            |search| {
                branch_nodes = search
                    .nodes
                    .iter()
                    .filter(|node| node.branch_belief.is_some())
                    .count();
            },
        );
        assert!(
            branch_nodes > 1,
            "root and simulated children must retain a branch belief world"
        );
    }

    #[test]
    fn belief_particle_ensemble_splits_the_fixed_search_budget() {
        let game = generated_game(12_005);
        let pov = game.state.settings.current_player_turn_id;
        let own = game.state.tribes.get(&pov).unwrap().cities[0].idx;
        let view = game.clone_for_mcts(pov);
        let base = compute_macro_goal(&view.state, pov, 0);
        let candidates = enumerate_candidates(&view.state, pov, base, TurnCounters::default(), 4);
        let params = MacroParams {
            sims: 16,
            tree_belief_materialization: true,
            map_particles: 3,
            ..MacroParams::default()
        };
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let belief = crate::ai::belief::BeliefState::new(11, 2, own, pov, other(pov));
        let (pick, stats) = MacroMctsSearch::run_with_belief_world(
            &view,
            pov,
            candidates,
            TurnCounters::default(),
            &LaneState::default(),
            &params,
            &evaluator,
            belief,
        );
        assert_eq!(stats.effective_map_particles, 3);
        assert_eq!(stats.root_visits.iter().sum::<f32>(), 16.0);
        assert!(pick < stats.root_candidates.len());
    }

    #[test]
    fn branch_belief_promotes_only_synthetic_observations() {
        let game = generated_game(12_003);
        let pov = game.state.settings.current_player_turn_id;
        let own = game.state.tribes.get(&pov).unwrap().cities[0].idx;
        let mut view = game.clone_for_mcts(pov);
        macro_belief::BranchBelief::sanitize_fog_view(&mut view.state, pov);
        let mut branch = macro_belief::BranchBelief::new(
            crate::ai::belief::BeliefState::new(11, 2, own, pov, other(pov)),
            &view.state,
        );
        let support: Vec<i32> = branch
            .capital_posterior()
            .iter()
            .map(|(idx, _)| *idx)
            .filter(|idx| !view.state.tiles.get(idx).unwrap().explorers.contains(&pov))
            .collect();
        assert!(support.len() >= 3);
        let target = *support.last().unwrap();
        branch.force_particle_capital(target);

        for &idx in support.iter().take(support.len() - 1) {
            view.state.settings._sim_explored.entry(pov).or_default().insert(idx);
        }
        let (placed, observed) = branch.materialize_child(&mut view);
        assert_eq!(observed.capital_refuted as usize, support.len() - 1);
        assert!(!placed.capital, "a particle stays hidden until the branch reveals it");

        view.state.settings._sim_explored.entry(pov).or_default().insert(target);
        let (placed, observed) = branch.materialize_child(&mut view);
        assert_eq!(placed.capital_idx, Some(target));
        assert_eq!(observed.capital_confirmed, 1);
        assert!(view.state.tiles.get(&target).unwrap().explorers.contains(&pov));
    }

    #[test]
    fn branch_belief_sanitizer_removes_fogged_capital_and_climate() {
        let game = generated_game(12_004);
        let pov = game.state.settings.current_player_turn_id;
        let mut view = game.clone_for_mcts(pov);
        let fog = view
            .state
            .tiles
            .iter()
            .find(|(_, tile)| !tile.explorers.contains(&pov))
            .map(|(&idx, _)| idx)
            .unwrap();
        let tile = view.state.tiles.get_mut(&fog).unwrap();
        tile.capital_of = other(pov);
        tile.climate = 7;
        macro_belief::BranchBelief::sanitize_fog_view(&mut view.state, pov);
        let tile = view.state.tiles.get(&fog).unwrap();
        assert_eq!(tile.capital_of, 0);
        assert_eq!(tile.climate, 0);
    }

    #[test]
    fn deep_node_uses_its_branch_belief_before_enumerating_candidates() {
        let game = generated_game(12_003);
        let pov = game.state.settings.current_player_turn_id;
        let own = game.state.tribes.get(&pov).unwrap().cities[0].idx;
        let mut view = game.clone_for_mcts(pov);
        macro_belief::BranchBelief::sanitize_fog_view(&mut view.state, pov);
        let branch = macro_belief::BranchBelief::new(
            crate::ai::belief::BeliefState::new(11, 2, own, pov, other(pov)),
            &view.state,
        );
        let root_turn = view.state.settings.turn;
        let heur =
            |s: &crate::states::GameState, p: PlayerId, _t3: u32| crate::ai::evaluate_state(s, p);
        let plain = Node::new(
            view.clone(),
            pov,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            6,
            None,
            &heur,
            None,
            None,
        );
        let belief_aware = Node::new(
            view,
            pov,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            6,
            None,
            &heur,
            None,
            Some(branch),
        );
        assert!(
            belief_aware
                .candidates
                .iter()
                .any(|candidate| !plain.candidates.contains(candidate)),
            "a branch-local posterior must introduce a deep-node directive"
        );
    }

    /// With belief, `enumerate_candidates_with_belief` returns candidates
    /// sorted by `CandidateClass::priority` (claims/attacks over stances) so a
    /// tight `k` keeps actionable directives. Pins the ordering formerly
    /// inlined at the `Node::new` call site, now centralized in the function.
    #[test]
    fn enumerate_with_belief_orders_candidates_by_class_priority() {
        let game = generated_game(12_003);
        let pov = game.state.settings.current_player_turn_id;
        let own = game.state.tribes.get(&pov).unwrap().cities[0].idx;
        let mut view = game.clone_for_mcts(pov);
        macro_belief::BranchBelief::sanitize_fog_view(&mut view.state, pov);
        let branch = macro_belief::BranchBelief::new(
            crate::ai::belief::BeliefState::new(11, 2, own, pov, other(pov)),
            &view.state,
        );
        let base = compute_macro_goal(&view.state, pov, 0);
        let belief = branch.candidate_belief_for(pov);
        let tagged = enumerate_candidates_with_belief(
            &view.state,
            pov,
            base,
            TurnCounters::default(),
            usize::MAX,
            belief,
        );
        assert!(tagged.len() > 1, "belief must expand the candidate set");
        let prios: Vec<u8> = tagged.iter().map(|(_, c)| c.priority()).collect();
        assert!(
            prios.windows(2).all(|w| w[0] <= w[1]),
            "belief output must be priority-sorted: {prios:?}"
        );
        // The edge that motivated the bespoke table: a claim/contest
        // (priority 1/2) outranks a stance (priority 6) when both exist.
        let has_claim = tagged
            .iter()
            .any(|(_, c)| matches!(c, CandidateClass::ClaimSafe | CandidateClass::Contest));
        let has_stance = tagged.iter().any(|(_, c)| *c == CandidateClass::Stance);
        if has_claim && has_stance {
            let claim_pos = tagged
                .iter()
                .position(|(_, c)| matches!(c, CandidateClass::ClaimSafe | CandidateClass::Contest))
                .unwrap();
            let stance_pos = tagged
                .iter()
                .rposition(|(_, c)| *c == CandidateClass::Stance)
                .unwrap();
            assert!(
                claim_pos < stance_pos,
                "claim/contest must outrank stance under belief: {prios:?}"
            );
        }
    }

    /// `Node::new` with belief delegates to `enumerate_candidates_with_belief`
    /// (no bespoke re-sort, no `usize::MAX`-then-truncate divergence). Pins
    /// the consolidation: in-tree and root share one ordering via the function.
    #[test]
    fn node_new_with_belief_matches_enumerate_ordering() {
        let game = generated_game(12_003);
        let pov = game.state.settings.current_player_turn_id;
        let own = game.state.tribes.get(&pov).unwrap().cities[0].idx;
        let mut view = game.clone_for_mcts(pov);
        macro_belief::BranchBelief::sanitize_fog_view(&mut view.state, pov);
        let branch = macro_belief::BranchBelief::new(
            crate::ai::belief::BeliefState::new(11, 2, own, pov, other(pov)),
            &view.state,
        );
        let root_turn = view.state.settings.turn;
        let heur =
            |s: &crate::states::GameState, p: PlayerId, _t3: u32| crate::ai::evaluate_state(s, p);
        let base = compute_macro_goal(&view.state, pov, 0);
        let belief = branch.candidate_belief_for(pov);
        let expected: Vec<MacroGoal> = enumerate_candidates_with_belief(
            &view.state,
            pov,
            base,
            TurnCounters::default(),
            4,
            belief,
        )
        .into_iter()
        .map(|(g, _)| g)
        .collect();
        let node = Node::new(
            view.clone(),
            pov,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            4,
            None,
            &heur,
            None,
            Some(branch),
        );
        assert_eq!(
            node.candidates, expected,
            "Node::new must delegate ordering to enumerate_candidates_with_belief"
        );
    }

    /// Without belief, enumeration keeps natural insertion order (stances
    /// first), NOT priority order. Guards the conditional sort: the unconditioned
    /// path must not be reordered by `priority()`. Conditional on both a stance
    /// and an attack-class being present, to avoid false failures.
    #[test]
    fn enumerate_without_belief_keeps_insertion_order_over_priority() {
        let game = generated_game(12_003);
        let pov = game.state.settings.current_player_turn_id;
        let mut view = game.clone_for_mcts(pov);
        macro_belief::BranchBelief::sanitize_fog_view(&mut view.state, pov);
        let base = compute_macro_goal(&view.state, pov, 0);
        let tagged = enumerate_candidates_with_belief(
            &view.state,
            pov,
            base,
            TurnCounters::default(),
            usize::MAX,
            None,
        );
        let stance_pos = tagged.iter().position(|(_, c)| *c == CandidateClass::Stance);
        let attack_pos = tagged
            .iter()
            .position(|(_, c)| matches!(c, CandidateClass::AttackCapital | CandidateClass::AttackWeakest));
        if let (Some(s), Some(a)) = (stance_pos, attack_pos) {
            assert!(
                s < a,
                "no-belief keeps insertion order: stance@{s} must precede attack@{a}"
            );
        }
    }

    /// EXP_ELO_036b w-dial (q-gap method): root q spread vs shaped-edge
    /// magnitudes at candidate w values, on mid-window scripted states with
    /// belief-conditioned candidates. Run manually:
    ///   cargo test --lib ai::macro_mcts -- --ignored shape_w_dial --nocapture
    #[test]
    #[ignore]
    fn shape_w_dial_probe() {
        use crate::ai::belief::BeliefState;
        use crate::ai::macro_agent::enumerate_candidates_with_belief;
        for seed in [11i64, 12, 13, 14] {
            let mut game = generated_game(9_600_000 + seed);
            // Advance to the belief window.
            let mut lane_state = LaneState::default();
            let mut counters = TurnCounters::default();
            for _ in 0..12 {
                if game.state.settings._game_over {
                    break;
                }
                let player = game.state.settings.current_player_turn_id;
                let goal = compute_macro_goal(&game.state, player, 0);
                if !macro_exec::execute_turn(
                    &mut game,
                    player,
                    &goal,
                    &mut lane_state,
                    &mut counters,
                    1.0,
                ) {
                    break;
                }
            }
            let pov = game.state.settings.current_player_turn_id;
            let opp: PlayerId = if pov == 1 { 2 } else { 1 };
            let own = game
                .state
                .tiles
                .iter()
                .find(|(_, t)| t.capital_of == pov)
                .map(|(&i, _)| i)
                .unwrap_or(24);
            let b = BeliefState::new(11, 2, own, pov, opp);
            let view = game.clone_for_mcts(pov);
            let mut commit = StanceCommit::default();
            let base = commit_macro_goal(&view.state, pov, &mut commit, 0);
            let tagged = enumerate_candidates_with_belief(
                &view.state,
                pov,
                base,
                TurnCounters::default(),
                7,
                Some(&b),
            );
            let cands: Vec<MacroGoal> = tagged.iter().map(|(g, _)| g.clone()).collect();
            let classes: Vec<String> = tagged.iter().map(|(_, c)| format!("{c:?}")).collect();
            for w in [0.0f32, 1e-4, 3e-4, 1e-3] {
                let params = MacroParams {
                    k: 7,
                    sims: 48,
                    shape_w: w,
                    ..MacroParams::default()
                };
                println!(
                    "  seed {seed} t{} w={w}: classes={classes:?}",
                    view.state.settings.turn
                );
                let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
                let (pick, _) = MacroMctsSearch::run_probed(
                    &view,
                    pov,
                    cands.clone(),
                    TurnCounters::default(),
                    &LaneState::default(),
                    &params,
                    &evaluator,
                );
                println!(
                    "    -> pick={pick} [{}]",
                    classes.get(pick).cloned().unwrap_or_default()
                );
            }
        }
    }

    fn spread(v: &[f32]) -> f32 {
        let hi = v.iter().cloned().fold(f32::MIN, f32::max);
        let lo = v.iter().cloned().fold(f32::MAX, f32::min);
        hi - lo
    }

    fn argmax(v: &[f32]) -> usize {
        let mut best = 0;
        for i in 1..v.len() {
            if v[i] > v[best] {
                best = i;
            }
        }
        best
    }

    /// Competition ranking (ties get the average rank), 1-indexed.
    fn ranks(values: &[f32]) -> Vec<f32> {
        let n = values.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap());
        let mut out = vec![0.0f32; n];
        let mut i = 0;
        while i < n {
            let mut j = i;
            while j + 1 < n && (values[idx[j + 1]] - values[idx[i]]).abs() < 1e-9 {
                j += 1;
            }
            let avg_rank = ((i + j) as f32 / 2.0) + 1.0;
            for &k in &idx[i..=j] {
                out[k] = avg_rank;
            }
            i = j + 1;
        }
        out
    }

    /// `NaN` when either side has zero rank-variance (every candidate tied) --
    /// undefined, not zero; callers must branch on `is_finite()`.
    fn spearman(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        if n < 2 {
            return f32::NAN;
        }
        let ra = ranks(a);
        let rb = ranks(b);
        let mean_a: f32 = ra.iter().sum::<f32>() / n as f32;
        let mean_b: f32 = rb.iter().sum::<f32>() / n as f32;
        let mut cov = 0.0f32;
        let mut var_a = 0.0f32;
        let mut var_b = 0.0f32;
        for i in 0..n {
            let da = ra[i] - mean_a;
            let db = rb[i] - mean_b;
            cov += da * db;
            var_a += da * da;
            var_b += db * db;
        }
        if var_a <= 1e-9 || var_b <= 1e-9 {
            return f32::NAN;
        }
        cov / (var_a.sqrt() * var_b.sqrt())
    }

    /// EXP_ELO_167: does `evaluate_state_v2` actually reorder root candidates
    /// differently from `evaluate_state`, or does EXP_ELO_166's flat arena
    /// result trace to a discrimination ceiling -- siblings that differ by
    /// one turn's directive read as near-identical under both evaluators, so
    /// no leaf rewrite of this shape can move the tree's pick? Pure dump, no
    /// training, no arena run: layer (a) evaluates each candidate's one-turn
    /// successor state directly (no search at all); layer (b) reads the same
    /// comparison after a full 64-sim search at EXP_ELO_166's own config
    /// (shape_w=0, root_prior_w=0 -- `MacroParams::default()`). A separate
    /// shape_w=1 pass reads `Node::edge_shape` (deterministic, set once per
    /// edge -- see `expand_execute`) to size Δφ against the leaf-driven
    /// spread. See `hypothesis_driven_improvements.md` for the registered
    /// entry and decision rule.
    ///
    /// Run manually:
    ///   cargo test --lib ai::macro_mcts -- --ignored leaf_v2_discrimination_probe --nocapture
    #[test]
    #[ignore]
    fn leaf_v2_discrimination_probe() {
        use crate::ai::evaluator::oracle_v2::eco_potential;

        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let seeds: [i64; 20] = [
            201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217,
            218, 219, 220,
        ];
        let checkpoint_turns: [i32; 5] = [5, 10, 15, 20, 25];

        let mut n_states = 0usize;
        let mut n_skipped_lt2_cands = 0usize;

        let mut spearman_a = Vec::new();
        let mut top1_agree_a = 0usize;
        let mut exact_agree_a = 0usize;
        let mut degenerate_v1_a = 0usize;
        let mut eco_spreads = Vec::new();
        let mut v1_spreads_a = Vec::new();
        let mut v2_spreads_a = Vec::new();

        let mut spearman_b = Vec::new();
        let mut top1_agree_b = 0usize;
        let mut exact_agree_b = 0usize;
        let mut q_spreads_b = Vec::new();
        let mut max_depths = Vec::new();

        let mut shape_spreads = Vec::new();

        for &seed in &seeds {
            let mut game = generated_game(seed);
            let mut lane_state = LaneState::default();
            let mut counters = TurnCounters::default();
            let mut sampled_turns: std::collections::HashSet<i32> = Default::default();
            for _ in 0..80 {
                if game.state.settings._game_over {
                    break;
                }
                let turn = game.state.settings.turn;
                let player = game.state.settings.current_player_turn_id;

                if checkpoint_turns.contains(&turn) && sampled_turns.insert(turn) {
                    let pov = player;
                    let view = game.clone_for_mcts(pov);
                    let base = compute_macro_goal(&view.state, pov, 0);
                    let cands =
                        enumerate_candidates(&view.state, pov, base, TurnCounters::default(), 4);

                    if cands.len() < 2 {
                        n_skipped_lt2_cands += 1;
                    } else {
                        n_states += 1;

                        // Layer (a): one ply per candidate, no search.
                        let mut v1a = Vec::new();
                        let mut v2a = Vec::new();
                        let mut ecoa = Vec::new();
                        for cand in &cands {
                            let mut sim = view.clone();
                            let mut ls = LaneState::default();
                            let mut ct = TurnCounters::default();
                            if macro_exec::execute_turn(&mut sim, pov, cand, &mut ls, &mut ct, 1.0)
                            {
                                v1a.push(crate::ai::evaluate_state(&sim.state, pov));
                                v2a.push(crate::ai::evaluate_state_v2(&sim.state, pov));
                                ecoa.push(eco_potential(&sim.state, pov));
                            }
                        }
                        if v1a.len() >= 2 {
                            let rho = spearman(&v1a, &v2a);
                            if rho.is_finite() {
                                spearman_a.push(rho);
                            } else {
                                degenerate_v1_a += 1;
                            }
                            if argmax(&v1a) == argmax(&v2a) {
                                top1_agree_a += 1;
                            }
                            if ranks(&v1a) == ranks(&v2a) {
                                exact_agree_a += 1;
                            }
                            eco_spreads.push(spread(&ecoa));
                            v1_spreads_a.push(spread(&v1a));
                            v2_spreads_a.push(spread(&v2a));
                        }

                        // Layer (b): full 64-sim search, EXP_ELO_166's own
                        // config (shape_w=0, root_prior_w=0).
                        let mut qb: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
                        for (li, leaf) in [MacroLeaf::Heuristic, MacroLeaf::HeuristicV2]
                            .into_iter()
                            .enumerate()
                        {
                            let params = MacroParams {
                                k: 4,
                                sims: 64,
                                shape_w: 0.0,
                                leaf,
                                ..MacroParams::default()
                            };
                            let mut per_edge = Vec::new();
                            let (_pick, stats) = MacroMctsSearch::run_with(
                                &view,
                                pov,
                                cands.clone(),
                                TurnCounters::default(),
                                &LaneState::default(),
                                &params,
                                &evaluator,
                                |s| {
                                    let root = &s.nodes[0];
                                    for i in 0..root.candidates.len() {
                                        let q = if root.edge_visits[i] > 0.0 {
                                            root.edge_values[i] / root.edge_visits[i]
                                        } else {
                                            f32::NAN
                                        };
                                        per_edge.push(q);
                                    }
                                },
                            );
                            max_depths.push(stats.max_depth);
                            qb[li] = per_edge;
                        }
                        if qb[0].len() >= 2
                            && qb[0].iter().all(|v| v.is_finite())
                            && qb[1].iter().all(|v| v.is_finite())
                        {
                            let rho = spearman(&qb[0], &qb[1]);
                            if rho.is_finite() {
                                spearman_b.push(rho);
                            }
                            if argmax(&qb[0]) == argmax(&qb[1]) {
                                top1_agree_b += 1;
                            }
                            if ranks(&qb[0]) == ranks(&qb[1]) {
                                exact_agree_b += 1;
                            }
                            q_spreads_b.push(spread(&qb[0]));
                            q_spreads_b.push(spread(&qb[1]));
                        }

                        // Diagnostic #2: Δφ spread at shape_w=1 (production
                        // GOAL_W_TREE), leaf-independent.
                        {
                            let params = MacroParams {
                                k: 4,
                                sims: 64,
                                shape_w: 1.0,
                                leaf: MacroLeaf::Heuristic,
                                ..MacroParams::default()
                            };
                            let mut shapes = Vec::new();
                            let _ = MacroMctsSearch::run_with(
                                &view,
                                pov,
                                cands.clone(),
                                TurnCounters::default(),
                                &LaneState::default(),
                                &params,
                                &evaluator,
                                |s| {
                                    let root = &s.nodes[0];
                                    shapes.extend_from_slice(&root.edge_shape);
                                },
                            );
                            shape_spreads.push(spread(&shapes));
                        }
                    }
                }

                let goal = compute_macro_goal(&game.state, player, 0);
                if !macro_exec::execute_turn(
                    &mut game,
                    player,
                    &goal,
                    &mut lane_state,
                    &mut counters,
                    1.0,
                ) {
                    break;
                }
            }
        }

        fn mean(v: &[f32]) -> f32 {
            if v.is_empty() {
                f32::NAN
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        }
        fn median(v: &[f32]) -> f32 {
            if v.is_empty() {
                return f32::NAN;
            }
            let mut s = v.to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[s.len() / 2]
        }

        println!("=== EXP_ELO_167 leaf discrimination probe ===");
        println!("states sampled: {n_states} (skipped <2 candidates: {n_skipped_lt2_cands})");
        println!(
            "layer (a) direct, no search -- n={}, degenerate v1 (zero rank-variance): {}",
            spearman_a.len() + degenerate_v1_a,
            degenerate_v1_a
        );
        println!(
            "  spearman(v1,v2): mean={:.4} median={:.4}",
            mean(&spearman_a),
            median(&spearman_a)
        );
        println!(
            "  top-1 agreement: {}/{} ({:.1}%)  exact-ordering agreement: {}/{} ({:.1}%)",
            top1_agree_a,
            n_states,
            100.0 * top1_agree_a as f32 / n_states.max(1) as f32,
            exact_agree_a,
            n_states,
            100.0 * exact_agree_a as f32 / n_states.max(1) as f32
        );
        println!(
            "  sibling spread (max-min): v1={:.5} v2={:.5} eco_potential={:.5} (mean across states)",
            mean(&v1_spreads_a),
            mean(&v2_spreads_a),
            mean(&eco_spreads)
        );

        println!(
            "layer (b) after 64-sim search, shape_w=0 -- n={}",
            spearman_b.len()
        );
        println!(
            "  spearman(v1,v2) backed-up Q: mean={:.4} median={:.4}",
            mean(&spearman_b),
            median(&spearman_b)
        );
        println!(
            "  top-1 agreement: {}/{} ({:.1}%)  exact-ordering agreement: {}/{} ({:.1}%)",
            top1_agree_b,
            n_states,
            100.0 * top1_agree_b as f32 / n_states.max(1) as f32,
            exact_agree_b,
            n_states,
            100.0 * exact_agree_b as f32 / n_states.max(1) as f32
        );
        println!(
            "  backed-up Q spread (max-min), mean across (state,leaf): {:.5}",
            mean(&q_spreads_b)
        );
        println!(
            "  max_depth reached: mean={:.2} median={:.2}",
            mean(&max_depths.iter().map(|&d| d as f32).collect::<Vec<_>>()),
            median(&max_depths.iter().map(|&d| d as f32).collect::<Vec<_>>())
        );

        println!(
            "diagnostic #2: Δφ spread at shape_w=1, mean across states = {:.5}  (vs layer-b Q spread mean = {:.5})",
            mean(&shape_spreads),
            mean(&q_spreads_b)
        );
    }

    /// EXP_ELO_167 follow-up (Verdi's "double click" on why siblings tie):
    /// are root candidates mostly stance-only relabelings of the SAME
    /// `orders` (per `enumerate_candidates_with_belief`'s own construction --
    /// the Grow/Arm/Save variants clone `base.orders` verbatim, only
    /// `prepare`/belief-conditioned candidates ever add a different order),
    /// or genuinely different target-tile plans? Classifies every root
    /// candidate PAIR by whether their (sorted) `orders` are identical, then
    /// reports v1's tie rate separately for same-orders pairs vs
    /// different-orders pairs -- no search, direct one-ply evaluation only
    /// (same layer-(a) methodology as `leaf_v2_discrimination_probe`, which
    /// that entry's own correction confirmed is unaffected by the
    /// `Evaluator::Dummy` caveat). See `hypothesis_driven_improvements.md`.
    ///
    /// Run manually:
    ///   cargo test --lib ai::macro_mcts -- --ignored root_candidate_orthogonality_probe --nocapture
    #[test]
    #[ignore]
    fn root_candidate_orthogonality_probe() {
        let seeds: [i64; 20] = [
            201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217,
            218, 219, 220,
        ];
        let checkpoint_turns: [i32; 5] = [5, 10, 15, 20, 25];
        const TIE_EPS: f32 = 1e-6;

        let mut n_states = 0usize;
        let mut same_orders_candidates = 0usize; // candidates whose orders == base's
        let mut diff_orders_candidates = 0usize;
        let mut total_candidates = 0usize;

        let mut same_pairs = 0usize;
        let mut same_pairs_tied = 0usize;
        let mut diff_pairs = 0usize;
        let mut diff_pairs_tied = 0usize;
        let mut diff_pair_gaps: Vec<f32> = Vec::new(); // |Δv1| for different-orders pairs only

        for &seed in &seeds {
            let mut game = generated_game(seed);
            let mut lane_state = LaneState::default();
            let mut counters = TurnCounters::default();
            let mut sampled_turns: std::collections::HashSet<i32> = Default::default();
            for _ in 0..80 {
                if game.state.settings._game_over {
                    break;
                }
                let turn = game.state.settings.turn;
                let player = game.state.settings.current_player_turn_id;

                if checkpoint_turns.contains(&turn) && sampled_turns.insert(turn) {
                    let pov = player;
                    let view = game.clone_for_mcts(pov);
                    let base = compute_macro_goal(&view.state, pov, 0);
                    let mut base_orders = base.orders.clone();
                    base_orders.sort();
                    let cands =
                        enumerate_candidates(&view.state, pov, base, TurnCounters::default(), 6);

                    if cands.len() >= 2 {
                        n_states += 1;
                        total_candidates += cands.len();

                        if n_states <= 3 {
                            println!(
                                "--- example state {n_states}: seed {seed} turn {turn} pov {pov} ---"
                            );
                            println!(
                                "  base: stance={:?} orders={:?}",
                                cands[0].stance, cands[0].orders
                            );
                            for (i, c) in cands.iter().enumerate().skip(1) {
                                println!(
                                    "  cand[{i}]: stance={:?} orders={:?}",
                                    c.stance, c.orders
                                );
                            }
                        }

                        let mut orders_v1: Vec<(Vec<(OrderKind, i32)>, f32)> = Vec::new();
                        for cand in &cands {
                            let mut ord = cand.orders.clone();
                            ord.sort();
                            if ord == base_orders {
                                same_orders_candidates += 1;
                            } else {
                                diff_orders_candidates += 1;
                            }
                            let mut sim = view.clone();
                            let mut ls = LaneState::default();
                            let mut ct = TurnCounters::default();
                            if macro_exec::execute_turn(&mut sim, pov, cand, &mut ls, &mut ct, 1.0)
                            {
                                let v1 = crate::ai::evaluate_state(&sim.state, pov);
                                orders_v1.push((ord, v1));
                            }
                        }

                        for i in 0..orders_v1.len() {
                            for j in (i + 1)..orders_v1.len() {
                                let gap = (orders_v1[i].1 - orders_v1[j].1).abs();
                                if orders_v1[i].0 == orders_v1[j].0 {
                                    same_pairs += 1;
                                    if gap < TIE_EPS {
                                        same_pairs_tied += 1;
                                    }
                                } else {
                                    diff_pairs += 1;
                                    diff_pair_gaps.push(gap);
                                    if gap < TIE_EPS {
                                        diff_pairs_tied += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                let goal = compute_macro_goal(&game.state, player, 0);
                if !macro_exec::execute_turn(
                    &mut game,
                    player,
                    &goal,
                    &mut lane_state,
                    &mut counters,
                    1.0,
                ) {
                    break;
                }
            }
        }

        fn mean(v: &[f32]) -> f32 {
            if v.is_empty() {
                f32::NAN
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        }
        fn median(v: &[f32]) -> f32 {
            if v.is_empty() {
                return f32::NAN;
            }
            let mut s = v.to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[s.len() / 2]
        }

        println!("=== root candidate orthogonality probe ===");
        println!(
            "states sampled: {n_states}, total candidates: {total_candidates} (avg {:.2}/state)",
            total_candidates as f32 / n_states.max(1) as f32
        );
        println!(
            "candidates with orders == base's orders (stance-only relabel): {same_orders_candidates}/{total_candidates} ({:.1}%)",
            100.0 * same_orders_candidates as f32 / total_candidates.max(1) as f32
        );
        println!(
            "candidates with genuinely different orders: {diff_orders_candidates}/{total_candidates} ({:.1}%)",
            100.0 * diff_orders_candidates as f32 / total_candidates.max(1) as f32
        );
        println!(
            "same-orders pairs (stance-only vs stance-only or vs base): {same_pairs}, tied (|Δv1|<{TIE_EPS}): {same_pairs_tied} ({:.1}%)",
            100.0 * same_pairs_tied as f32 / same_pairs.max(1) as f32
        );
        println!(
            "different-orders pairs (genuinely different plans): {diff_pairs}, tied (|Δv1|<{TIE_EPS}): {diff_pairs_tied} ({:.1}%)",
            100.0 * diff_pairs_tied as f32 / diff_pairs.max(1) as f32
        );
        println!(
            "different-orders pair |Δv1|: mean={:.5} median={:.5}",
            mean(&diff_pair_gaps),
            median(&diff_pair_gaps)
        );
    }

    /// EXP_ELO_168 follow-up (Verdi, in chat): (a) for same-orders (stance-
    /// only) pairs that tie at one ply, are the underlying resulting states
    /// actually IDENTICAL (stance had literally nothing to bite on this
    /// turn) or just coincidentally evaluator-equal? (b) does that tie rate
    /// survive going 2 full rounds deep -- matching 167's own measured
    /// search depth (max_depth mean 3.33/median 4 turn-boundaries) -- or
    /// does the divergence show up once the opponent responds and the root
    /// player gets a second turn? Opponent response and the root's own
    /// second turn both use the SAME scripted default goal in every
    /// candidate's branch, so any divergence between branches is
    /// attributable only to the root candidate's own first-turn choice, not
    /// to extra branching. No search, no evaluator dependency (same
    /// deterministic `macro_exec::execute_turn` path as layer (a)).
    ///
    /// Run manually:
    ///   cargo test --lib ai::macro_mcts -- --ignored same_orders_tie_persistence_probe --nocapture
    #[test]
    #[ignore]
    fn same_orders_tie_persistence_probe() {
        let seeds: [i64; 20] = [
            201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217,
            218, 219, 220,
        ];
        let checkpoint_turns: [i32; 5] = [5, 10, 15, 20, 25];
        const TIE_EPS: f32 = 1e-6;

        let mut same_pairs_1ply = 0usize;
        let mut same_pairs_1ply_tied = 0usize;
        let mut same_pairs_1ply_tied_identical_state = 0usize; // stars/units/cities all match too

        let mut same_pairs_4deep = 0usize;
        let mut same_pairs_4deep_tied = 0usize;
        let mut same_pair_4deep_gaps: Vec<f32> = Vec::new();

        for &seed in &seeds {
            let mut game = generated_game(seed);
            let mut lane_state = LaneState::default();
            let mut counters = TurnCounters::default();
            let mut sampled_turns: std::collections::HashSet<i32> = Default::default();
            for _ in 0..80 {
                if game.state.settings._game_over {
                    break;
                }
                let turn = game.state.settings.turn;
                let player = game.state.settings.current_player_turn_id;

                if checkpoint_turns.contains(&turn) && sampled_turns.insert(turn) {
                    let pov = player;
                    let view = game.clone_for_mcts(pov);
                    let base = compute_macro_goal(&view.state, pov, 0);
                    let mut base_orders = base.orders.clone();
                    base_orders.sort();
                    let cands =
                        enumerate_candidates(&view.state, pov, base, TurnCounters::default(), 6);

                    // Same-orders candidates only (stance-only relabels of the base).
                    let same_orders_cands: Vec<&MacroGoal> = cands
                        .iter()
                        .filter(|c| {
                            let mut o = c.orders.clone();
                            o.sort();
                            o == base_orders
                        })
                        .collect();

                    if same_orders_cands.len() >= 2 {
                        // One ply (layer a, as before) + state fingerprint.
                        let mut one_ply: Vec<(f32, i32, usize, usize)> = Vec::new(); // (v1, stars, units, cities)
                        for cand in &same_orders_cands {
                            let mut sim = view.clone();
                            let mut ls = LaneState::default();
                            let mut ct = TurnCounters::default();
                            if macro_exec::execute_turn(&mut sim, pov, cand, &mut ls, &mut ct, 1.0)
                            {
                                let v1 = crate::ai::evaluate_state(&sim.state, pov);
                                let t = sim.state.tribes.get(&pov);
                                let stars = t.map(|t| t.stars).unwrap_or(-1);
                                let units = t.map(|t| t.units.len()).unwrap_or(0);
                                let cities = t.map(|t| t.cities.len()).unwrap_or(0);
                                one_ply.push((v1, stars, units, cities));
                            }
                        }
                        for i in 0..one_ply.len() {
                            for j in (i + 1)..one_ply.len() {
                                same_pairs_1ply += 1;
                                let (v1i, si, ui, ci) = one_ply[i];
                                let (v1j, sj, uj, cj) = one_ply[j];
                                if (v1i - v1j).abs() < TIE_EPS {
                                    same_pairs_1ply_tied += 1;
                                    if si == sj && ui == uj && ci == cj {
                                        same_pairs_1ply_tied_identical_state += 1;
                                    }
                                }
                            }
                        }

                        // 4 turn-boundaries deep: candidate turn -> opponent
                        // response -> root's own 2nd turn -> opponent's 2nd
                        // response, opponent/2nd-turn always scripted-default.
                        let opp = other(pov);
                        let mut deep_v1: Vec<f32> = Vec::new();
                        for cand in &same_orders_cands {
                            let mut sim = view.clone();
                            let mut ls = LaneState::default();
                            let mut ct = TurnCounters::default();
                            let mut ok = macro_exec::execute_turn(
                                &mut sim, pov, cand, &mut ls, &mut ct, 1.0,
                            );
                            if ok && !sim.state.settings._game_over {
                                let og = compute_macro_goal(&sim.state, opp, 0);
                                let mut ols = LaneState::default();
                                let mut oct = TurnCounters::default();
                                ok = macro_exec::execute_turn(
                                    &mut sim, opp, &og, &mut ols, &mut oct, 1.0,
                                );
                            }
                            if ok && !sim.state.settings._game_over {
                                let g2 = compute_macro_goal(&sim.state, pov, ct.tier3_bought);
                                ok = macro_exec::execute_turn(
                                    &mut sim, pov, &g2, &mut ls, &mut ct, 1.0,
                                );
                            }
                            if ok && !sim.state.settings._game_over {
                                let og2 = compute_macro_goal(&sim.state, opp, 0);
                                let mut ols2 = LaneState::default();
                                let mut oct2 = TurnCounters::default();
                                ok = macro_exec::execute_turn(
                                    &mut sim, opp, &og2, &mut ols2, &mut oct2, 1.0,
                                );
                            }
                            if ok {
                                deep_v1.push(crate::ai::evaluate_state(&sim.state, pov));
                            }
                        }
                        for i in 0..deep_v1.len() {
                            for j in (i + 1)..deep_v1.len() {
                                same_pairs_4deep += 1;
                                let gap = (deep_v1[i] - deep_v1[j]).abs();
                                same_pair_4deep_gaps.push(gap);
                                if gap < TIE_EPS {
                                    same_pairs_4deep_tied += 1;
                                }
                            }
                        }
                    }
                }

                let goal = compute_macro_goal(&game.state, player, 0);
                if !macro_exec::execute_turn(
                    &mut game,
                    player,
                    &goal,
                    &mut lane_state,
                    &mut counters,
                    1.0,
                ) {
                    break;
                }
            }
        }

        fn mean(v: &[f32]) -> f32 {
            if v.is_empty() {
                f32::NAN
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        }
        fn median(v: &[f32]) -> f32 {
            if v.is_empty() {
                return f32::NAN;
            }
            let mut s = v.to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[s.len() / 2]
        }

        println!("=== same-orders tie persistence probe ===");
        println!(
            "1-ply: {same_pairs_1ply} same-orders pairs, tied={same_pairs_1ply_tied} ({:.1}%), of those ALSO stars/units/cities-identical={same_pairs_1ply_tied_identical_state} ({:.1}% of tied)",
            100.0 * same_pairs_1ply_tied as f32 / same_pairs_1ply.max(1) as f32,
            100.0 * same_pairs_1ply_tied_identical_state as f32
                / same_pairs_1ply_tied.max(1) as f32
        );
        println!(
            "4-turn-boundaries deep (2 full rounds): {same_pairs_4deep} same-orders pairs, tied={same_pairs_4deep_tied} ({:.1}%)",
            100.0 * same_pairs_4deep_tied as f32 / same_pairs_4deep.max(1) as f32
        );
        println!(
            "4-deep |Δv1|: mean={:.5} median={:.5}",
            mean(&same_pair_4deep_gaps),
            median(&same_pair_4deep_gaps)
        );
    }

    /// EXP_ELO_169 follow-up (Verdi, in chat): does going a 3rd full round
    /// deep (6 turn-boundaries) -- still same-scripted-opponent methodology,
    /// same caveat as 169 (opponent reacts to each branch's OWN state via a
    /// fresh `compute_macro_goal` call, but it's one deterministic pick, not
    /// real adversarial search) -- show the tie rate "definitively" resolve?
    /// Tracks the SAME same-orders candidate pairs across one continuous
    /// trajectory, reading the tie status at 1 ply, 2, 4, 6, and 8
    /// turn-boundaries (8 = `TURN_DEPTH_CAP`, the real ceiling this backend
    /// ever freezes a leaf at), instead of three separate re-simulated
    /// depths, so the trend is directly comparable point to point.
    ///
    /// Run manually:
    ///   cargo test --lib ai::macro_mcts -- --ignored same_orders_tie_depth_sweep_probe --nocapture
    #[test]
    #[ignore]
    fn same_orders_tie_depth_sweep_probe() {
        let seeds: [i64; 20] = [
            201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217,
            218, 219, 220,
        ];
        let checkpoint_turns: [i32; 5] = [5, 10, 15, 20, 25];
        const TIE_EPS: f32 = 1e-6;
        const READ_AT: [usize; 5] = [1, 2, 4, 6, 8]; // turn-boundaries

        // Per read-depth: (pairs, tied, gaps).
        let mut pairs = [0usize; 5];
        let mut tied = [0usize; 5];
        let mut gaps: [Vec<f32>; 5] = Default::default();

        for &seed in &seeds {
            let mut game = generated_game(seed);
            let mut lane_state = LaneState::default();
            let mut counters = TurnCounters::default();
            let mut sampled_turns: std::collections::HashSet<i32> = Default::default();
            for _ in 0..80 {
                if game.state.settings._game_over {
                    break;
                }
                let turn = game.state.settings.turn;
                let player = game.state.settings.current_player_turn_id;

                if checkpoint_turns.contains(&turn) && sampled_turns.insert(turn) {
                    let pov = player;
                    let view = game.clone_for_mcts(pov);
                    let base = compute_macro_goal(&view.state, pov, 0);
                    let mut base_orders = base.orders.clone();
                    base_orders.sort();
                    let cands =
                        enumerate_candidates(&view.state, pov, base, TurnCounters::default(), 6);
                    let same_orders_cands: Vec<&MacroGoal> = cands
                        .iter()
                        .filter(|c| {
                            let mut o = c.orders.clone();
                            o.sort();
                            o == base_orders
                        })
                        .collect();

                    if same_orders_cands.len() >= 2 {
                        let opp = other(pov);
                        // v1_at[k] = per-candidate v1 read at READ_AT[k] boundaries.
                        let mut v1_at: [Vec<f32>; 5] = Default::default();

                        for cand in &same_orders_cands {
                            let mut sim = view.clone();
                            let mut ls = LaneState::default();
                            let mut ct = TurnCounters::default();
                            // boundary 1: the candidate's own turn.
                            let mut alive = macro_exec::execute_turn(
                                &mut sim, pov, cand, &mut ls, &mut ct, 1.0,
                            );
                            let mut boundary = 1usize;
                            if let Some(k) = READ_AT.iter().position(|&r| r == boundary) {
                                v1_at[k].push(crate::ai::evaluate_state(&sim.state, pov));
                            }
                            while alive && boundary < 8 && !sim.state.settings._game_over {
                                let next_boundary = boundary + 1;
                                // odd boundaries = pov's turn, even = opp's response
                                // (boundary 1 was pov's, so boundary 2 is opp's next).
                                let acting_is_pov = next_boundary % 2 == 1;
                                if acting_is_pov {
                                    let g = compute_macro_goal(&sim.state, pov, ct.tier3_bought);
                                    alive = macro_exec::execute_turn(
                                        &mut sim, pov, &g, &mut ls, &mut ct, 1.0,
                                    );
                                } else {
                                    let g = compute_macro_goal(&sim.state, opp, 0);
                                    let mut ols = LaneState::default();
                                    let mut oct = TurnCounters::default();
                                    alive = macro_exec::execute_turn(
                                        &mut sim, opp, &g, &mut ols, &mut oct, 1.0,
                                    );
                                }
                                boundary = next_boundary;
                                if let Some(k) = READ_AT.iter().position(|&r| r == boundary) {
                                    v1_at[k].push(crate::ai::evaluate_state(&sim.state, pov));
                                }
                            }
                        }

                        for (k, vs) in v1_at.iter().enumerate() {
                            for i in 0..vs.len() {
                                for j in (i + 1)..vs.len() {
                                    pairs[k] += 1;
                                    let gap = (vs[i] - vs[j]).abs();
                                    gaps[k].push(gap);
                                    if gap < TIE_EPS {
                                        tied[k] += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                let goal = compute_macro_goal(&game.state, player, 0);
                if !macro_exec::execute_turn(
                    &mut game,
                    player,
                    &goal,
                    &mut lane_state,
                    &mut counters,
                    1.0,
                ) {
                    break;
                }
            }
        }

        fn mean(v: &[f32]) -> f32 {
            if v.is_empty() {
                f32::NAN
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        }

        println!("=== same-orders tie depth sweep (TURN_DEPTH_CAP=8 is the real ceiling) ===");
        for (k, &depth) in READ_AT.iter().enumerate() {
            println!(
                "  {depth} boundaries ({:.1} rounds): pairs={} tied={} ({:.1}%) mean|Δv1|={:.5}",
                depth as f32 / 2.0,
                pairs[k],
                tied[k],
                100.0 * tied[k] as f32 / pairs[k].max(1) as f32,
                mean(&gaps[k])
            );
        }
    }

    /// Negamax correctness depends on this: evaluate_state must be
    /// antisymmetric in a 2-player game, including after several executed
    /// turns of drift.
    #[test]
    fn evaluate_state_is_antisymmetric() {
        for seed in 0..4i64 {
            let game = generated_game(seed);
            let pov = game.state.settings.current_player_turn_id;
            let mut sim = game.clone_for_mcts(pov);
            for _ in 0..6 {
                let s = evaluate_asym(&sim.state);
                assert!(s < 1e-4, "seed {seed}: antisymmetry violated by {s}");
                if sim.state.settings._game_over {
                    break;
                }
                let player = sim.state.settings.current_player_turn_id;
                let goal = compute_macro_goal(&sim.state, player, 0);
                let mut lane_state = LaneState::default();
                let mut counters = TurnCounters::default();
                if !macro_exec::execute_turn(
                    &mut sim,
                    player,
                    &goal,
                    &mut lane_state,
                    &mut counters,
                    1.0,
                ) {
                    break;
                }
            }
        }
    }

    fn evaluate_asym(state: &GameState) -> f32 {
        (crate::ai::evaluate_state(state, 1) + crate::ai::evaluate_state(state, 2)).abs()
    }

    // NOTE (Phase A of the value-target rework): `evaluate_gamestate` is
    // NOT antisymmetric across an elimination -- the dead POV reads -1.0
    // but the survivor reads their own absolute `evaluate_player` score,
    // not +1.0. Confirmed this is not a fixable oversight but an inherent
    // ambiguity: `GameState.tribes` missing an entry means "this player was
    // eliminated" in a real 2-player game AND "no such player was ever
    // created" in a single-tribe sandbox evaluation (see
    // tests/preview_evaluator.rs, which depends on the latter reading and
    // broke under an attempted fix that assumed the former). Not resolved
    // here -- `evaluate_state_v2` inherits the identical structure and the
    // identical limitation, so this is not a regression relative to v1.

    #[test]
    fn tree_goes_deeper_than_the_root() {
        for seed in 0..4i64 {
            let game = generated_game(seed);
            let pov = game.state.settings.current_player_turn_id;
            let view = game.clone_for_mcts(pov);
            let base = compute_macro_goal(&view.state, pov, 0);
            let cands = enumerate_candidates(&view.state, pov, base, TurnCounters::default(), 4);
            let k = cands.len();
            let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
            let (_, stats) = MacroMctsSearch::run(
                &view,
                pov,
                cands,
                TurnCounters::default(),
                &LaneState::default(),
                &MacroParams {
                    sims: 32,
                    ..Default::default()
                },
                &evaluator,
            );
            assert!(
                stats.nodes > k + 1,
                "seed {seed}: only {} nodes for k={k} at 32 sims — no second-level expansion",
                stats.nodes
            );
            assert!(
                stats.max_depth >= 2,
                "seed {seed}: max depth {} < 2",
                stats.max_depth
            );
        }
    }

    /// Stage 3 net-leaf path: the tree must run and return a true-legal
    /// move with `leaf: Net` (Dummy evaluator — exercises the feature-encode
    /// + evaluate plumbing, not the values).
    #[test]
    fn net_leaf_tree_returns_true_legal_move() {
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut game = generated_game(5);
        let mut agent = MacroMctsAgent::new(
            &evaluator,
            MacroParams {
                sims: 16,
                leaf: crate::ai::macro_agent::MacroLeaf::Net,
                ..Default::default()
            },
        );
        let m = agent.select_move(&mut game).unwrap();
        let legal: Vec<String> = game
            .legal_moves()
            .iter()
            .map(|x| x.serialize().to_string())
            .collect();
        assert!(
            legal.contains(&m.serialize().to_string()),
            "net-leaf true-illegal move"
        );
    }

    /// EXP_ELO_047: negamax negates a child's value to get the parent's, so a
    /// leaf scorer must be zero-sum or every backup is off by the gap. The
    /// net is not (measured median 0.40 on fogged macro roots, ~13x the
    /// q-spread); `NetAsym` restores the identity by construction, and this
    /// pins it — a Dummy evaluator returning per-seat-asymmetric values still
    /// has to come out antisymmetric.
    #[test]
    fn net_asym_leaf_is_zero_sum() {
        use crate::ai::macro_agent::MacroLeaf;
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let game = generated_game(3);
        let a = leaf_value(&evaluator, MacroLeaf::NetAsym, &game.state, 1, 0, None);
        let b = leaf_value(&evaluator, MacroLeaf::NetAsym, &game.state, 2, 0, None);
        assert!(
            (a + b).abs() < 1e-6,
            "NetAsym leaf must be zero-sum: v(p1)={a} v(p2)={b} sum={}",
            a + b
        );
        // B2 paints the two halves DIFFERENTLY (mover gets the edge directive,
        // the other side its scripted goal), so the identity is worth pinning
        // again: it survives because both perspectives reuse the same pair of
        // numbers with the sign swapped, not because the paintings match.
        let edge = compute_macro_goal(&game.state, 1, 0);
        let from = Some((1 as PlayerId, &edge));
        let c = leaf_value(&evaluator, MacroLeaf::NetAsymPaint, &game.state, 1, 0, from);
        let d = leaf_value(&evaluator, MacroLeaf::NetAsymPaint, &game.state, 2, 0, from);
        assert!(
            (c + d).abs() < 1e-6,
            "NetAsymPaint leaf must stay zero-sum: v(p1)={c} v(p2)={d} sum={}",
            c + d
        );
    }

    /// Per-unit-goal design (Aug 2026), Step 3 verification: extends
    /// `macro_exec::executor_is_deterministic`'s pattern to the full agent
    /// with the `UnitGoalStore` wired in (`reconcile_unit_goals` +
    /// `Some(&self.unit_goals)` in `select_move`). Two independent, real
    /// two-player games from the same seed must produce byte-identical
    /// `_history` -- correctness now additionally depends on
    /// `tribe.units`' Vec order staying stable, a pre-existing invariant
    /// (see `executor_is_deterministic`) this is a new consumer of, not a
    /// new one.
    #[test]
    fn mcts_agent_with_unit_goals_is_deterministic() {
        for seed in 0..2i64 {
            let base = generated_game(seed);
            let mut histories = Vec::new();
            for _ in 0..2 {
                let mut game = base.clone();
                let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
                let params = MacroParams {
                    sims: 8,
                    ..Default::default()
                };
                let mut agent1 = MacroMctsAgent::new(&evaluator, params.clone());
                let mut agent2 = MacroMctsAgent::new(&evaluator, params);
                for _ in 0..40 {
                    if game.state.settings._game_over {
                        break;
                    }
                    let pid = game.state.settings.current_player_turn_id;
                    let agent = if pid == 1 { &mut agent1 } else { &mut agent2 };
                    let Some(m) = agent.select_move(&mut game) else {
                        break;
                    };
                    game.play_move(m.as_ref());
                }
                histories.push(game.state._history.clone());
            }
            assert_eq!(
                histories[0], histories[1],
                "seed {seed}: two MacroMctsAgent (UnitGoalStore wired in) runs diverged"
            );
        }
    }

    #[test]
    fn mcts_agent_returns_true_legal_move() {
        for seed in 0..2i64 {
            let mut game = generated_game(seed);
            let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
            let mut agent = MacroMctsAgent::new(
                &evaluator,
                MacroParams {
                    sims: 16,
                    ..Default::default()
                },
            );
            let m = agent.select_move(&mut game).unwrap();
            let legal: Vec<String> = game
                .legal_moves()
                .iter()
                .map(|x| x.serialize().to_string())
                .collect();
            assert!(
                legal.contains(&m.serialize().to_string()),
                "seed {seed}: true-illegal move"
            );
        }
    }

    /// The macro agent must reach `Brain` with the params it was configured
    /// with. Regression for a silently-live bug: `Brain::think` hard-coded
    /// `None`, so every MACRO_GEN training round ran the HEURISTIC leaf no
    /// matter what the run intended (and reported no root value, zeroing the
    /// TD bootstrap).
    #[test]
    fn macro_params_reach_the_macro_agent_through_brain() {
        use crate::ai::brain::{Brain, SearchBackend};
        let mut game = generated_game(0);
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut brain = Brain::with_backend(&evaluator, 8, SearchBackend::MacroMcts)
            .with_macro_params(MacroParams {
                sims: 5,
                leaf: MacroLeaf::Net,
                ..Default::default()
            });
        let (mv, _) = brain.think_decomposed(&game, 0);
        assert!(mv.is_some());
        // A net leaf reports a root value; the heuristic leaf must not (its Q
        // is an evaluate_state number and would train the head toward the
        // evaluator it exists to beat).
        assert!(
            brain.last_root_value().is_some(),
            "net leaf must expose a root value"
        );

        let mut heur = Brain::with_backend(&evaluator, 8, SearchBackend::MacroMcts)
            .with_macro_params(MacroParams {
                sims: 5,
                ..Default::default()
            });
        let _ = heur.think_decomposed(&game, 0);
        assert!(
            heur.last_root_value().is_none(),
            "heuristic leaf must report no root value"
        );
        let _ = &mut game;
    }

    /// EXP_ELO_033 smoke probe (manual): advances each game to mid-game with
    /// the executor, then prints per-edge root Q/visits so tuning can tell
    /// genuine directive ties from an exploration term swamping the signal.
    /// Run: cargo test --lib ai::macro_mcts -- --ignored --nocapture
    ///
    /// `PROBE_SIMS` (default 32). `PROBE_ROLLOUT_NN_W`/
    /// `PROBE_ROLLOUT_NN_MIN_DEPTH` (default 0.0/usize::MAX, i.e.
    /// `MacroParams::default()`'s own off values -- set both to
    /// production's 1.0/1 to see the REAL tree shape, not just the
    /// structural ceiling): EXP_ELO_154-adjacent finding (Sep 13) --
    /// with `rollout_nn_w=0.0` depth grows with `sims` (32->4-5,
    /// 64->4-7 across 8 seeds); with production's `1.0`/`1` depth is
    /// PINNED AT EXACTLY 2 for every seed at BOTH sims=32 and sims=64,
    /// identical `pick`/`nodes`/`share` down to the seed -- once
    /// `rollout_nn_min_depth` is passed, every edge freezes on its
    /// first visit and never grows a child, so raising `sims` beyond
    /// covering the root's own candidates buys nothing structurally in
    /// production's actual configuration (uses `.with_rollout_value`
    /// on the Dummy evaluator -- a bare one returns `rollout_value:
    /// None`, which makes an "eligible to freeze" edge silently fall
    /// through to full simulation instead, masking this entirely).
    ///
    /// `PROBE_K` (default 4, `MacroParams::default()`'s own value): root
    /// candidate breadth, threaded into both the root's own
    /// `enumerate_candidates` call and `MacroParams.k` (the latter only
    /// matters for candidate enumeration at nodes deeper than the
    /// `rollout_nn_min_depth` freeze point). EXP_ELO_158 (Sep 13): at
    /// production's `rollout_nn_w=1.0`/`min_depth=1`, every root
    /// candidate is a real `expand_execute` simulation (root-adjacent
    /// edges never freeze) -- so node count and wall time scale
    /// ~linearly with `k` itself, unlike `sims` (EXP_ELO_156, no effect
    /// once `sims >= k`).
    #[test]
    #[ignore]
    fn smoke_stats_probe() {
        for seed in 0..8i64 {
            let game = generated_game(seed);
            let pov = game.state.settings.current_player_turn_id;
            let mut sim = game.clone_for_mcts(pov);
            let mut lane_states: [LaneState; 2] = Default::default();
            let mut counters = [TurnCounters::default(); 2];
            let warmup_plies: usize = std::env::var("PROBE_WARMUP_PLIES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8);
            for _ in 0..warmup_plies {
                if sim.state.settings._game_over {
                    break;
                }
                let p = sim.state.settings.current_player_turn_id;
                let goal = compute_macro_goal(&sim.state, p, counters[seat(p)].tier3_bought);
                if !macro_exec::execute_turn(
                    &mut sim,
                    p,
                    &goal,
                    &mut lane_states[seat(p)],
                    &mut counters[seat(p)],
                    1.0,
                ) {
                    break;
                }
            }
            if sim.state.settings._game_over {
                continue;
            }
            let pov = sim.state.settings.current_player_turn_id;
            let base = compute_macro_goal(&sim.state, pov, counters[seat(pov)].tier3_bought);
            let probe_k: usize = std::env::var("PROBE_K")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4);
            let cands = enumerate_candidates(&sim.state, pov, base, counters[seat(pov)], probe_k);
            let k = cands.len();
            let sims = std::env::var("PROBE_SIMS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(32);
            let rollout_nn_w: f32 = std::env::var("PROBE_ROLLOUT_NN_W")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
            let rollout_nn_min_depth: usize = std::env::var("PROBE_ROLLOUT_NN_MIN_DEPTH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX);
            let t0 = std::time::Instant::now();
            // .with_rollout_value: a bare DummyEvalHandle returns
            // rollout_value=None, which makes try_freeze_rollout's eligible
            // edges silently fall through to full expand_execute anyway --
            // this makes rollout_nn_w actually engage for this probe.
            let evaluator = Evaluator::Dummy(DummyEvalHandle::new().with_rollout_value(0.0));
            let (pick, stats) = MacroMctsSearch::run_probed(
                &sim,
                pov,
                cands,
                counters[seat(pov)],
                &lane_states[seat(pov)],
                &MacroParams {
                    sims,
                    rollout_nn_w,
                    rollout_nn_min_depth,
                    k: probe_k,
                    ..Default::default()
                },
                &evaluator,
            );
            println!(
                "seed {seed} t{}: k={k} pick={pick} nodes={} depth={} share={:.2} ({}ms)",
                sim.state.settings.turn,
                stats.nodes,
                stats.max_depth,
                stats.root_visit_max_share,
                t0.elapsed().as_millis()
            );
        }
    }

    #[test]
    fn derived_counters_track_discovered_techs() {
        let game = generated_game(0);
        for pid in [1, 2] {
            let c = derive_counters(&game.state, pid);
            assert_eq!(c.techs_bought, 0, "fresh game should derive 0 bought techs");
            assert_eq!(c.tier3_bought, 0);
        }
    }

    /// War-room item 3: `decode_macro_prior` should rank a candidate whose
    /// stance and orders match the head's high-probability picks above one
    /// that doesn't, and always return a valid distribution (sums to 1).
    #[test]
    fn decode_macro_prior_favors_matching_stance_and_orders() {
        let map_size = 3; // board = 9, keep the order maps small and readable
        let board = map_size * map_size;
        let mut stance_probs = vec![0.1f32; 4];
        stance_probs[Stance::Arm as usize] = 0.7; // head strongly prefers Arm
        let mut order_maps = vec![0.05f32; 3 * board];
        order_maps[OrderKind::Attack as usize * board + 4] = 0.9; // Attack@tile4 strongly preferred

        let matching = MacroGoal {
            orders: vec![(OrderKind::Attack, 4)],
            stance: Stance::Arm,
            save_target: None,
            prepare: None,
        };
        let mismatched = MacroGoal {
            orders: vec![(OrderKind::Defend, 0)],
            stance: Stance::Grow,
            save_target: None,
            prepare: None,
        };
        let candidates = vec![matching, mismatched];

        let prior = decode_macro_prior(&stance_probs, &order_maps, &candidates, map_size);
        assert_eq!(prior.len(), 2);
        assert!(
            (prior.iter().sum::<f32>() - 1.0).abs() < 1e-5,
            "prior must sum to 1, got {prior:?}"
        );
        assert!(
            prior[0] > prior[1],
            "the stance+order-matching candidate should outrank the mismatched one: {prior:?}"
        );
    }

    /// Degenerate input (all-zero maps) must fall back to uniform, not NaN
    /// or a divide-by-zero panic -- `select_edge`'s cold-start path does a
    /// `max_by` over this vector and a NaN would silently wreck the pick.
    #[test]
    fn decode_macro_prior_degenerate_input_is_uniform_not_nan() {
        let map_size = 3;
        let board = map_size * map_size;
        let stance_probs = vec![0.0f32; 4];
        let order_maps = vec![0.0f32; 3 * board];
        let candidates = vec![
            MacroGoal::default(),
            MacroGoal::default(),
            MacroGoal::default(),
        ];
        let prior = decode_macro_prior(&stance_probs, &order_maps, &candidates, map_size);
        for p in prior {
            assert!((p - 1.0 / 3.0).abs() < 1e-6, "expected ~1/3, got {p}");
        }
    }

    #[test]
    fn net_proposed_candidate_mirrors_shape_substitutes_net_choices() {
        let map_size = 3;
        let board = map_size * map_size;
        let mut stance_probs = vec![0.1f32; 4];
        stance_probs[Stance::Arm as usize] = 0.8; // net strongly prefers Arm
        let mut order_maps = vec![0.05f32; 3 * board];
        order_maps[OrderKind::Expand as usize * board + 7] = 0.9; // net prefers tile 7 for Expand

        let base = MacroGoal {
            orders: vec![(OrderKind::Expand, 2)], // scripted base targets a different tile
            stance: Stance::Grow,
            save_target: None,
            prepare: None,
        };
        let existing = vec![base];

        let candidate = net_proposed_candidate(&stance_probs, &order_maps, &existing, map_size)
            .expect("should synthesize a candidate");
        assert_eq!(
            candidate.stance,
            Stance::Arm,
            "should adopt the net's top-1 stance"
        );
        assert_eq!(
            candidate.orders,
            vec![(OrderKind::Expand, 7)],
            "should keep the base's order-kind shape (one Expand order) but substitute the net's own top target"
        );
    }

    #[test]
    fn net_proposed_candidate_excludes_save_stance() {
        // Save (index 3) is the net's strongly-preferred stance, but a Save
        // candidate needs a real save_target this function can't supply --
        // it must fall back to the best of {Grow, Arm, Unlock} instead.
        let map_size = 3;
        let board = map_size * map_size;
        let mut stance_probs = vec![0.05f32; 4];
        stance_probs[Stance::Save as usize] = 0.9;
        stance_probs[Stance::Unlock as usize] = 0.5; // best of the eligible three
        let order_maps = vec![0.1f32; 3 * board];
        let existing = vec![MacroGoal {
            orders: vec![],
            stance: Stance::Grow,
            save_target: None,
            prepare: None,
        }];

        let candidate = net_proposed_candidate(&stance_probs, &order_maps, &existing, map_size)
            .expect("should synthesize a candidate");
        assert_eq!(candidate.stance, Stance::Unlock);
        assert_ne!(candidate.stance, Stance::Save);
    }

    #[test]
    fn net_proposed_candidate_dedupes_against_existing() {
        let map_size = 3;
        let board = map_size * map_size;
        let mut stance_probs = vec![0.0f32; 4];
        stance_probs[Stance::Grow as usize] = 1.0;
        let mut order_maps = vec![0.0f32; 3 * board];
        order_maps[OrderKind::Defend as usize * board + 5] = 1.0;

        let base = MacroGoal {
            orders: vec![(OrderKind::Defend, 5)],
            stance: Stance::Grow,
            save_target: None,
            prepare: None,
        };
        // The net's own top choice reconstructs `base` exactly -- must not
        // offer a duplicate candidate.
        let existing = vec![base];
        assert!(net_proposed_candidate(&stance_probs, &order_maps, &existing, map_size).is_none());
    }

    #[test]
    fn net_proposed_candidate_none_when_no_existing_to_mirror() {
        let stance_probs = vec![0.25f32; 4];
        let order_maps = vec![0.0f32; 27];
        assert!(net_proposed_candidate(&stance_probs, &order_maps, &[], 3).is_none());
    }

    fn bare_node(game: &Game, root_turn: i32, candidates: usize) -> Node {
        let heur =
            |s: &crate::states::GameState, p: PlayerId, _t3: u32| crate::ai::evaluate_state(s, p);
        let mut n = Node::new(
            game.clone(),
            1,
            [TurnCounters::default(); 2],
            Default::default(),
            root_turn,
            candidates,
            None,
            &heur,
            None,
            None,
        );
        n.candidates = vec![MacroGoal::default(); candidates];
        n.children = vec![None; candidates];
        n.edge_visits = vec![0.0; candidates];
        n.edge_values = vec![0.0; candidates];
        n.edge_shape = vec![0.0; candidates];
        n.edge_frozen = vec![None; candidates];
        n.edge_virtual_loss = vec![0.0; candidates];
        n.virtual_visits = 0.0;
        n
    }

    /// With `edge_prior` empty (the default, and the case whenever
    /// `root_prior_w == 0.0`), `select_edge` must behave exactly as before
    /// this change: unvisited edges in list order, then plain UCT.
    #[test]
    fn select_edge_unchanged_when_prior_empty() {
        let game = generated_game(1);
        let root_turn = game.state.settings.turn;
        let mut n = bare_node(&game, root_turn, 3);
        assert_eq!(n.select_edge(), 0, "first unvisited edge, list order");

        n.edge_visits = vec![5.0, 5.0, 5.0];
        n.edge_values = vec![1.0, 3.0, 2.0]; // edge 1 has the best mean Q
        n.visits = 15.0;
        assert_eq!(
            n.select_edge(),
            1,
            "highest-Q edge once all are visited, prior absent"
        );
    }

    /// Cold-start stays list-order even with `edge_prior` populated — the
    /// prior only acts once every edge has a visit (see `select_edge`'s doc
    /// comment: a first version let the prior reorder cold-start too, which
    /// turned out to be a hard on/off switch rather than a dial, since
    /// argmax(w*p) doesn't depend on w for any w>0).
    #[test]
    fn select_edge_cold_start_ignores_prior() {
        let game = generated_game(1);
        let root_turn = game.state.settings.turn;
        let mut n = bare_node(&game, root_turn, 3);
        n.edge_prior = vec![0.1, 0.7, 0.2]; // edge 1 is the prior's clear favorite
        assert_eq!(
            n.select_edge(),
            0,
            "cold-start picks list order regardless of prior"
        );
    }

    /// Once every edge has visits, a strong prior on a mediocre-Q edge
    /// should be able to overturn the plain-UCT pick -- otherwise the
    /// prior would only ever affect cold start and never bias search
    /// toward the head's judgment during actual exploration.
    #[test]
    fn select_edge_prior_can_overturn_plain_uct_pick() {
        let game = generated_game(1);
        let root_turn = game.state.settings.turn;
        let mut n = bare_node(&game, root_turn, 2);
        n.edge_visits = vec![5.0, 5.0];
        n.edge_values = vec![1.0, 0.8]; // edge 0 wins on Q alone
        n.visits = 10.0;
        assert_eq!(n.select_edge(), 0, "sanity: edge 0 wins without a prior");

        n.edge_prior = vec![0.0, 5.0]; // large weight, all on edge 1
        assert_eq!(
            n.select_edge(),
            1,
            "a strong prior should be able to flip the pick"
        );
    }

    /// EXP_ELO_125 (piece 4): the frozen-edge sign convention. The new head
    /// is trained on real per-ply rows where `pov` = the mover, so its raw
    /// output is already in the ROOT's own player's perspective -- `expand`
    /// must negate it once before returning, to match what a real child's
    /// `leaf_value` read would be (`cn.player` = `other(player)`), so the
    /// existing negamax unwind in `simulate` applies uniformly. Getting the
    /// sign wrong here silently inverts every frozen edge's contribution
    /// without any panic or type error to catch it.
    #[test]
    fn frozen_edge_matches_real_child_sign_convention() {
        let game = generated_game(5);
        let root_turn = game.state.settings.turn;
        let mut params = MacroParams::default();
        params.rollout_nn_w = 1.0;
        params.rollout_nn_min_depth = 0; // freeze fires at depth 1 (root's own edges)
        let rollout_value = 0.7f32;
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new().with_rollout_value(rollout_value));

        let root = bare_node(&game, root_turn, 1);
        let mut search = MacroMctsSearch {
            nodes: vec![root],
            pov: 1,
            eval: &evaluator,
            leaf: crate::ai::macro_agent::MacroLeaf::Heuristic,
            stats: MacroMctsStats::default(),
        };
        search.simulate(0, root_turn, &params);

        // No real child was ever created -- the edge must stay frozen, not
        // expanded, and the cached value must be reusable on a second visit
        // without changing (proves the cache actually fires, not just that
        // the sign is right on the first pass).
        assert!(
            search.nodes[0].children[0].is_none(),
            "a frozen edge must not get a real child Node"
        );
        assert_eq!(search.nodes[0].edge_frozen[0], Some(-rollout_value));

        // The unwind's own negation must exactly cancel the one `expand`
        // applies, so a root-adjacent frozen edge's Q equals the head's raw
        // output -- getting the sign wrong here would flip this to -0.7.
        let got = search.nodes[0].edge_values[0];
        assert!(
            (got - rollout_value).abs() < 1e-6,
            "frozen-edge Q {got} != raw rollout_value {rollout_value} -- sign convention broken"
        );

        // Re-simulate: must reuse the cached value (same Q delta), not
        // silently re-freeze or fall through to a real expansion.
        search.simulate(0, root_turn, &params);
        assert!(search.nodes[0].children[0].is_none());
        let got2 = search.nodes[0].edge_values[0];
        assert!(
            (got2 - 2.0 * rollout_value).abs() < 1e-6,
            "second visit should add the SAME cached value again: {got2} != {}",
            2.0 * rollout_value
        );
    }

    /// The cold-start fix: within one wave, `collect_wave` must claim K
    /// DISTINCT edges when K <= the number of candidates, not repeat the
    /// same first-unvisited edge every time (which is exactly what plain
    /// `edge_visits[i] == 0.0` would do with no intervening backup).
    #[test]
    fn collect_wave_gathers_k_distinct_edges_when_budget_fits() {
        let game = generated_game(7);
        let root_turn = game.state.settings.turn;
        let mut params = MacroParams::default();
        params.rollout_nn_w = 1.0;
        params.rollout_nn_min_depth = 0; // Path B eligible at the root's own edges
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new().with_rollout_value(0.3));
        let root = bare_node(&game, root_turn, 4);
        let mut search = MacroMctsSearch {
            nodes: vec![root],
            pov: 1,
            eval: &evaluator,
            leaf: crate::ai::macro_agent::MacroLeaf::Heuristic,
            stats: MacroMctsStats::default(),
        };
        let (immediate, pending, features) = search.collect_wave(0, root_turn, &params, 4);
        assert_eq!(
            immediate, 0,
            "all 4 are Path-B eligible -- none should resolve immediately"
        );
        assert_eq!(pending.len(), 4, "4 distinct edges, not duplicates");
        assert_eq!(features.len(), 4);
        let mut edges: Vec<usize> = pending.iter().map(|p| p.edge).collect();
        edges.sort_unstable();
        assert_eq!(edges, vec![0, 1, 2, 3]);
        for p in &pending {
            assert_eq!(p.count, 1);
        }
    }

    /// When the wave's budget exceeds the number of real candidates, a
    /// repeat pick of an already-pending edge must dedup (bump `count`,
    /// no new feature row) rather than silently duplicate work.
    #[test]
    fn collect_wave_dedups_repeat_picks_when_budget_exceeds_candidates() {
        let game = generated_game(7);
        let root_turn = game.state.settings.turn;
        let mut params = MacroParams::default();
        params.rollout_nn_w = 1.0;
        params.rollout_nn_min_depth = 0;
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new().with_rollout_value(0.3));
        let root = bare_node(&game, root_turn, 2);
        let mut search = MacroMctsSearch {
            nodes: vec![root],
            pov: 1,
            eval: &evaluator,
            leaf: crate::ai::macro_agent::MacroLeaf::Heuristic,
            stats: MacroMctsStats::default(),
        };
        let (immediate, pending, features) = search.collect_wave(0, root_turn, &params, 5);
        assert_eq!(immediate, 0);
        assert!(pending.len() <= 2, "at most 2 distinct edges exist");
        assert_eq!(
            features.len(),
            pending.len(),
            "one feature row per DISTINCT leaf, not per repeat"
        );
        let total: u32 = pending.iter().map(|p| p.count).sum();
        assert_eq!(total, 5, "counts must sum to the full requested budget");
    }

    /// Whole-tree invariant: after any number of complete waves (mirroring
    /// `run_with`'s own loop), every edge's virtual loss and every node's
    /// `virtual_visits` must be exactly zero -- every charge made during a
    /// descent (`descend_once`) must be matched by exactly one removal
    /// (`backup`), regardless of how many waves it took.
    #[test]
    fn virtual_loss_is_fully_zeroed_after_a_complete_search() {
        let game = generated_game(9);
        let root_turn = game.state.settings.turn;
        let mut params = MacroParams::default();
        params.rollout_nn_w = 1.0;
        params.rollout_nn_min_depth = 0;
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new().with_rollout_value(0.4));
        let root = bare_node(&game, root_turn, 4);
        let mut search = MacroMctsSearch {
            nodes: vec![root],
            pov: 1,
            eval: &evaluator,
            leaf: crate::ai::macro_agent::MacroLeaf::Heuristic,
            stats: MacroMctsStats::default(),
        };
        let (total, batch) = (32usize, 8usize);
        let mut done = 0usize;
        while done < total {
            let want = (total - done).min(batch);
            let (immediate, pending, features) = search.collect_wave(0, root_turn, &params, want);
            done += immediate as usize;
            if !pending.is_empty() {
                done += pending.iter().map(|p| p.count as usize).sum::<usize>();
                search.resolve_wave(pending, features, root_turn, &params);
            }
        }
        for n in &search.nodes {
            for &vl in &n.edge_virtual_loss {
                assert_eq!(
                    vl, 0.0,
                    "edge_virtual_loss must be fully removed after a complete search"
                );
            }
            assert_eq!(
                n.virtual_visits, 0.0,
                "virtual_visits must be fully removed after a complete search"
            );
        }
    }

    /// Direct analogue of `mcts_common`'s `backprop_removes_virtual_loss_
    /// only_on_path`, adapted to macro-mcts's edge-array-on-parent shape:
    /// backing up through one edge must clear only that edge's charge.
    #[test]
    fn backup_removes_virtual_loss_only_on_the_path_taken() {
        let game = generated_game(11);
        let root_turn = game.state.settings.turn;
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut root = bare_node(&game, root_turn, 2);
        root.edge_virtual_loss = vec![VIRTUAL_LOSS, VIRTUAL_LOSS];
        root.virtual_visits = 2.0 * VIRTUAL_LOSS;
        let mut search = MacroMctsSearch {
            nodes: vec![root],
            pov: 1,
            eval: &evaluator,
            leaf: crate::ai::macro_agent::MacroLeaf::Heuristic,
            stats: MacroMctsStats::default(),
        };
        search.backup(&[(0, 0)], 0.0, 1);
        assert_eq!(
            search.nodes[0].edge_virtual_loss,
            vec![0.0, VIRTUAL_LOSS],
            "only edge 0's virtual loss must clear"
        );
        assert_eq!(
            search.nodes[0].virtual_visits, VIRTUAL_LOSS,
            "drops by exactly one charge"
        );
    }

    /// A checkpoint predating the rollout-value head (or one where the
    /// eval-server just doesn't produce it) must still get a real child via
    /// `expand_execute`, matching pre-wave-batching behavior, at
    /// `leaf_batch == 1`.
    #[test]
    fn path_b_miss_falls_back_to_expand_execute() {
        let game = generated_game(13);
        let root_turn = game.state.settings.turn;
        let mut params = MacroParams::default();
        params.rollout_nn_w = 1.0;
        params.rollout_nn_min_depth = 0; // eligible, but the Dummy has no rollout_value
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let root = bare_node(&game, root_turn, 1);
        let mut search = MacroMctsSearch {
            nodes: vec![root],
            pov: 1,
            eval: &evaluator,
            leaf: crate::ai::macro_agent::MacroLeaf::Heuristic,
            stats: MacroMctsStats::default(),
        };
        search.simulate(0, root_turn, &params);
        assert!(
            search.nodes[0].children[0].is_some(),
            "Path-B miss must fall through to a real child"
        );
        assert!(
            search.nodes[0].edge_frozen[0].is_none(),
            "must not be frozen when the head is absent"
        );
    }

    /// Same fallback, but deferred through a real wave (`leaf_batch > 1`):
    /// `try_freeze_rollout` only checks eligibility (gate + feature
    /// extraction), not whether the head actually produces a value, so all
    /// edges get deferred into the wave; the fallback only kicks in once
    /// `resolve_wave` sees `rollout_value: None` come back from the batch.
    #[test]
    fn path_b_miss_falls_back_to_expand_execute_within_a_wave() {
        let game = generated_game(13);
        let root_turn = game.state.settings.turn;
        let mut params = MacroParams::default();
        params.rollout_nn_w = 1.0;
        params.rollout_nn_min_depth = 0;
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let root = bare_node(&game, root_turn, 3);
        let mut search = MacroMctsSearch {
            nodes: vec![root],
            pov: 1,
            eval: &evaluator,
            leaf: crate::ai::macro_agent::MacroLeaf::Heuristic,
            stats: MacroMctsStats::default(),
        };
        let (immediate, pending, features) = search.collect_wave(0, root_turn, &params, 3);
        assert_eq!(
            immediate, 0,
            "still deferred -- eligibility doesn't require the head to actually respond"
        );
        assert_eq!(pending.len(), 3);
        search.resolve_wave(pending, features, root_turn, &params);
        for i in 0..3 {
            assert!(
                search.nodes[0].children[i].is_some(),
                "edge {i}: Path-B miss must fall through to a real child"
            );
        }
    }
}
