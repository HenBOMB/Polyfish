//! EXP_ELO_032: the two macro-bootstrap agents.
//! `MacroScriptAgent` (Stage 0) = scripted directive + deterministic executor.
//! `MacroLookaheadAgent` (Stage 1) = enumerate K candidate directives at each
//! own-turn start, roll each out H turns on FOW-honest clones (executor for
//! own turns, ghost Greedy for the opponent), score leaves, commit the winner
//! for the whole turn. Inference-only — nothing here touches training.

use crate::ai::eval_server::Evaluator;
use crate::ai::macro_exec::{self, TurnCounters};
use crate::ai::oracle_macro::{
    LaneState, MacroGoal, OrderKind, Stance, StanceCommit, tech_discipline_active,
    pick_save_lane, compute_macro_goal, compute_goal_aux,
    observe_lane_state, commit_macro_goal,
};
use crate::ai::search::unit_goals::goal_outcome;
use crate::game::Game;
use crate::moves::{EndTurnMove, Move};
use crate::states::{GameState, PlayerId};

/// Leaf scorer for the Stage-1 rollouts.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacroLeaf {
    Heuristic,
    /// Phase A of the value-target rework: `evaluate_state_v2` in place of
    /// `evaluate_state` -- same dispatch shape as `Heuristic`, zero training
    /// involved. See `ai::evaluator::oracle_v2`.
    HeuristicV2,
    Net,
    /// EXP_ELO_047 B2: `NetAsym` plus aligned painting — the half belonging
    /// to the player who just executed the incoming edge is painted with that
    /// edge's directive (which training painted) instead of the scripted goal
    /// (which it did not). Measured: the two disagree on 52% of turns and the
    /// repaint moves the value 1.46x the q-spread the tree resolves.
    NetAsymPaint,
    /// EXP_ELO_047: the net, antisymmetrized — `(V(s,p) − V(s,opp))/2`.
    /// Negamax backs a child's value up by negating it, which silently
    /// assumes the leaf scorer is zero-sum. `evaluate_state` is (there is a
    /// test); the net is NOT — measured `|V(s,p1)+V(s,p2)|` median 0.40 on
    /// fogged macro roots, ~13x the q-spread the tree is trying to resolve.
    NetAsym,
}

#[derive(Clone, Copy, Debug)]
pub struct MacroParams {
    /// Max candidate directives per turn (the scripted base is always kept).
    pub k: usize,
    /// Own turns simulated per rollout, including the candidate turn.
    pub horizon: u32,
    pub leaf: MacroLeaf,
    /// λ on Δgoal_potential in ply ranking (production GOAL_W_TREE=1; φ is
    /// score-equivalent, so 1.0 is calibrated, not arbitrary). Applies to
    /// the ONE real per-ply commit (`rank_view`).
    pub lambda: f32,
    /// EXP_ELO_061: λ for the search tree's OWN internal turn rollouts
    /// (`expand`, up to `sims` calls per real turn vs `lambda`'s one).
    /// Defaults to `lambda` (unchanged behavior) unless explicitly
    /// overridden -- see `--macro-rollout-lambda`'s doc comment for the
    /// tradeoff a lower value buys.
    pub rollout_lambda: f32,
    /// EXP_ELO_033: simulations per turn-level tree search (macro-mcts only).
    pub sims: usize,
    /// EXP_ELO_035/036: what the agent does with its harness-fed belief.
    pub belief_mode: BeliefMode,
    /// EXP_ELO_036b: weight on potential-based Δφ edge rewards in the macro
    /// tree (pov's own edges only; 0.0 = off, byte-identical to pre-036b).
    pub shape_w: f32,
    /// War-room item 3: weight on the macro policy head's PUCT-style prior
    /// at the search root (0.0 = off, byte-identical plain UCT — this
    /// struct's own default, kept for evaluator-free callers; see the
    /// `Default` impl below). Production entry points default this to
    /// 0.05 as of EXP_ELO_125 piece 3's 2026-09-05 validation (goal-blind
    /// fix confirmed active, mechanically safe, flat win-rate). Requires
    /// an eval-server call the heuristic path otherwise never makes. See
    /// `select_edge`'s doc comment for the formula and `decode_macro_prior`
    /// for how (stance, order) predictions become a per-candidate score.
    pub root_prior_w: f32,
    /// EXP_ELO_125 (piece 4): weight on the cheap `pi_rollout_value` NN
    /// estimator, used to freeze an edge (skip `execute_turn` entirely)
    /// instead of fully simulating it. 0.0 = off, this struct's own
    /// default (see the `Default` impl below). Production entry points
    /// default this to 1.0 as of the 2026-09-05 validation: 50.0%/50.0%
    /// win rate with a confirmed ~3.0x per-move speedup. See
    /// `rollout_nn_min_depth` and `select_edge`'s sibling doc; this is a
    /// variance/importance control, not a fix for the root-painting-
    /// mismatch risk documented on `expand`.
    pub rollout_nn_w: f32,
    /// Minimum tree depth (1 = the root's own edges) at which
    /// `rollout_nn_w` may freeze an edge. Root-adjacent edges (`depth <=`
    /// this value) always get full `execute_turn` simulation, since
    /// root-level accuracy directly determines the real per-turn commit.
    /// Defaults to `usize::MAX` so freezing never fires until explicitly
    /// enabled alongside `rollout_nn_w`.
    pub rollout_nn_min_depth: usize,
    /// Leaves coalesced into one evaluator.evaluate() call per wave
    /// (Path B / the cheap rollout estimator only -- `execute_turn`'s own
    /// per-ply calls are untouched). `1` = today's strictly-sequential
    /// sim loop, byte-identical -- the safe default and the regression-
    /// test anchor. Values `>1` change actual move-selection behavior via
    /// virtual loss, not just throughput; see `Node::select_edge`'s doc
    /// comment and `MacroMctsSearch::collect_wave`.
    pub leaf_batch: usize,
    /// EXP_ELO_165: 0.0 = off (this struct's own default). When > 0.0, the
    /// SAME root eval call `root_prior_w` uses also synthesizes one new
    /// candidate directly from the macro policy head's (stance, order)
    /// prediction (`net_proposed_candidate`) instead of only using that
    /// prediction to reweight the scripted ballot — the net gets a real
    /// chance to propose a directive the scripted enumerator never would,
    /// truth-checked by the same real simulation every candidate gets. The
    /// weight then applies to the net candidate's OWN root_prior term
    /// exactly like every other candidate's (no separate meaning) — the
    /// nonzero check is only what gates whether the eval call fires and the
    /// candidate gets synthesized at all.
    pub net_candidates_w: f32,
    /// EXP_ELO_170/171: when true, every non-root node the tree expands
    /// offers "continue the same directive this player already committed to
    /// two plies back" as an explicit candidate (`CandidateClass::
    /// Continuation`), sourced from `Node.from` -- free, no new persistent
    /// state (see `expand_execute`'s doc comment). `false` = byte-identical
    /// to pre-171 behavior: `Node::new`'s candidate generation was
    /// content-blind to anything upstream of the state itself.
    pub tree_continuation: bool,
    /// Sample a generator-grounded branch-local fog world; contents become
    /// visible only when that rollout explores their tile.
    /// Off by default pending the task-4 arena measurement.
    pub tree_belief_materialization: bool,
    /// Independent latent worlds to average for a belief-tree decision.
    /// Each receives a share of `sims`; one preserves the single-tree path.
    pub map_particles: usize,
}

impl Default for MacroParams {
    /// `leaf`, `root_prior_w`, and `rollout_nn_w`/`rollout_nn_min_depth`
    /// deliberately stay at their pre-net-driven-search values (`Heuristic`,
    /// `0.0`, `0.0`/`usize::MAX`) even though the production entry points
    /// (`self_play/main.rs` via CLI defaults, `arena/main.rs` via explicit
    /// per-config args, `src/main.rs`'s `play_macro_params`) now default
    /// `leaf` to `NetAsym`, `root_prior_w` to `0.05` (EXP_ELO_125 piece 3),
    /// and `rollout_nn_w`/`_min_depth` to `1.0`/`1` (piece 4) -- this struct
    /// default is what `macro_mcts.rs`'s own unit tests and several other
    /// `..Default::default()` call sites (benchmark.rs, stats.rs, etc.) get
    /// when constructed without a live evaluator or without opting into
    /// search-tree-only mechanisms. Flipping it would silently change
    /// evaluator-free tests. The real defaults live in each entry point's
    /// own wiring; `arena`'s own CLI defaults for these three also stay off
    /// deliberately, since arena is the instrument that measures each
    /// mechanism and a bare invocation should compare a known baseline, not
    /// silently diff the new default against itself.
    fn default() -> Self {
        Self {
            k: 4,
            horizon: 2,
            leaf: MacroLeaf::Heuristic,
            lambda: 1.0,
            rollout_lambda: 1.0,
            sims: 32,
            belief_mode: BeliefMode::Off,
            shape_w: 0.0,
            root_prior_w: 0.0,
            rollout_nn_w: 0.0,
            rollout_nn_min_depth: usize::MAX,
            leaf_batch: 1,
            net_candidates_w: 0.0,
            tree_continuation: false,
            tree_belief_materialization: false,
            map_particles: 1,
        }
    }
}

/// EXP_ELO_035/036: how a macro-mcts agent consumes its harness-fed belief.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum BeliefMode {
    /// Belief ignored (production baseline).
    Off,
    /// 035: materialize the MAP world into the plan view before the tree.
    World,
    /// 036 rung 1: belief-conditioned fog-expansion candidates at the root
    /// (claim safe side / contest enemy side over predicted villages).
    Candidates,
    /// World + Candidates.
    Both,
}

/// Which generator rule produced a candidate — the class telemetry that
/// makes a flat 036 result interpretable (picked-vs-offered, per class).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateClass {
    Base = 0,
    Stance = 1,
    RealFilter = 2,
    AttackCapital = 3,
    ClaimSafe = 4,
    Contest = 5,
    /// EXP_ELO_038: one of the strategist's last 3 picked directives,
    /// re-offered — continuity by informed selection, never forced.
    Continuation = 6,
    /// Aug 2026 (Verdi): the weakest attackable enemy city (highest
    /// `combat::city_opportunities`), not just the capital -- offered
    /// unconditionally like AttackCapital, so search can weigh a genuinely
    /// easy siege against the scripted plan instead of never seeing it.
    AttackWeakest = 7,
    /// Aug 2026 (Verdi): the single highest-`city_risks` owned city,
    /// offered unconditionally rather than gated behind `needs_order()` --
    /// same "candidate, not a hard gate" treatment AttackCapital already
    /// gets. `commit_macro_goal`'s own needs_order()-gated Defend still
    /// fires into the BASE goal at high risk; this adds the option earlier,
    /// while risk is real but below that threshold, so search can compare
    /// defending against whatever the base plan already wants to do.
    DefendUrgent = 8,
}

impl CandidateClass {
    /// Truncation priority for belief-conditioned candidate sets: claims and
    /// attacks outrank stances so a tight `k` keeps actionable directives.
    pub fn priority(self) -> u8 {
        match self {
            CandidateClass::Base => 0,
            CandidateClass::ClaimSafe => 1,
            CandidateClass::Contest => 2,
            CandidateClass::AttackCapital | CandidateClass::AttackWeakest => 3,
            CandidateClass::DefendUrgent => 4,
            CandidateClass::RealFilter => 5,
            CandidateClass::Stance => 6,
            CandidateClass::Continuation => 7,
        }
    }
}

/// Number of CandidateClass variants (telemetry array size).
pub const CANDIDATE_CLASSES: usize = 9;

/// Plans are made on the fogged view, so a chosen move can be illegal on the
/// true state (arena ignores play_move failure and re-asks on unchanged state
/// — a livelock). Walk the ranked list intersecting against the true game's
/// legal set keyed by `serialize()` (the move-identity key); EndTurn is the
/// guaranteed fallback.
pub(crate) fn first_true_legal(
    game: &Game,
    ranked: Vec<(f32, Box<dyn Move>)>,
) -> Box<dyn Move> {
    let legal: std::collections::HashSet<String> = game
        .legal_moves()
        .iter()
        .map(|m| m.serialize().to_string())
        .collect();
    ranked
        .into_iter()
        .map(|(_, m)| m)
        .find(|m| legal.contains(&m.serialize().to_string()))
        .unwrap_or_else(|| Box::new(EndTurnMove))
}

/// Stage 0: Greedy conditioned on the scripted directive. Per-game state —
/// arena constructs a fresh agent per match, so counters reset per game.
pub struct MacroScriptAgent {
    lambda: f32,
    stance_commit: StanceCommit,
    lane_state: LaneState,
    counters: TurnCounters,
}

impl MacroScriptAgent {
    pub fn new(lambda: f32) -> Self {
        Self {
            lambda,
            stance_commit: StanceCommit::default(),
            lane_state: LaneState::default(),
            counters: TurnCounters::default(),
        }
    }

    pub fn select_move(&mut self, game: &mut Game) -> Option<Box<dyn Move>> {
        let pov = game.state.settings.current_player_turn_id;
        let mut view = game.clone_for_mcts(pov);
        let goal = commit_macro_goal(&view.state, pov, &mut self.stance_commit, self.counters.tier3_bought);
        // No UnitGoalStore: MacroScriptAgent is a fixed comparison arm
        // (arena constructs it per match) -- pricing must stay byte-
        // identical so past-vs-future measurements don't silently move.
        let ranked = rank_view(
            &mut view,
            pov,
            &goal,
            &mut self.lane_state,
            &mut self.counters,
            self.lambda,
            None,
            None,
        );
        let m = first_true_legal(game, ranked);
        self.counters.count(m.as_ref());
        Some(m)
    }
}

/// One ply of goal-conditioned ranking on the fogged view (shared by the
/// macro agents; the goal differs — fresh scripted vs the turn's committed
/// winner).
pub(crate) fn rank_view(
    view: &mut Game,
    pov: PlayerId,
    goal: &MacroGoal,
    lane_state: &mut LaneState,
    counters: &mut TurnCounters,
    lambda: f32,
    unit_goals: Option<&crate::ai::search::unit_goals::UnitGoalStore>,
    // Read-only and already up to date: the owning agent updates its own
    // `EcoPlanCommit` once per real turn (mirroring `commit_macro_goal`'s
    // own call, BEFORE any ply ranking happens, real or simulated-rollout),
    // so this can be shared freely into probe/lookahead rollouts too — same
    // treatment `unit_goals` already gets in `micro_probe`'s walk.
    eco_plan: Option<&crate::ai::eco_plan_commit::EcoPlanCommit>,
) -> Vec<(f32, Box<dyn Move>)> {
    // Per-ply: observe only. The LANE is a turn-level identity chosen by
    // `select_lane` at the turn boundary — re-selecting it 20x a turn
    // is what made it a running average instead of a strategy.
    observe_lane_state(&view.state, pov, lane_state);
    let aux = compute_goal_aux(
        &view.state,
        pov,
        goal,
        counters.techs_bought,
        counters.tier3_bought,
        Some(lane_state),
    );
    let gate = tech_discipline_active(&view.state, pov, goal);
    macro_exec::rank_plies(view, pov, goal, &aux, gate, lambda, unit_goals, eco_plan)
}

/// Candidate directive set: the committed script base first, then stance
/// overrides and order variants. Orders stay sorted (feature-byte hashing
/// invariant) and duplicates collapse, so `k` buys distinct strategies.
pub fn enumerate_candidates(
    state: &GameState,
    pov: PlayerId,
    base: MacroGoal,
    counters: TurnCounters,
    k: usize,
) -> Vec<MacroGoal> {
    enumerate_candidates_with_belief(state, pov, base, counters, k, None)
        .into_iter()
        .map(|(g, _)| g)
        .collect()
}

/// EXP_ELO_036 rung 1: class-tagged enumeration. With a belief, the set
/// grows by fog-expansion candidates over predicted villages partitioned by
/// the capital posterior — "claim the safe side" / "contest the enemy side"
/// (the play that was inexpressible while expansion orders were filtered to
/// visible villages). goal_potential already prices unexplored targets as
/// approach-only (reward.rs), so the directives are honest under FOW.
pub fn enumerate_candidates_with_belief(
    state: &GameState,
    pov: PlayerId,
    base: MacroGoal,
    counters: TurnCounters,
    k: usize,
    belief: Option<&crate::ai::belief::BeliefState>,
) -> Vec<(MacroGoal, CandidateClass)> {
    let mut out: Vec<(MacroGoal, CandidateClass)> = vec![(base.clone(), CandidateClass::Base)];
    let push = |mut g: MacroGoal, class: CandidateClass, out: &mut Vec<(MacroGoal, CandidateClass)>| {
        g.orders.sort();
        if !out.iter().any(|(o, _)| *o == g) {
            out.push((g, class));
        }
    };

    push(
        MacroGoal {
            orders: base.orders.clone(),
            stance: Stance::Grow,
            save_target: None,
            prepare: base.prepare,
        },
        CandidateClass::Stance,
        &mut out,
    );
    push(
        MacroGoal {
            orders: base.orders.clone(),
            stance: Stance::Arm,
            save_target: None,
            prepare: base.prepare,
        },
        CandidateClass::Stance,
        &mut out,
    );
    if let Some(lane) = pick_save_lane(state, pov, counters.tier3_bought) {
        push(
            MacroGoal {
                orders: base.orders.clone(),
                stance: Stance::Save,
                save_target: Some(lane),
                prepare: base.prepare,
            },
            CandidateClass::Stance,
            &mut out,
        );
    }
    if let Some(b) = belief {
        let own_cap = state
            .tiles
            .iter()
            .find(|(_, t)| t.capital_of == pov)
            .map(|(&i, _)| i);
        // Confirmed sighting beats the posterior peak when available.
        let enemy_cap = b
            .capital_confirmed
            .or_else(|| b.capital_top(1).first().map(|(c, _)| *c));
        if let (Some(own), Some(enemy)) = (own_cap, enemy_cap) {
            let w = state.settings.size;
            let cheb =
                |a: i32, t: i32| ((a % w - t % w).abs()).max((a / w - t / w).abs());
            let mut safe: Vec<i32> = Vec::new();
            let mut contested: Vec<i32> = Vec::new();
            for g in crate::prediction::guess_villages(state, pov, 5) {
                let idx = g.tile;
                if cheb(idx, enemy) <= 1 {
                    continue; // that's their capital area, not a village
                }
                if base.orders.iter().any(|(_, t)| *t == idx) {
                    continue;
                }
                // guess_villages is fog-only; belt+suspenders for World
                // mode interactions later.
                if state
                    .tiles
                    .get(&idx)
                    .map(|t| t.explorers.contains(&pov))
                    .unwrap_or(true)
                {
                    continue;
                }
                if cheb(idx, own) <= cheb(idx, enemy) {
                    safe.push(idx);
                } else {
                    contested.push(idx);
                }
            }
            safe.sort_by_key(|&i| cheb(i, own));
            contested.sort_by_key(|&i| cheb(i, own));
            if !safe.is_empty() {
                let mut orders = base.orders.clone();
                for &t in safe.iter().take(2) {
                    orders.push((OrderKind::Expand, t));
                }
                push(
                    MacroGoal {
                        orders,
                        stance: base.stance,
                        save_target: base.save_target.clone(),
                        prepare: base.prepare,
                    },
                    CandidateClass::ClaimSafe,
                    &mut out,
                );
            }
            if let Some(&t) = contested.first() {
                let mut orders = base.orders.clone();
                orders.push((OrderKind::Expand, t));
                push(
                    MacroGoal {
                        orders,
                        stance: base.stance,
                        save_target: base.save_target.clone(),
                        prepare: base.prepare,
                    },
                    CandidateClass::Contest,
                    &mut out,
                );
            }
        }
    }
    // Drops only CONFIRMED-bad Expand targets (explored and no longer
    // capturable/retakeable) -- never a merely-unexplored guess. Used to
    // require `expand_target_valid` (visibility) to PASS, which strips
    // every fog guess uniformly since none of them can pass a visibility
    // check yet; that made this candidate indistinguishable from "guessing
    // is bad" rather than "this specific guess is bad", and the tree
    // couldn't reliably choose between it and Base at 2-3 own-turns of
    // leaf depth (EXP_ELO_034b-038's own verdict: directive selection
    // starves for evaluation, not options). `goal_outcome` returning
    // `Some(false)` requires the tile to have actually been explored and
    // disconfirmed -- same predicate `reconcile_unit_goals` uses to retire
    // a per-unit goal, so a target only leaves here once the per-unit
    // layer would drop it too (Verdi's Aug 2026 call: a live guess should
    // never be the reason a unit — or the tribe's own directive — goes
    // idle).
    let real: Vec<(OrderKind, i32)> = base
        .orders
        .iter()
        .filter(|(kind, idx)| *kind != OrderKind::Expand || goal_outcome(state, *idx, pov) != Some(false))
        .cloned()
        .collect();
    if real != base.orders {
        push(
            MacroGoal {
                orders: real,
                stance: base.stance,
                save_target: base.save_target.clone(),
                prepare: base.prepare,
            },
            CandidateClass::RealFilter,
            &mut out,
        );
    }
    if let Some(cap) = known_enemy_capital(state, pov) {
        if !base.orders.contains(&(OrderKind::Attack, cap)) {
            let mut orders = base.orders.clone();
            orders.push((OrderKind::Attack, cap));
            push(
                MacroGoal {
                    orders,
                    stance: base.stance,
                    save_target: base.save_target.clone(),
                    prepare: base.prepare,
                },
                CandidateClass::AttackCapital,
                &mut out,
            );
        }
    }
    // Aug 2026 (Verdi): symmetric offer to AttackCapital, for any weak
    // enemy city (not just the capital) and for defending our own most
    // at-risk city. Both unconditional -- risk/opportunity only decide
    // WHICH city, never whether the candidate exists at all -- so search
    // gets a real comparison instead of a threshold deciding it upfront.
    // `min_risk` floors are small and deliberately below
    // `RISK_GARRISON_FALLS`/an equivalent offense bar: the base goal's own
    // gates already cover the high-confidence cases, this fills the gap
    // below them where a real option was previously never offered at all.
    if let Some((city, _)) = crate::ai::combat::best_attack_opportunity(state, pov, 0.05) {
        if !base.orders.contains(&(OrderKind::Attack, city)) {
            let mut orders = base.orders.clone();
            orders.push((OrderKind::Attack, city));
            push(
                MacroGoal {
                    orders,
                    stance: base.stance,
                    save_target: base.save_target.clone(),
                    prepare: base.prepare,
                },
                CandidateClass::AttackWeakest,
                &mut out,
            );
        }
    }
    if let Some(city_risk) = crate::ai::combat::city_risks(state, pov)
        .into_iter()
        .filter(|r| r.risk >= 0.05)
        .max_by(|a, b| a.risk.partial_cmp(&b.risk).unwrap_or(std::cmp::Ordering::Equal))
    {
        if !base.orders.contains(&(OrderKind::Defend, city_risk.city)) {
            let mut orders = base.orders.clone();
            orders.push((OrderKind::Defend, city_risk.city));
            push(
                MacroGoal {
                    orders,
                    stance: base.stance,
                    save_target: base.save_target.clone(),
                    prepare: base.prepare,
                },
                CandidateClass::DefendUrgent,
                &mut out,
            );
        }
    }
    // Belief sets rank by class priority before truncation (claims/attacks
    // over stances); unconditioned enumeration keeps insertion order.
    if belief.is_some() {
        out.sort_by_key(|(_, c)| c.priority());
    }
    out.truncate(k.max(1));
    out
}

/// An enemy capital present in the planning view. Under FOW any enemy city
/// in the view is either genuinely sighted (permanent vision) or
/// deliberately materialized from belief (EXP_ELO_035) — both are valid
/// attack anchors, so presence is the test, not exploration.
fn known_enemy_capital(state: &GameState, pov: PlayerId) -> Option<i32> {
    for (id, t) in &state.tribes {
        if *id == pov {
            continue;
        }
        for c in &t.cities {
            let Some(tile) = state.tiles.get(&c.idx) else { continue };
            if tile.capital_of == *id {
                return Some(c.idx);
            }
        }
    }
    None
}

/// Stage 1: shallow macro lookahead over candidate directives.
pub struct MacroLookaheadAgent<'a> {
    evaluator: &'a Evaluator,
    params: MacroParams,
    stance_commit: StanceCommit,
    lane_state: LaneState,
    counters: TurnCounters,
    /// (settings.turn, pov) of the current plan — replan when it changes.
    plan_key: Option<(i32, PlayerId)>,
    turn_goal: Option<MacroGoal>,
    /// Turns where the chosen directive differed from the scripted base.
    pub divergent_turns: u32,
    pub planned_turns: u32,
}

impl<'a> MacroLookaheadAgent<'a> {
    pub fn new(evaluator: &'a Evaluator, params: MacroParams) -> Self {
        Self {
            evaluator,
            params,
            stance_commit: StanceCommit::default(),
            lane_state: LaneState::default(),
            counters: TurnCounters::default(),
            plan_key: None,
            turn_goal: None,
            divergent_turns: 0,
            planned_turns: 0,
        }
    }

    pub fn select_move(&mut self, game: &mut Game) -> Option<Box<dyn Move>> {
        let pov = game.state.settings.current_player_turn_id;
        let key = (game.state.settings.turn, pov);
        if self.plan_key != Some(key) {
            self.replan(game, pov);
            self.plan_key = Some(key);
        }
        let goal = self.turn_goal.clone().unwrap_or_default();
        let mut view = game.clone_for_mcts(pov);
        // Same reasoning as MacroScriptAgent above: no UnitGoalStore here,
        // this per-unit-goal design (v1) only wires into MacroMctsAgent.
        let ranked = rank_view(
            &mut view,
            pov,
            &goal,
            &mut self.lane_state,
            &mut self.counters,
            self.params.lambda,
            None,
            None,
        );
        let m = first_true_legal(game, ranked);
        self.counters.count(m.as_ref());
        Some(m)
    }

    /// Roll every candidate out `horizon` own-turns (candidate goal on turn 1,
    /// fresh scripted goals after; opponent ghost-played between), score the
    /// leaves, commit the argmax for the whole turn. Ties keep the earlier
    /// candidate, so the scripted base wins ties.
    fn replan(&mut self, game: &Game, pov: PlayerId) {
        let view0 = game.clone_for_mcts(pov);
        // The turn's single StanceCommit advance — production hysteresis
        // semantics stay on the script track even when an override wins.
        let base = commit_macro_goal(&view0.state, pov, &mut self.stance_commit, self.counters.tier3_bought);
        let candidates =
            enumerate_candidates(&view0.state, pov, base.clone(), self.counters, self.params.k);

        let mut scores: Vec<Option<f32>> = vec![None; candidates.len()];
        let mut net_batch: Vec<(usize, crate::ai::features::RawFeatures)> = Vec::new();

        for (i, cand) in candidates.iter().enumerate() {
            let mut sim = view0.clone();
            let mut lane_state = self.lane_state.clone();
            let mut counters = self.counters;
            for h in 0..self.params.horizon.max(1) {
                let goal_h = if h == 0 {
                    cand.clone()
                } else {
                    compute_macro_goal(&sim.state, pov, counters.tier3_bought)
                };
                if !macro_exec::execute_turn(&mut sim, pov, &goal_h, &mut lane_state, &mut counters, self.params.lambda)
                    || sim.state.settings._game_over
                    || !macro_exec::ghost_until(&mut sim, pov)
                    || sim.state.settings._game_over
                {
                    break;
                }
            }

            if sim.state.settings._game_over {
                let my = sim.state.tribes.get(&pov).map(|t| t.score).unwrap_or(0);
                let opp = sim
                    .state
                    .tribes
                    .iter()
                    .filter(|(id, _)| **id != pov)
                    .map(|(_, t)| t.score)
                    .max()
                    .unwrap_or(0);
                scores[i] = Some(if my > opp {
                    1.0
                } else if my < opp {
                    -1.0
                } else {
                    0.0
                });
                continue;
            }
            match self.params.leaf {
                MacroLeaf::Heuristic => {
                    scores[i] = Some(crate::ai::evaluate_state(&sim.state, pov));
                }
                MacroLeaf::HeuristicV2 => {
                    scores[i] = Some(crate::ai::evaluate_state_v2(&sim.state, pov));
                }
                // NetAsym collapses to Net here: this agent ranks every
                // candidate from `pov` alone and never negates, so the
                // zero-sum identity NetAsym exists to restore is not in play.
                MacroLeaf::Net | MacroLeaf::NetAsym | MacroLeaf::NetAsymPaint => {
                    // The candidate goal is painted into the leaf features, so
                    // win_value scores "this state, pursuing this goal".
                    match crate::ai::features::state_to_cpu_features_goal(
                        &sim.state,
                        pov,
                        None,
                        Some(cand),
                    ) {
                        Ok(f) => net_batch.push((i, f)),
                        Err(_) => scores[i] = Some(crate::ai::evaluate_state(&sim.state, pov)),
                    }
                }
            }
        }

        if !net_batch.is_empty() {
            let (idxs, feats): (Vec<usize>, Vec<_>) = net_batch.into_iter().unzip();
            // EvalResult.0 (win_value) only — .1 is stubbed 0.0 on tch/metal.
            for (i, r) in idxs.into_iter().zip(self.evaluator.evaluate(feats)) {
                scores[i] = Some(r.0);
            }
        }

        let mut best = 0usize;
        for (i, s) in scores.iter().enumerate() {
            if s.unwrap_or(f32::NEG_INFINITY) > scores[best].unwrap_or(f32::NEG_INFINITY) {
                best = i;
            }
        }
        self.planned_turns += 1;
        if best != 0 {
            self.divergent_turns += 1;
        }
        self.turn_goal = Some(candidates.into_iter().nth(best).unwrap_or(base));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::eval_server::DummyEvalHandle;
    use crate::states::UnitState;
    use crate::types::UnitType;

    fn generated_game(seed: i64) -> Game {
        let mut game = Game::new();
        game.state = crate::mapgen::generate(crate::mapgen::MapGenSettings {
            size: crate::types::MapSize::Tiny,
            map_type: crate::types::MapType::Drylands,
            tribes: vec![crate::types::TribeType::Imperius, crate::types::TribeType::Bardur],
            seed,
            version: 115,
            symmetric: false,
        });
        game.post_load();
        game
    }

    #[test]
    fn fogged_clone_honesty() {
        for seed in 0..4i64 {
            let game = generated_game(seed);
            let pov = game.state.settings.current_player_turn_id;
            let opp: PlayerId = if pov == 1 { 2 } else { 1 };
            let size = game.state.settings.size as i32;
            // Farthest tile pov has never explored, away from its units.
            let anchor = game.state.tribes[&pov].units[0].coords.idx;
            let cheb = |a: i32, b: i32| crate::functions::get_chebyshev_distance(a, b, size);
            let hidden = (0..size * size)
                .filter(|idx| {
                    game.state.tiles.get(idx).map_or(false, |t| {
                        !t.explorers.contains(&pov)
                            && t.terrain_type == crate::types::TerrainType::Field
                    })
                })
                .max_by_key(|&idx| cheb(anchor, idx));
            let Some(hidden) = hidden else { continue };

            let mut spooked = game.clone();
            spooked.state.tribes.get_mut(&opp).unwrap().units.push(UnitState {
                unit_type: UnitType::Warrior,
                coords: crate::Coords::from_index(hidden, size),
                owner: opp,
                ..Default::default()
            });

            let m1 = MacroScriptAgent::new(1.0).select_move(&mut game.clone()).unwrap();
            let m2 = MacroScriptAgent::new(1.0).select_move(&mut spooked).unwrap();
            assert_eq!(
                m1.serialize().to_string(),
                m2.serialize().to_string(),
                "seed {seed}: an invisible enemy unit changed the plan"
            );
        }
    }

    #[test]
    fn candidates_sorted_deduped_base_first() {
        for seed in 0..4i64 {
            let game = generated_game(seed);
            let pov = game.state.settings.current_player_turn_id;
            let base = compute_macro_goal(&game.state, pov, 0);
            let cands =
                enumerate_candidates(&game.state, pov, base.clone(), TurnCounters::default(), 6);
            assert!(!cands.is_empty() && cands.len() <= 6);
            assert_eq!(cands[0], base, "seed {seed}: base not first");
            for (i, c) in cands.iter().enumerate() {
                let mut sorted = c.orders.clone();
                sorted.sort();
                assert_eq!(c.orders, sorted, "seed {seed}: candidate {i} unsorted");
                assert!(
                    !cands[..i].contains(c),
                    "seed {seed}: duplicate candidate {i}"
                );
            }
        }
    }

    #[test]
    fn real_filter_never_strips_a_merely_unexplored_guess() {
        // Target 60 is tracked (server-side full state) but not in this
        // player's `explorers` -- unexplored under FOW, standing in for a
        // fog-guessed village site. RealFilter must not be offered:
        // stripping a guess nobody's disconfirmed yet is exactly the
        // "search gambles on a coin flip" case this predicate now refuses
        // to construct (Verdi's Aug 2026 call).
        let mut state = GameState::default();
        state.settings.size = 11;
        state.tiles.insert(60, crate::states::TileState::default());
        let base = MacroGoal { orders: vec![(OrderKind::Expand, 60)], ..Default::default() };
        let cands = enumerate_candidates_with_belief(&state, 1, base, TurnCounters::default(), 8, None);
        assert!(
            !cands.iter().any(|(_, c)| *c == CandidateClass::RealFilter),
            "RealFilter offered for a merely-unexplored target"
        );
        // Same target, now explored and confirmed empty (no structure) --
        // a genuinely bad guess. RealFilter should still fire here.
        let mut tile = crate::states::TileState::default();
        tile.explorers.insert(1);
        state.tiles.insert(60, tile);
        let base = MacroGoal { orders: vec![(OrderKind::Expand, 60)], ..Default::default() };
        let cands = enumerate_candidates_with_belief(&state, 1, base, TurnCounters::default(), 8, None);
        assert!(
            cands.iter().any(|(g, c)| *c == CandidateClass::RealFilter && !g.orders.contains(&(OrderKind::Expand, 60))),
            "RealFilter didn't drop a confirmed-empty target"
        );
    }

    #[test]
    fn lookahead_returns_true_legal_move() {
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        for seed in 0..2i64 {
            let mut game = generated_game(seed);
            let mut agent = MacroLookaheadAgent::new(
                &evaluator,
                MacroParams { horizon: 1, ..Default::default() },
            );
            let m = agent.select_move(&mut game).unwrap();
            let legal: Vec<String> =
                game.legal_moves().iter().map(|x| x.serialize().to_string()).collect();
            assert!(
                legal.contains(&m.serialize().to_string()),
                "seed {seed}: chose a true-illegal move"
            );
        }
    }

    #[test]
    fn net_leaf_batches_candidates() {
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut game = generated_game(0);
        let mut agent = MacroLookaheadAgent::new(
            &evaluator,
            MacroParams { leaf: MacroLeaf::Net, horizon: 1, ..Default::default() },
        );
        assert!(agent.select_move(&mut game).is_some());
        assert_eq!(agent.planned_turns, 1);
    }
}
