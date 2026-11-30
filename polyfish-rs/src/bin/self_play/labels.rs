//! Training targets computed after a game ends: the TD(lambda) value
//! label and every auxiliary head's ground truth (SPT, per-city SPT, tech
//! multi-hot, fogged enemy occupancy, tile ownership, macro ballot).
//!
//! Pure functions over recorded snapshots -- nothing here touches a live
//! `Game`, which is what makes the whole module unit-testable.

use polyfish::ai::features;
use polyfish::ai::reward;
use polyfish::states::{GameState, PlayerId};
use crate::result::HistoryStep;
use std::collections::HashMap;
use strum::IntoEnumIterator;

// Absolute yardstick for the value target; 8K points is a good place to end a 30T game
pub(crate) const GOOD_BOT_FINAL_SCORE: f32 = 8000.0;
// How much to weight relative (vs opponent) vs absolute (vs yardstick) final outcome.
// 1.0 = pure relative (zero-sum). The value backup negates across every
// player-turn boundary (mcts_common.rs), which is only valid when
// v(mine) = -v(theirs); an absolute own-progress component is NOT
// antisymmetric — the opponent's progress isn't my loss — so any abs share
// gets systematically corrupted through EndTurn-crossing lines, worse as
// search deepens. The mirror-play "empty relative label" problem is fixed in
// the DATA instead: anchor games vs the heuristic backend (--anchor-frac)
// make passivity actually lose, giving the relative label real signal.
pub(crate) const FINAL_OUTCOME_REL_W: f32 = 1.0;

// Weight of the TD(lambda) delta vs the final-outcome tail.
pub(crate) const TD_W: f32 = 0.7;
// Bootstrap/Monte-Carlo blend: center of mass of the geometric weights is
// 1/(1-LAMBDA_RETURN) turns (~5 at 0.8). Chosen to reach the turns-away
// horizon a village approach needs credit across, without drifting back
// toward the high-variance near-pure-MC regime the TD project escaped.
pub(crate) const LAMBDA_RETURN: f32 = 0.8;

// Ramp (in iterations) for β on σ(Q) in the exported policy targets:
// β = min(1, iteration/20). Early on the value head's Q ordering is noise
// that min-max rescaling amplifies to full strength, so π' corrodes the
// prior; let search re-ranking into the targets only as the head matures.
pub(crate) const POLICY_TARGET_Q_RAMP_ITERS: f32 = 20.0;

/// The subset of `HistoryStep` the TD(lambda) label computation needs —
/// split out so `td_lambda_labels` is a pure, directly testable function
/// (no `GameFeatures`/policy tensors to fabricate in a unit test).
#[derive(Clone, Copy)]
pub(crate) struct LabelStep {
    pub(crate) player_id: PlayerId,
    pub(crate) turn: i32,
    pub(crate) my_score: f32,
    pub(crate) opp_score: f32,
    pub(crate) root_value: Option<f32>,
    /// Pre-search, zero-tree-processing value-head output at this decision
    /// (EXP_ELO_141) -- only populated when `POLYFISH_MACRO_ROOT_OWN_VALUE=1`
    /// (auto-forced by `--bootstrap-own-w > 0.0`, see cli.rs). Distinct from
    /// `root_value` (post-search Q, which folds in in-tree edge-reward
    /// shaping -- EXP_ELO_140's probe measured that gap at +0.35 at turn
    /// [0,5), shrinking to +0.03 by turn 20+).
    pub(crate) root_own_value: Option<f32>,
    /// `evaluate_state` at this decision, on its own score-differential
    /// scale -- the `MissingBootstrap::Heur` fallback's raw material.
    pub(crate) heur_value: f32,
}

impl From<&HistoryStep> for LabelStep {
    fn from(s: &HistoryStep) -> Self {
        LabelStep {
            player_id: s.player_id,
            turn: s.turn,
            my_score: s.my_score,
            opp_score: s.opp_score,
            root_value: s.root_value,
            root_own_value: s.root_own_value,
            heur_value: s.heur_value,
        }
    }
}

/// One player's turn-boundary checkpoint: the first decision of that turn
/// with a recorded root value, else that turn's first decision (root_value
/// stays `None`, so a bootstrap through it contributes 0.0 — matches the
/// original 1-step fallback exactly, just per-horizon instead of once).
pub(crate) struct Checkpoint {
    pub(crate) turn: i32,
    pub(crate) my: f32,
    pub(crate) opp: f32,
    pub(crate) root_value: Option<f32>,
    pub(crate) root_own_value: Option<f32>,
    pub(crate) heur_value: f32,
}

pub(crate) fn checkpoints_by_player(history: &[LabelStep]) -> HashMap<PlayerId, Vec<Checkpoint>> {
    let mut out: HashMap<PlayerId, Vec<Checkpoint>> = HashMap::new();
    for step in history {
        let list = out.entry(step.player_id).or_default();
        match list.last_mut() {
            Some(c) if c.turn == step.turn => {
                if c.root_value.is_none() && step.root_value.is_some() {
                    c.my = step.my_score;
                    c.opp = step.opp_score;
                    c.root_value = step.root_value;
                    c.root_own_value = step.root_own_value;
                    c.heur_value = step.heur_value;
                }
            }
            _ => list.push(Checkpoint {
                turn: step.turn,
                my: step.my_score,
                opp: step.opp_score,
                root_value: step.root_value,
                root_own_value: step.root_own_value,
                heur_value: step.heur_value,
            }),
        }
    }
    out
}

/// TD(lambda) forward-view value target for every step in `history`,
/// aligned 1:1. `label_rel_w` prices windows/terminal (EXP_ELO_006).
/// With `wl_z` (EXP_ELO_025): ±1 win/loss terminal, zero window reward,
/// undiscounted bootstrap through root values — a λ-blend of q-targets.
/// `label_abs_debias` (EXP_ELO_138) subtracts `expected_abs_growth` from each
/// window's `delta_abs` term, scaled by its own `1-label_rel_w` weight — 0.0
/// (default) reproduces current production labels exactly; 1.0 fully removes
/// the measured positive-sum baseline. Does not touch the terminal_return
/// above (weight ~0 this early; untouched to avoid extrapolating the growth
/// table past its measured turn range).
/// `value_recenter_table`/`value_recenter_dose` (EXP_ELO_140) subtract a
/// per-turn bias directly from the `Some(root_value)` bootstrap term itself
/// — the SOURCE 138 could not reach — scaled by `value_recenter_dose`;
/// `value_recenter_dose=0.0` (default) is an exact no-op regardless of the
/// table's contents.
/// `bootstrap_own_w` (EXP_ELO_141) blends the bootstrap toward
/// `root_own_value` (pre-search, no in-tree shaping) instead of
/// `value_recenter`'s post-hoc correction of `root_value` (post-search Q) —
/// a mechanistically different lever: removes the self-reference to a
/// SHAPED number rather than re-centering the shaped number itself.
/// `bootstrap_own_w=0.0` (default) is an exact no-op.
/// What an n-step return does when its checkpoint has no root value (forced
/// plies, or any backend that reports none).
#[derive(Copy, Clone, PartialEq, Eq, Debug, clap::ValueEnum)]
pub(crate) enum MissingBootstrap {
    /// Bootstrap with 0.0 — a truncated return. Legacy semantics.
    Zero,
    /// Skip the checkpoint and carry its weight forward, so the label falls
    /// back to the Monte-Carlo (λ=1) return over that region instead of
    /// being pulled toward zero.
    Mc,
    /// Bootstrap with a calibrated `evaluate_state` reading instead of
    /// carrying to full-MC. Motivation: under the heuristic macro leaf
    /// `root_value` is always None (Mc is the only fallback), so the value
    /// target collapses to the (variance ~0.6) final-outcome return even
    /// though a low-variance per-decision anchor is available for free.
    /// Calibration measured 2026-09-03, n=22,813 decision points (60 games,
    /// heuristic macro leaf, generation defaults): `evaluate_state` vs
    /// `final_outcome` r²=0.372 (beats `score_ratio`'s r²=0.338 on the same
    /// rows), near-zero-bias linear fit `HEUR_TO_OUTCOME_SLOPE/INTERCEPT`
    /// below. See hypothesis_driven_improvements.md.
    Heur,
}

/// Linear map from `evaluate_state`'s own scale to the outcome scale
/// `td_lambda_labels` bootstraps in, fit by OLS against `final_outcome`
/// (see `MissingBootstrap::Heur`). `evaluate_state`'s natural range in the
/// calibration sample was [-0.82, 0.85] — narrower than [-1,1] — so a raw
/// plug-in would under-scale the bootstrap by more than 2x.
const HEUR_TO_OUTCOME_SLOPE: f32 = 2.3479;
const HEUR_TO_OUTCOME_INTERCEPT: f32 = -0.0092;

/// `pub(crate)`: also reused by `game.rs` for the EXP_ELO_125 (piece 4)
/// rollout-value label's fallback tier when neither `micro_root_value` nor
/// `root_value` is available.
pub(crate) fn calibrated_heur(v: f32) -> f32 {
    (HEUR_TO_OUTCOME_SLOPE * v + HEUR_TO_OUTCOME_INTERCEPT).clamp(-1.0, 1.0)
}

/// Population-average per-turn normalized score growth `(my_post-my_pre)/norm`
/// (EXP_ELO_021/137): `delta_abs` inside `normalized_reward_wf` isn't zero-sum
/// -- both players' scores grow in almost any window -- so it reads positive
/// for both sides regardless of who's ahead, and that positive-sum term
/// (weight `1-label_rel_w`) is the dominant driver of the value target's
/// early-game mean bias (+0.54 at [0,5), turn-3 root_value ~0.64 for BOTH
/// seats). Measured from EXP_ELO_135's dump (n=45,543 rows / 120 games,
/// iteration 23, Sep 7 2026): `(mean_my(t+1)-mean_my(t)) / max(0.15*(mean_my(t)
/// +mean_opp(t)), 600)`, indexed by turn. Negative readings (sampling noise
/// past turn ~19, where n drops below ~1,500) are clamped to 0 -- a baseline
/// shouldn't itself claim players expect to LOSE score. Index by turn,
/// clamped to the last entry beyond the measured range.
const ABS_GROWTH_PER_TURN: [f32; 25] = [
    0.0957, 0.2320, 0.2672, 0.3974, 0.3626, 0.4217, 0.4312, 0.4096, 0.3783,
    0.4411, 0.4349, 0.3687, 0.3476, 0.2906, 0.3912, 0.3200, 0.2012, 0.1574,
    0.1124, 0.0, 0.0, 0.0835, 0.0189, 0.0373, 0.0835,
];

/// Sum of the expected per-turn normalized abs-growth baseline over
/// `[turn_start, turn_start + dt)`, used to de-mean `delta_abs` in the TD(λ)
/// window reward. Turn indices beyond the measured table clamp to its last
/// entry rather than extrapolating.
fn expected_abs_growth(turn_start: i32, dt: i32) -> f32 {
    (0..dt.max(0))
        .map(|k| {
            let t = (turn_start + k).max(0) as usize;
            ABS_GROWTH_PER_TURN[t.min(ABS_GROWTH_PER_TURN.len() - 1)]
        })
        .sum()
}

/// Turns beyond this index pool onto the last entry, mirroring
/// `ABS_GROWTH_PER_TURN`'s own clamp-to-last-entry convention.
pub(crate) const VALUE_RECENTER_TABLE_LEN: usize = 25;

/// Per-turn sample count below which a freshly-measured mean is too noisy
/// to trust (EXP_ELO_138's fixed table went noisy for the same reason past
/// ~turn 19) — the EMA blend below carries the prior table value forward
/// for that turn instead of overwriting it.
const VALUE_RECENTER_MIN_N: u32 = 50;

/// Weight on this run's freshly measured mean vs. the table carried in from
/// the previous run. A pure per-generation overwrite (weight 1.0) is a
/// second-order recursion through the self-referential bootstrap and can
/// ring; 0.5 damps that while still tracking real drift within ~2 iterations.
const VALUE_RECENTER_EMA: f32 = 0.5;

/// EXP_ELO_140: per-turn mean of `Checkpoint.root_value` (the exact
/// bootstrap SOURCE `td_lambda_labels` reads, not the window reward
/// EXP_ELO_138 touched), `Some` entries only. Turn-only, not per-seat —
/// EXP_ELO_137 found both seats biased almost equally, and `Checkpoint`'s
/// my/opp fields are already POV-relative, same convention as
/// `ABS_GROWTH_PER_TURN`'s own measurement.
pub(crate) fn root_value_turn_sums(history: &[LabelStep]) -> HashMap<i32, (f32, u32)> {
    let mut out: HashMap<i32, (f32, u32)> = HashMap::new();
    for cps in checkpoints_by_player(history).values() {
        for cp in cps {
            if let Some(v) = cp.root_value {
                let e = out.entry(cp.turn).or_insert((0.0, 0));
                e.0 += v;
                e.1 += 1;
            }
        }
    }
    out
}

/// EMA-blends this run's freshly measured per-turn means (`sums`) into
/// `table` in place — a moving target re-measured every self-play
/// generation, not a fixed constant. Turns beyond `table`'s length pool
/// onto its last slot; turns under `VALUE_RECENTER_MIN_N` samples this run
/// keep their existing value.
pub(crate) fn update_value_recenter_table(table: &mut [f32], sums: &HashMap<i32, (f32, u32)>) {
    if table.is_empty() {
        return;
    }
    for (&turn, &(sum, n)) in sums {
        if n < VALUE_RECENTER_MIN_N {
            continue;
        }
        let idx = (turn.max(0) as usize).min(table.len() - 1);
        let mean = sum / n as f32;
        table[idx] = VALUE_RECENTER_EMA * mean + (1.0 - VALUE_RECENTER_EMA) * table[idx];
    }
}

fn value_recenter_bias(turn: i32, table: &[f32]) -> f32 {
    if table.is_empty() {
        0.0
    } else {
        table[(turn.max(0) as usize).min(table.len() - 1)]
    }
}

pub(crate) fn td_lambda_labels(
    history: &[LabelStep],
    final_scores: &HashMap<i32, f32>,
    lambda: f32,
    label_rel_w: f32,
    wl_z: Option<&HashMap<i32, f32>>,
    missing: MissingBootstrap,
    label_abs_debias: f32,
    value_recenter_table: &[f32],
    value_recenter_dose: f32,
    bootstrap_own_w: f32,
) -> Vec<f32> {
    let checkpoints = checkpoints_by_player(history);

    history
        .iter()
        .map(|step| {
            let terminal_return = match wl_z {
                Some(z) => z.get(&step.player_id).copied().unwrap_or(0.0),
                None => {
                    let my_final = final_scores.get(&step.player_id).copied().unwrap_or(0.0);
                    let opp_final = final_scores
                        .iter()
                        .filter(|(id, _)| **id != step.player_id)
                        .map(|(_, s)| *s)
                        .next()
                        .unwrap_or(0.0);
                    reward::normalized_reward_wf(
                        step.my_score,
                        step.opp_score,
                        my_final,
                        opp_final,
                        label_rel_w,
                    )
                }
            };

            let empty = Vec::new();
            let ahead = checkpoints.get(&step.player_id).unwrap_or(&empty);
            let start = ahead.partition_point(|c| c.turn <= step.turn);

            let mut acc = 0.0f32;
            let mut remaining_weight = 1.0f32;
            for cp in &ahead[start..] {
                let bootstrap = match cp.root_value {
                    // EXP_ELO_140: re-centers the bootstrap SOURCE itself
                    // (not the window reward — `calibrated_heur` below is
                    // already OLS-centered against outcome, so it is
                    // deliberately left untouched).
                    Some(v) => {
                        let v = v
                            - value_recenter_dose * value_recenter_bias(cp.turn, value_recenter_table);
                        // EXP_ELO_141: blend toward root_own_value (pre-
                        // search, no in-tree shaping) instead of root_value
                        // (post-search Q). `Some(root_value)` but
                        // `None` `root_own_value` (env var not forced on
                        // for this checkpoint, or capture missed it) falls
                        // back to `v` alone — the dose can never inflate a
                        // missing reading into a wrong one.
                        match cp.root_own_value {
                            Some(own) if bootstrap_own_w > 0.0 => {
                                (1.0 - bootstrap_own_w) * v + bootstrap_own_w * own
                            }
                            _ => v,
                        }
                    }
                    None => match missing {
                        MissingBootstrap::Zero => 0.0,
                        MissingBootstrap::Mc => continue, // weight carries forward to the terminal return
                        MissingBootstrap::Heur => calibrated_heur(cp.heur_value),
                    },
                };
                // Outcome space carries no per-window reward and no discount —
                // a γ<1 here would deflate early-game labels toward 0 by depth.
                let n_step_return = if wl_z.is_some() {
                    bootstrap
                } else {
                    let dt = (cp.turn - step.turn).max(0);
                    let r = reward::normalized_reward_wf(
                        step.my_score,
                        step.opp_score,
                        cp.my,
                        cp.opp,
                        label_rel_w,
                    ) - label_abs_debias
                        * (1.0 - label_rel_w)
                        * expected_abs_growth(step.turn, dt);
                    r + reward::GAMMA_TURN.powi(dt) * bootstrap
                };

                let w = remaining_weight * (1.0 - lambda);
                acc += w * n_step_return;
                remaining_weight *= lambda;
            }
            acc += remaining_weight * terminal_return;

            acc.clamp(-1.0, 1.0)
        })
        .collect()
}

/// Per-decision SPT snapshot for the aux_spt target. Parallel to `LabelStep`
/// rather than riding `Checkpoint`, whose within-turn replace rule is
/// root-value-driven and unrelated to SPT semantics.
#[derive(Clone, Copy)]
pub(crate) struct SptStep {
    pub(crate) player_id: PlayerId,
    pub(crate) turn: i32,
    pub(crate) my_spt: i32,
    pub(crate) opp_spt: i32,
}

/// First decision per (player, turn) — SPT at the start of that player's turn.
pub(crate) fn spt_checkpoints_by_player(steps: &[SptStep]) -> HashMap<PlayerId, Vec<SptStep>> {
    let mut out: HashMap<PlayerId, Vec<SptStep>> = HashMap::new();
    for s in steps {
        let list = out.entry(s.player_id).or_default();
        if list.last().map_or(true, |c| c.turn != s.turn) {
            list.push(*s);
        }
    }
    out
}

/// `[my, opp]` SPT at the first same-player turn >= turn+5, else the final
/// values (game ended inside the horizon).
pub(crate) fn spt_target(cps: Option<&Vec<SptStep>>, turn: i32, final_my: i32, final_opp: i32) -> (i32, i32) {
    cps.and_then(|c| {
        let i = c.partition_point(|s| s.turn < turn + 5);
        c.get(i).map(|s| (s.my_spt, s.opp_spt))
    })
    .unwrap_or((final_my, final_opp))
}

/// Per-decision territory snapshot for the aux_territory5 target. Same shape
/// as `SptStep`, deliberately a monotone "reached" quantity — tile count is
/// summed over cities currently held, so a captured-then-lost city simply
/// stops contributing rather than being penalized. This is the design choice
/// that keeps the head testing expansion TEMPO rather than assuming
/// possession (EXP_ELO_120: momentum/pressure, not possession, carries the
/// third-city win-rate effect).
#[derive(Clone, Copy)]
pub(crate) struct TerritoryStep {
    pub(crate) player_id: PlayerId,
    pub(crate) turn: i32,
    pub(crate) my_territory: i32,
    pub(crate) opp_territory: i32,
}

/// First decision per (player, turn) — territory at the start of that
/// player's turn. Mirrors `spt_checkpoints_by_player`.
pub(crate) fn territory_checkpoints_by_player(
    steps: &[TerritoryStep],
) -> HashMap<PlayerId, Vec<TerritoryStep>> {
    let mut out: HashMap<PlayerId, Vec<TerritoryStep>> = HashMap::new();
    for s in steps {
        let list = out.entry(s.player_id).or_default();
        if list.last().map_or(true, |c| c.turn != s.turn) {
            list.push(*s);
        }
    }
    out
}

/// `[my, opp]` territory tile count at the first same-player turn >= turn+5,
/// else the final values (game ended inside the horizon). Mirrors
/// `spt_target` exactly.
pub(crate) fn territory_target(
    cps: Option<&Vec<TerritoryStep>>,
    turn: i32,
    final_my: i32,
    final_opp: i32,
) -> (i32, i32) {
    cps.and_then(|c| {
        let i = c.partition_point(|s| s.turn < turn + 5);
        c.get(i).map(|s| (s.my_territory, s.opp_territory))
    })
    .unwrap_or((final_my, final_opp))
}

/// `[my, opp]` territory tile count at the first same-player turn >= turn+1,
/// else final values. Phase-2 spike (EXP_ELO_120): the turn-atomic horizon a
/// chainable transition prediction needs, vs. `territory_target`'s turn+5
/// representation-shaping horizon -- same checkpoints, different window.
pub(crate) fn territory_target_h1(
    cps: Option<&Vec<TerritoryStep>>,
    turn: i32,
    final_my: i32,
    final_opp: i32,
) -> (i32, i32) {
    cps.and_then(|c| {
        let i = c.partition_point(|s| s.turn < turn + 1);
        c.get(i).map(|s| (s.my_territory, s.opp_territory))
    })
    .unwrap_or((final_my, final_opp))
}

/// Per-decision army-value snapshot for the aux_army5 target (horizon-
/// compression Stage 3, EXP_ELO_120). Third copy of the SPT+5 template —
/// `evaluate_army` is already `[0,1]`-clamped, so unlike territory/eco
/// ceiling this needs no new normalization decision.
#[derive(Clone, Copy)]
pub(crate) struct ArmyStep {
    pub(crate) player_id: PlayerId,
    pub(crate) turn: i32,
    pub(crate) my_army: f32,
    pub(crate) opp_army: f32,
}

/// First decision per (player, turn). Mirrors `spt_checkpoints_by_player`.
pub(crate) fn army_checkpoints_by_player(steps: &[ArmyStep]) -> HashMap<PlayerId, Vec<ArmyStep>> {
    let mut out: HashMap<PlayerId, Vec<ArmyStep>> = HashMap::new();
    for s in steps {
        let list = out.entry(s.player_id).or_default();
        if list.last().map_or(true, |c| c.turn != s.turn) {
            list.push(*s);
        }
    }
    out
}

/// `[my, opp]` army value at the first same-player turn >= turn+5, else the
/// final values. Mirrors `spt_target` exactly.
pub(crate) fn army_target(
    cps: Option<&Vec<ArmyStep>>,
    turn: i32,
    final_my: f32,
    final_opp: f32,
) -> (f32, f32) {
    cps.and_then(|c| {
        let i = c.partition_point(|s| s.turn < turn + 5);
        c.get(i).map(|s| (s.my_army, s.opp_army))
    })
    .unwrap_or((final_my, final_opp))
}

/// EXP_ELO_120 (horizon-compression Stage 2): windowed-max, not a
/// single-point lookup like `spt_target` — "does a siege open on the
/// OPPONENT within (turn, turn+5]". Siege events are sparse (unlike SPT,
/// which is dense every turn), so a direct scan over the game's full event
/// list is cheap — no checkpoint/binary-search structure needed. No
/// final-game fallback: the event list is complete by construction, so "no
/// event in the window" honestly means 0.0, not a missing value.
pub(crate) fn siege_pressure_target(events: &[(i32, PlayerId)], turn: i32, opp_id: PlayerId) -> f32 {
    let in_window = events
        .iter()
        .any(|&(t, owner)| owner == opp_id && t > turn && t <= turn + 5);
    if in_window { 1.0 } else { 0.0 }
}

/// Per-decision per-city production snapshot, the spatial counterpart of
/// `SptStep`. Not `Copy` — one entry per city the POV holds.
#[derive(Clone)]
pub(crate) struct CitySptStep {
    pub(crate) player_id: PlayerId,
    pub(crate) turn: i32,
    pub(crate) cities: Vec<(i32, i32)>,
}

/// First decision per (player, turn), like `spt_checkpoints_by_player`.
pub(crate) fn city_spt_checkpoints(steps: &[CitySptStep]) -> HashMap<PlayerId, Vec<CitySptStep>> {
    let mut out: HashMap<PlayerId, Vec<CitySptStep>> = HashMap::new();
    for s in steps {
        let list = out.entry(s.player_id).or_default();
        if list.last().map_or(true, |c| c.turn != s.turn) {
            list.push(s.clone());
        }
    }
    out
}

/// Per-city production at the first same-player turn >= turn+5, painted onto a
/// board-sized grid at each city's own tile and normalized like `aux_spt`.
///
/// Cities the POV no longer holds at the horizon simply do not appear, so the
/// target says "nothing here" — which is true: a lost city yields you nothing.
/// When the game ends inside the horizon the last checkpoint stands in for it;
/// unlike `aux_spt` there is no separate final snapshot to fall back to, and
/// the last decision of the game is the closest honest answer.
pub(crate) fn city_spt_target(cps: Option<&Vec<CitySptStep>>, turn: i32, len: usize) -> Vec<f32> {
    let mut g = vec![0.0f32; len];
    let at = cps.and_then(|c| {
        let i = c.partition_point(|s| s.turn < turn + 5);
        c.get(i).or_else(|| c.last())
    });
    if let Some(step) = at {
        for &(idx, prod) in &step.cities {
            if let Some(slot) = g.get_mut(idx as usize) {
                *slot = prod as f32 / 20.0;
            }
        }
    }
    g
}

/// Multi-hot over `TechnologyType::iter()` POSITION — discriminants are
/// sparse (-1..121), so raw ids would need a 123-slot vector.
pub(crate) fn tech_multihot(techs: &[polyfish::states::TechnologyState]) -> Vec<f32> {
    let order: Vec<polyfish::types::TechnologyType> =
        polyfish::types::TechnologyType::iter().collect();
    let mut v = vec![0.0f32; order.len()];
    for t in techs.iter().filter(|t| t.discovered) {
        if let Some(p) = order.iter().position(|x| *x == t.tech_type) {
            v[p] = 1.0;
        }
    }
    v
}

/// Ground-truth enemy-unit occupancy from the unfogged master state. Skips
/// `Invisible` units — the engine's single visibility rule.
pub(crate) fn enemy_unit_grid(state: &GameState, pov: PlayerId, len: usize) -> Vec<f32> {
    let mut g = vec![0.0f32; len];
    for (id, t) in &state.tribes {
        if *id == pov {
            continue;
        }
        for u in &t.units {
            if u.effects.contains(&polyfish::types::UnitEffect::Invisible) {
                continue;
            }
            let i = u.coords.idx as usize;
            if i < len {
                g[i] = 1.0;
            }
        }
    }
    g
}

/// End-of-episode tile ownership mapped to the sample's POV: +1 mine,
/// -1 any opponent, 0 unowned.
pub(crate) fn ownership_from_pov(final_owner: &[i32], pov: PlayerId) -> Vec<f32> {
    final_owner
        .iter()
        .map(|&o| {
            if o == pov {
                1.0
            } else if o != 0 {
                -1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// EXP_ELO_061 (Stage 3b): marginalize a macro root ballot into the
/// (stance[4], order[3*H*W]) soft targets `network.rs`'s
/// pi_macro_stance/pi_macro_order heads are shaped for. Visit-mass
/// weighted, normalized by total visits — stance sums to 1 (softmax
/// target), order entries land in [0,1] per tile/kind (sigmoid target,
/// non-exclusive by construction: a tile can accumulate visit mass from
/// multiple candidates that share that (kind, target) pair).
pub(crate) fn macro_policy_targets(
    candidates: &[polyfish::ai::oracle_macro::MacroGoal],
    visits: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    use polyfish::ai::features::MAP_SIZE;
    let board = MAP_SIZE * MAP_SIZE;
    let mut stance = vec![0.0f32; 4];
    let mut order = vec![0.0f32; 3 * board];
    let total: f32 = visits.iter().sum();
    if total <= 0.0 {
        return (stance, order);
    }
    for (goal, &v) in candidates.iter().zip(visits.iter()) {
        stance[goal.stance as usize] += v;
        for &(kind, target) in &goal.orders {
            if let Some(idx) = usize::try_from(target).ok().filter(|&t| t < board) {
                order[kind as usize * board + idx] += v;
            }
        }
    }
    for s in stance.iter_mut() {
        *s /= total;
    }
    for o in order.iter_mut() {
        *o = (*o / total).min(1.0);
    }
    (stance, order)
}

/// Stage 3b dedup (bug fix): gate `HistoryStep::macro_ballot` capture to
/// once per (turn, pov), mirroring the `--dump-macro-policy` JSONL path's
/// own dedup (`last_macro_policy_key`) — the ballot is stable for every ply
/// within a turn (the macro agent only re-searches on a new (turn, pov)),
/// so capturing it on every ply just duplicates the (stance, order) target
/// across every ply's distinct feature vector. An empty-candidates ballot
/// (no search has run yet) collapses to `None` here too — passing it
/// through as `Some` would hit the wrong branch downstream
/// (self_play.rs:4551-4555 treats any `Some` as a real decision and sets
/// `macro_mask=1.0`, which is wrong for an all-zero target) — and does not
/// advance `last_key`, so the next ply retries instead of the empty ballot
/// permanently poisoning this turn's capture.
pub(crate) fn macro_ballot_for_history_step(
    key: (i32, PlayerId),
    last_key: &mut Option<(i32, PlayerId)>,
    ballot: Option<(Vec<polyfish::ai::oracle_macro::MacroGoal>, Vec<f32>)>,
) -> Option<(Vec<polyfish::ai::oracle_macro::MacroGoal>, Vec<f32>)> {
    if *last_key == Some(key) {
        return None;
    }
    let ballot = ballot.filter(|(c, _)| !c.is_empty())?;
    *last_key = Some(key);
    Some(ballot)
}

/// Horizon-compression Stage 1a (EXP_ELO_120): gates the (expensive-ish,
/// ~9-10ms/call per EXP_ELO_086) `ceiling_for_goal` computation to once per
/// (turn, pov) — the same dedup shape as `macro_ballot_for_history_step`,
/// since the empire ceiling is stable for every ply within a turn (nothing
/// about the reachable economy changes mid-turn except via the moves this
/// very search is choosing among). Row-masked downstream like `macro_mask`,
/// not the aux-head per-file convention — presence varies per-row.
pub(crate) fn eco_ceiling_for_history_step(
    key: (i32, PlayerId),
    last_key: &mut Option<(i32, PlayerId)>,
    ceiling: Option<[f32; 4]>,
) -> Option<[f32; 4]> {
    if *last_key == Some(key) {
        return None;
    }
    *last_key = Some(key);
    ceiling
}

/// EXP_ELO_125 (piece 4): label capture for the cheap rollout-value
/// estimator. Same once-per-(turn,pov) dedup shape as
/// `eco_ceiling_for_history_step` — the only point where "pre-execution
/// state + the goal about to run" genuinely exists in real data is the
/// FIRST ply of a turn (later plies reflect partial execution of that same
/// turn, a different regime the new head is never asked about at
/// inference). Own dedicated `last_key`, not `macro_ballot`'s or
/// `eco_ceiling`'s -- this must fire regardless of which agent is running,
/// not gated to macro-seat rows only.
///
/// `value` should already be the priority-resolved label
/// (`micro_root_value.or(root_value).or(Some(calibrated_heur(heur_value)))`)
/// — this function only handles the dedup, not the source priority.
pub(crate) fn rollout_value_for_history_step(
    key: (i32, PlayerId),
    last_key: &mut Option<(i32, PlayerId)>,
    value: Option<f32>,
) -> Option<f32> {
    if *last_key == Some(key) {
        return None;
    }
    *last_key = Some(key);
    value
}

/// End-of-episode ground truth for the aux heads: per-tile owner ids,
/// per-player SPT, per-player researched-tech multi-hot, and per-player
/// territory tile count (aux_territory5's horizon-past-game-end fallback).
/// Read off the final state before it is dropped.
pub(crate) fn final_ground_truth(
    state: &GameState,
) -> (
    Vec<i32>,
    HashMap<PlayerId, i32>,
    HashMap<PlayerId, Vec<f32>>,
    HashMap<PlayerId, i32>,
    HashMap<PlayerId, f32>,
) {
// Aux-head ground truth; the final state is dropped when this returns.
let n_tiles = features::MAP_SIZE * features::MAP_SIZE;
let mut final_owner = vec![0i32; n_tiles];
for (idx, tile) in &state.tiles {
    let i = *idx as usize;
    if i < n_tiles {
        final_owner[i] = tile.owner;
    }
}
let mut final_spt = HashMap::new();
let mut final_tech = HashMap::new();
let mut final_territory = HashMap::new();
let mut final_army = HashMap::new();
for (id, t) in &state.tribes {
    final_spt.insert(*id, polyfish::functions::get_tribe_spt(&state, t));
    final_tech.insert(*id, tech_multihot(&t.tech_vanilla));
    let territory: i32 = t
        .cities
        .iter()
        .map(|c| polyfish::rules::economy::territory_tiles(state, c).count() as i32)
        .sum();
    final_territory.insert(*id, territory);
    final_army.insert(*id, polyfish::ai::evaluator::army::evaluate_army(state, *id));
}
    (final_owner, final_spt, final_tech, final_territory, final_army)
}

#[cfg(test)]
#[path = "labels_tests.rs"]
mod tests;
