//! Diagnostic engine for learned sequence ranking with exact observed move proposals.

use super::sequence_corpus::{ActionCorrection, ActorShard, ChunkTurn};
use super::{fork_panel, move_forks, *};
use crate::{DEFAULT_SEARCH_DEPTH, MAX_SEARCH_DEPTH};
#[path = "factual_actor_roots.rs"]
mod factual_actor_roots;
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
#[path = "arena_native_eval.rs"]
mod arena_native_eval;
#[path = "sequence_decode_audit.rs"]
mod sequence_decode_audit;
use polyfish::ai::mapper::DecomposedMapper;
use polyfish::{TurnRotation, research::observation};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

struct Root {
    seed: i64,
    game: Game,
    goals: Vec<Goal>,
}

struct Live {
    game: Game,
    moves: Vec<Box<dyn Move>>,
    id: usize,
    pov: i32,
    goal: Option<Goal>,
    plies: usize,
    endpoint: Option<i32>,
    catalog: Vec<Goal>,
    bots: [Strategist; 2],
    events: TerminalEvents,
    seed: i64,
    target: Option<Vec<f32>>,
    arena_stats: ArenaStats,
    chunks: Option<Box<ChunkTurn>>,
}

#[derive(Default, Serialize)]
struct ArenaStats {
    actions: usize,
    turns: usize,
    immediate_passes: usize,
    candidates: usize,
    #[serde(flatten)]
    native: Option<NativeStats>,
    #[serde(skip)]
    burst_stops: BTreeMap<&'static str, usize>,
}

#[derive(Default, Serialize)]
struct NativeStats {
    mid_turn_replans: usize,
    root_end_turn_on_replan: usize,
    end_turn_deferred: usize,
    end_turn_after_defer: usize,
    forced_end_turn_after_defer: usize,
    non_end_actions: usize,
    goal_turns_finished: usize,
    goals_achieved: usize,
    ranked_followups: usize,
    ranked_corrections: usize,
    #[serde(skip)]
    awaiting_replan: bool,
    #[serde(skip)]
    depth: usize,
    #[serde(skip)]
    end_turn_proposed: [usize; MAX_SEARCH_DEPTH],
    #[serde(skip)]
    end_turn_selected: [usize; MAX_SEARCH_DEPTH],
    #[serde(skip)]
    end_turn_executed: [usize; MAX_SEARCH_DEPTH],
}

const END_TURN: usize = DecomposedMapper::move_type_to_idx(MoveType::EndTurn);
const SEQUENCE_PAD: usize = 12;
type FollowupRanks = [Vec<[usize; 4]>];

pub(super) enum RankedFollowupFailure {
    Stop,
    Unplayable,
    EndTurn,
}

pub(super) fn choose_ranked_followup(
    legal: &[[usize; 4]],
    ranked: &[[usize; 4]],
) -> Result<usize, RankedFollowupFailure> {
    for suggestion in ranked {
        match suggestion[0] {
            SEQUENCE_PAD => return Err(RankedFollowupFailure::Stop),
            END_TURN => return Err(RankedFollowupFailure::EndTurn),
            _ => {}
        }
        if let Some(index) = legal.iter().position(|code| code == suggestion) {
            return Ok(index);
        }
    }
    Err(RankedFollowupFailure::Unplayable)
}

impl NativeStats {
    fn proposal(&mut self, moves: &[[usize; 4]], selected: bool) {
        if let Some(slot) = moves.iter().position(|code| code[0] == END_TURN) {
            self.end_turn_proposed[slot] += 1;
            self.end_turn_selected[slot] += usize::from(selected);
        }
    }

    fn execution(&mut self, start: usize, choices: usize, applied: &[[usize; 4]], deferred: bool) {
        let root_end = applied[0][0] == END_TURN;
        if start > 0 {
            self.mid_turn_replans += 1;
            self.root_end_turn_on_replan += usize::from(root_end);
        }
        if self.awaiting_replan && root_end {
            self.end_turn_after_defer += 1;
            self.forced_end_turn_after_defer += usize::from(choices == 1);
        }
        self.awaiting_replan = deferred;
        self.end_turn_deferred += usize::from(deferred);
        for (slot, code) in applied.iter().enumerate() {
            if code[0] == END_TURN {
                self.end_turn_executed[slot] += 1;
            } else {
                self.non_end_actions += 1;
            }
        }
    }
}

impl ArenaStats {
    fn add_to_row(&self, row: &mut Value) {
        row["actor"] = json!(self);
        if !self.burst_stops.is_empty() {
            row["burst_stops"] = json!(self.burst_stops);
        }
        // Keep the arena's summable actor counters separate from slot histograms.
        if let Some(native) = &self.native {
            let depth = if native.depth == 0 { DEFAULT_SEARCH_DEPTH } else { native.depth };
            row["end_turn_proposed"] = json!(native.end_turn_proposed[..depth]);
            row["end_turn_selected"] = json!(native.end_turn_selected[..depth]);
            row["end_turn_executed"] = json!(native.end_turn_executed[..depth]);
        }
    }

    fn record(&mut self, ply: usize, end_turn: bool, choices: usize, actions: usize) {
        self.actions += actions;
        if ply == 0 {
            self.turns += 1;
            self.immediate_passes += usize::from(end_turn && choices > 1);
        }
    }

    fn record_burst(&mut self, stop: BurstStop) {
        *self.burst_stops.entry(stop.name()).or_default() += 1;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BurstStop {
    CompletedPlan,
    IllegalMove,
    NoRankedLegalMove,
    SequenceStop,
    PlyLimit,
    FogReveal,
    Attack,
    Capture,
    NonStep,
    EndTurn,
    DeferredEndTurn,
    Terminal,
    TurnChanged,
}

impl BurstStop {
    fn name(self) -> &'static str {
        match self {
            Self::CompletedPlan => "completed_plan",
            Self::IllegalMove => "illegal_move",
            Self::NoRankedLegalMove => "no_ranked_legal_move",
            Self::SequenceStop => "sequence_stop",
            Self::PlyLimit => "ply_limit",
            Self::FogReveal => "fog_reveal",
            Self::Attack => "attack",
            Self::Capture => "capture",
            Self::NonStep => "non_step",
            Self::EndTurn => "end_turn",
            Self::DeferredEndTurn => "deferred_end_turn",
            Self::Terminal => "terminal",
            Self::TurnChanged => "turn_changed",
        }
    }
}

fn explored_tiles(game: &Game, pov: i32) -> usize {
    game.state
        .tiles
        .values()
        .filter(|t| t.explorers.contains(&pov))
        .count()
}

fn burst_stop_after_move(
    game: &Game,
    pov: i32,
    kind: MoveType,
    explored: usize,
) -> Option<BurstStop> {
    if is_game_over(&game.state) {
        return Some(BurstStop::Terminal);
    }
    Some(match kind {
        MoveType::EndTurn => BurstStop::EndTurn,
        MoveType::Attack => BurstStop::Attack,
        MoveType::Capture => BurstStop::Capture,
        MoveType::Step if explored_tiles(game, pov) != explored => BurstStop::FogReveal,
        MoveType::Step if game.current_player_id() != pov => BurstStop::TurnChanged,
        MoveType::Step => return None,
        _ => BurstStop::NonStep,
    })
}

struct Branch {
    game: Game,
    moves: Vec<Box<dyn Move>>,
    live: usize,
    valid: bool,
}

#[derive(Deserialize)]
struct Step {
    parent: usize,
    choice: Option<usize>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct AuditOptions {
    complete_turn: bool,
    capture_endpoint: bool,
    capture_prefixes: bool,
    stop_at_replan: bool,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Begin {
        roots: Vec<usize>,
    },
    DenseRoots,
    Goals {
        choices: Vec<Option<usize>>,
    },
    ArenaBegin {
        #[serde(default)]
        compact: bool,
        #[serde(default)]
        packed: bool,
    },
    ArenaCommitSequence {
        sequences: Vec<Vec<[usize; 4]>>,
    },
    ArenaCommit {
        choices: Vec<Option<usize>>,
    },
    ArenaStrategist {
        choices: Vec<Option<usize>>,
        #[serde(default)]
        standalone: bool,
    },
    NativePlan {
        #[serde(default)]
        choices: Option<Vec<usize>>,
    },
    NativeSearch,
    ArenaNativeStep {
        single_move: bool,
        #[serde(default)]
        stop_after_turn: bool,
        #[serde(default)]
        trace_moves: bool,
    },
    TraceSavedTurn {
        sequences: Vec<Option<Vec<[usize; 4]>>>,
    },
    NativeTimings,
    AuditMany {
        sequences: Vec<Vec<Vec<[usize; 4]>>>,
        #[serde(default)]
        reply: bool,
        #[serde(flatten)]
        options: AuditOptions,
    },
    SequenceDecodeAudit {
        vocabulary: Vec<[usize; 4]>,
        boards: Vec<Vec<sequence_decode_audit::RankedRoot>>,
        widths: Vec<usize>,
        decoder_nodes: usize,
        oracle_nodes: usize,
    },
    Audit {
        sequences: Vec<Vec<[usize; 4]>>,
        #[serde(default)]
        reply: bool,
    },
    Imagine {
        first: bool,
        steps: Vec<Step>,
    },
    Commit {
        choices: Vec<Option<usize>>,
    },
    Results,
    Timings,
}

impl Request {
    fn name(&self) -> &'static str {
        match self {
            Self::Begin { .. } => "begin",
            Self::DenseRoots => "dense_roots",
            Self::ArenaBegin { .. } => "arena_begin",
            Self::ArenaCommitSequence { .. } => "arena_commit_sequence",
            Self::ArenaCommit { .. } => "arena_commit",
            Self::ArenaStrategist { .. } => "arena_strategist",
            Self::NativePlan { .. } => "native_plan",
            Self::NativeSearch => "native_search",
            Self::ArenaNativeStep { .. } => "arena_native_step",
            Self::TraceSavedTurn { .. } => "trace_saved_turn",
            Self::NativeTimings => "native_timings",
            Self::AuditMany { .. } => "audit_many",
            Self::SequenceDecodeAudit { .. } => "sequence_decode_audit",
            Self::Audit { .. } => "audit",
            Self::Goals { .. } => "goals",
            Self::Imagine { .. } => "imagine",
            Self::Commit { .. } => "commit",
            Self::Results => "results",
            Self::Timings => "timings",
        }
    }
}

#[derive(Default, Serialize)]
struct Timing {
    calls: usize,
    seconds: f64,
}

impl Timing {
    fn record(&mut self, start: Instant) {
        self.calls += 1;
        self.seconds += start.elapsed().as_secs_f64();
    }
}

#[derive(Default, Serialize)]
struct Timings {
    handlers: BTreeMap<&'static str, Timing>,
    send: BTreeMap<&'static str, Timing>,
    request_parse: Timing,
    shadow_simulation: Timing,
    shadow_legal: Timing,
    shadow_observation: Timing,
    live_legal: Timing,
}

fn codes(moves: &[Box<dyn Move>]) -> Vec<[usize; 4]> {
    moves.iter().map(|mv| move_code(mv.as_ref(), 11)).collect()
}

pub(super) fn progress(game: &Game, pov: i32, goal: &Goal) -> i32 {
    let tribe = &game.state.tribes[&pov];
    let distance = tribe
        .units
        .iter()
        .map(|unit| {
            let site = unit.coords.idx;
            (site % 11 - goal.tile % 11)
                .abs()
                .max((site / 11 - goal.tile / 11).abs())
        })
        .min()
        .unwrap_or(11);
    match goal.kind {
        0 => -distance,
        1 => {
            let own = tribe.cities.iter().any(|city| city.idx == goal.tile);
            i32::from(own) * (1 + i32::from(distance == 0))
        }
        2 => (tribe.stars - goal.reserve).min(0),
        _ => unreachable!("goal catalog uses three kinds"),
    }
}

fn roots_for(
    args: &Args,
    entry: SeedEntry,
    input: &Path,
    dense: bool,
) -> Result<Vec<Root>, String> {
    let mut saved =
        move_forks::read_panel(&input.join(format!("{}.jsonl.gz", entry.seed)), entry.seed)?;
    let policy = move_forks::prefix_policy(&saved)?;
    let first_saved_turn = saved.keys().next().map(|(turn, _)| *turn);
    let mut game = seed_game(entry, args.max_turns);
    let mut encoder = Encoder::new(false);
    let mut events = TerminalEvents::default();
    let mut bots = std::array::from_fn(|_| Strategist::new());
    let mut roots = Vec::new();
    while !saved.is_empty() && !is_game_over(&game.state) {
        let pov = game.current_player_id();
        if let Some(rows) = saved.remove(&(game.turn(), pov)) {
            let frame = encoder.frame(&game, pov, false)?;
            if rows
                .iter()
                .any(|row| row.turn.states.first() != Some(&frame))
            {
                return Err(format!(
                    "saved root mismatch for seed {} turn {}",
                    entry.seed,
                    game.turn()
                ));
            }
            if !dense {
                roots.push(Root {
                    seed: entry.seed,
                    game: game.clone(),
                    goals: rows[0].catalog.clone(),
                });
            }
        } else if dense && first_saved_turn.is_some_and(|turn| game.turn() >= turn) {
            roots.push(Root {
                seed: entry.seed,
                game: game.clone(),
                goals: catalog(&observation(&game, pov).state, pov),
            });
        }
        if !saved.is_empty() {
            fork_panel::fixed_turn(&mut game, &mut events, policy, &mut bots)?;
        }
    }
    if !saved.is_empty() {
        return Err(format!(
            "game ended before reaching all roots on {}",
            entry.seed
        ));
    }
    Ok(roots)
}

fn observed_live(
    live: &mut Live,
    encoder: &mut Encoder,
    stats: &mut Timings,
) -> Result<Value, String> {
    if let Some(endpoint) = live.endpoint {
        live.moves.clear();
        return Ok(json!({"progress": endpoint, "moves": []}));
    }
    let view = observation(&live.game, live.pov);
    let started = Instant::now();
    live.moves = legal_in_view(&live.game, &view);
    stats.live_legal.record(started);
    if live.plies + 1 == MAX_PLIES {
        live.moves.retain(|mv| mv.move_type() == MoveType::EndTurn);
    }
    if live.moves.is_empty() {
        return Err("live actor has no legal action".into());
    }
    let frame = encoder.observed_frame(&live.game, &view.state, live.pov, false)?;
    Ok(json!({"frame": frame, "moves": codes(&live.moves)}))
}

fn advance(
    game: &Game,
    moves: &[Box<dyn Move>],
    step: Step,
    live: usize,
    valid: bool,
    stats: &mut Timings,
) -> Result<Branch, String> {
    let started = Instant::now();
    let mut game = game.clone();
    let mut valid = valid;
    let mut needs_moves = false;
    if let Some(index) = step.choice {
        let mv = moves
            .get(index)
            .ok_or("imagined choice is outside its legal list")?;
        if mv.move_type() != MoveType::EndTurn {
            let action = Action::from_move(mv.as_ref()).map_err(|e| e.to_string())?;
            let pov = game.current_player_id();
            valid = game.simulate(&action, TurnRotation::SamePlayer).is_ok();
            needs_moves = valid && !is_game_over(&game.state) && game.current_player_id() == pov;
        }
    } else if !moves.is_empty() {
        return Err("live imagined path needs an action".into());
    }
    stats.shadow_simulation.record(started);
    let moves = if needs_moves {
        let started = Instant::now();
        let mut moves = game.legal_moves();
        moves.retain(|mv| mv.move_type() != MoveType::Resign);
        moves.sort_by_cached_key(|mv| mv.serialize().to_string());
        stats.shadow_legal.record(started);
        moves
    } else {
        Vec::new()
    };
    Ok(Branch {
        game,
        moves,
        live,
        valid,
    })
}

pub(super) fn pack_base64(frame: &Frame) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::new();
    for f in frame
        .observation
        .iter()
        .chain(frame.nodes.iter().flatten())
        .chain(frame.village.iter())
    {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    let mut result = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        result.push(ALPHABET[((n >> 18) & 63) as usize] as char);
        result.push(ALPHABET[((n >> 12) & 63) as usize] as char);
        result.push(if chunk.len() > 1 {
            ALPHABET[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        result.push(if chunk.len() > 2 {
            ALPHABET[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    result
}

fn audit_path(
    b: &Live,
    seq: &[[usize; 4]],
    reply_policy: Option<FixedPolicy>,
) -> Result<Value, String> {
    audit_path_with_options(b, seq, reply_policy, &AuditOptions::default())
}

#[derive(Serialize)]
struct AuditPrefixState {
    packed: String,
    legal: Vec<[usize; 4]>,
    progress: i32,
}

fn audit_choices(game: &Game, view: &Game, pov: i32, forced_pass: bool) -> Vec<Box<dyn Move>> {
    if is_game_over(&game.state) || game.current_player_id() != pov {
        return Vec::new();
    }
    let mut moves = legal_in_view(game, view);
    if forced_pass {
        moves.retain(|mv| mv.move_type() == MoveType::EndTurn);
    }
    moves
}

fn audit_prefix_state(
    game: &Game,
    view: &Game,
    moves: &[Box<dyn Move>],
    pov: i32,
    goal: &Goal,
) -> Result<AuditPrefixState, String> {
    let frame = Encoder::new(false).observed_frame(game, &view.state, pov, false)?;
    Ok(AuditPrefixState {
        packed: pack_base64(&frame),
        legal: codes(moves),
        progress: progress(game, pov, goal),
    })
}

fn audit_path_with_options(
    b: &Live,
    seq: &[[usize; 4]],
    reply_policy: Option<FixedPolicy>,
    options: &AuditOptions,
) -> Result<Value, String> {
    const ATTACK: usize = DecomposedMapper::move_type_to_idx(MoveType::Attack);
    const STEP: usize = DecomposedMapper::move_type_to_idx(MoveType::Step);
    const CAPTURE: usize = DecomposedMapper::move_type_to_idx(MoveType::Capture);
    let mut position_status = vec!["unreached"; seq.len()];
    if is_game_over(&b.game.state) {
        let mut result = json!({"terminal": true, "stop_reason": "terminal",
            "position_status": position_status});
        if options.capture_prefixes {
            result["prefix_states"] = json!([]);
        }
        return Ok(result);
    }
    let goal = b.goal.as_ref().ok_or("audit board has no goal")?;
    let mut game = b.game.clone();
    let start = progress(&game, b.pov, goal);
    let mut legal = 0;
    let mut stop = "completed_plan";
    let mut conflicts = Vec::new();
    let mut pending_end_turn = None;
    let mut prefix_states = Vec::new();
    let at_ply_limit = |applied| options.stop_at_replan && b.plies + applied + 1 >= MAX_PLIES;
    for (code, status) in seq.iter().zip(&mut position_status) {
        if game.current_player_id() != b.pov {
            stop = "turn_changed";
            break;
        }
        let forced_pass = at_ply_limit(legal);
        if forced_pass && code[0] != END_TURN {
            stop = BurstStop::PlyLimit.name();
            break;
        }
        let view = observation(&game, b.pov);
        let moves = audit_choices(&game, &view, b.pov, forced_pass);
        if options.capture_prefixes {
            prefix_states.push(audit_prefix_state(&game, &view, &moves, b.pov, goal)?);
        }
        let Some(mv) = moves
            .into_iter()
            .find(|m| move_code(m.as_ref(), 11) == *code)
        else {
            *status = "illegal";
            stop = "illegal_move";
            let [action, source, target, _] = *code;
            let source_unit = polyfish::functions::get_unit_at(&view.state, source as i32);
            let target_unit = polyfish::functions::get_unit_at(&view.state, target as i32);
            if matches!(action, ATTACK | STEP | CAPTURE)
                && source_unit.is_none_or(|unit| unit.owner != b.pov)
            {
                conflicts.push("missing_own_source");
            }
            if action == STEP && target_unit.is_some() {
                conflicts.push("occupied_step_destination");
            }
            if action == ATTACK && target_unit.is_none_or(|unit| unit.owner == b.pov) {
                conflicts.push("missing_enemy_target");
            }
            break;
        };
        let kind = mv.move_type();
        let explored = if options.stop_at_replan && kind == MoveType::Step {
            explored_tiles(&game, b.pov)
        } else {
            0
        };
        if (options.capture_endpoint || options.capture_prefixes) && kind == MoveType::EndTurn {
            pending_end_turn = Some(mv);
        } else if commit(&mut game, mv.as_ref()).is_err() {
            *status = "illegal";
            stop = "commit_failed";
            break;
        }
        legal += 1;
        *status = "legal";
        let reason = if pending_end_turn.is_some() {
            Some(BurstStop::EndTurn)
        } else if options.stop_at_replan {
            burst_stop_after_move(&game, b.pov, kind, explored)
        } else if is_game_over(&game.state) {
            Some(BurstStop::Terminal)
        } else if kind == MoveType::EndTurn {
            Some(BurstStop::EndTurn)
        } else if game.current_player_id() != b.pov {
            Some(BurstStop::TurnChanged)
        } else {
            None
        };
        if let Some(reason) = reason {
            stop = reason.name();
            break;
        }
    }
    // The last committed non-pass action may have ended the loop before its state was captured.
    let committed = legal - usize::from(pending_end_turn.is_some());
    if options.capture_prefixes && prefix_states.len() == committed {
        let view = observation(&game, b.pov);
        let moves = audit_choices(&game, &view, b.pov, at_ply_limit(committed));
        prefix_states.push(audit_prefix_state(&game, &view, &moves, b.pov, goal)?);
    }
    let mut result = json!({"legal_prefix": legal, "length": seq.len(), "start_progress": start,
        "end_progress": progress(&game, b.pov, goal), "stop_reason": stop,
        "position_status": position_status, "observed_conflicts": conflicts});
    if options.capture_endpoint {
        let packed = if let Some(state) = prefix_states.last() {
            state.packed.clone()
        } else {
            let frame = Encoder::new(false).frame(&game, b.pov, false)?;
            pack_base64(&frame)
        };
        result["endpoint_packed"] = json!(packed);
    }
    if options.capture_prefixes {
        result["prefix_states"] = json!(prefix_states);
    }
    if let Some(mv) = pending_end_turn.filter(|_| reply_policy.is_some()) {
        drop(commit(&mut game, mv.as_ref())?);
    }
    if options.complete_turn {
        let policy = reply_policy.ok_or("complete audit requires a fixed reply policy")?;
        let mut events = b.events.clone();
        let mut bots = b.bots.each_ref().map(Strategist::fork);
        if !is_game_over(&game.state) && game.current_player_id() == b.pov {
            fork_panel::fixed_turn(&mut game, &mut events, policy, &mut bots)?;
        }
        if !is_game_over(&game.state) && game.current_player_id() != b.pov {
            fork_panel::fixed_turn(&mut game, &mut events, policy, &mut bots)?;
        }
        result["reply_progress"] = json!(progress(&game, b.pov, goal));
        if is_game_over(&game.state) {
            result["reply_outcome"] = json!(result_of(&game, b.pov).0);
        } else {
            let view = observation(&game, b.pov);
            let frame = Encoder::new(false).observed_frame(&game, &view.state, b.pov, false)?;
            result["packed"] = json!(pack_base64(&frame));
        }
        return Ok(result);
    }
    if let Some(policy) = reply_policy {
        let reply_start = if is_game_over(&game.state) {
            "terminal"
        } else if stop == "end_turn" {
            "end_turn"
        } else if game.current_player_id() == b.pov {
            let view = observation(&game, b.pov);
            let moves = legal_in_view(&game, &view);
            if let Some(end_turn) = moves.iter().find(|m| m.move_type() == MoveType::EndTurn) {
                drop(commit(&mut game, end_turn.as_ref())?);
                "hold_then_end_turn"
            } else {
                "forced_choice"
            }
        } else {
            "turn_changed"
        };
        let mut reply_progress = None;
        if !is_game_over(&game.state) && game.current_player_id() != b.pov {
            let mut events = b.events.clone();
            let mut bots = b.bots.each_ref().map(Strategist::fork);
            fork_panel::fixed_turn(&mut game, &mut events, policy, &mut bots)?;
            reply_progress = Some(progress(&game, b.pov, goal));
        }
        result["reply_start"] = json!(reply_start);
        result["reply_progress"] = json!(reply_progress);
    }
    Ok(result)
}

/// Apply a planned prefix to the real board, stopping after information-changing actions.
fn apply_real_sequence(
    board: &mut Live,
    sequence: &[[usize; 4]],
    defer_followup_end_turn: bool,
) -> Result<(usize, BurstStop), String> {
    let (burst, stop) = apply_native_prefix(board, sequence, None, defer_followup_end_turn)?;
    Ok((burst.len, stop))
}

#[derive(Default)]
struct CommittedBurst {
    codes: [[usize; 4]; MAX_SEARCH_DEPTH],
    len: usize,
    corrections: usize,
}

fn apply_native_prefix(
    board: &mut Live,
    sequence: &[[usize; 4]],
    ranked: Option<&FollowupRanks>,
    defer_followup_end_turn: bool,
) -> Result<(CommittedBurst, BurstStop), String> {
    let steps = ranked
        .filter(|_| !sequence.is_empty())
        .map_or(sequence.len(), |ranks| ranks.len() + 1);
    if steps > MAX_SEARCH_DEPTH || sequence.len() > steps {
        return Err("invalid length for the native sequence or its ranked follow-ups".into());
    }
    let start = board.plies;
    let game = &mut board.game;
    let pov = board.pov;
    let mut burst = CommittedBurst::default();
    let mut corrections = Vec::new();
    let stop = 'play: {
        for slot in 0..steps {
            if is_game_over(&game.state) {
                break 'play BurstStop::Terminal;
            }
            if game.current_player_id() != pov {
                break 'play BurstStop::TurnChanged;
            }
            let view = observation(game, pov);
            let mut moves = legal_in_view(game, &view);
            let forced_pass = board.plies + 1 >= MAX_PLIES;
            if forced_pass {
                moves.retain(|m| m.move_type() == MoveType::EndTurn);
            }
            let (code, index, rejected) = if let Some(ranks) = ranked.filter(|_| slot > 0) {
                if forced_pass {
                    break 'play BurstStop::PlyLimit;
                }
                let legal = codes(&moves);
                let row = &ranks[slot - 1];
                let preferred = row.first().copied();
                let index = match choose_ranked_followup(&legal, row) {
                    Ok(index) => index,
                    Err(RankedFollowupFailure::Stop) => break 'play BurstStop::SequenceStop,
                    Err(RankedFollowupFailure::Unplayable) => {
                        break 'play BurstStop::NoRankedLegalMove;
                    }
                    Err(RankedFollowupFailure::EndTurn) => {
                        return Err("ranked follow-up included EndTurn".into());
                    }
                };
                let code = legal[index];
                (code, index, preferred.filter(|&first| first != code))
            } else {
                let code = sequence[slot];
                let Some(index) = moves
                    .iter()
                    .position(|mv| move_code(mv.as_ref(), 11) == code)
                else {
                    break 'play if forced_pass && code[0] != END_TURN {
                        BurstStop::PlyLimit
                    } else {
                        BurstStop::IllegalMove
                    };
                };
                (code, index, None)
            };
            let mv = &moves[index];
            if mv.move_type() == MoveType::EndTurn {
                // Only interrupt a legal continuation after making real progress on this board.
                if defer_followup_end_turn && burst.len > 0 {
                    break 'play BurstStop::DeferredEndTurn;
                }
                board.endpoint = board.goal.as_ref().map(|goal| progress(game, pov, goal));
            }
            let kind = mv.move_type();
            let explored = if kind == MoveType::Step {
                explored_tiles(game, pov)
            } else {
                0
            };
            if let Some(turn) = &mut board.chunks {
                turn.observe(game, &view, &moves, &board.catalog, board.plies)?;
            }
            board.events.apply(game, mv.as_ref())?;
            if let Some(turn) = &mut board.chunks {
                turn.committed(game, code)?;
                if let Some(preferred) = rejected {
                    corrections.push(ActionCorrection {
                        slot,
                        preferred,
                        committed: code,
                    });
                }
            }
            board.plies += 1;
            burst.codes[burst.len] = code;
            burst.len += 1;
            burst.corrections += usize::from(rejected.is_some());
            if let Some(stop) = burst_stop_after_move(game, pov, kind, explored) {
                break 'play stop;
            }
        }
        BurstStop::CompletedPlan
    };
    if ranked.is_some()
        && burst.len > 0
        && burst.codes[0][0] != END_TURN
        && let Some(turn) = &mut board.chunks
    {
        let goal = board.goal.as_ref().ok_or("ranked dispatch has no goal")?;
        turn.close_dispatch(start, goal, corrections)?;
    }
    Ok((burst, stop))
}

fn fulfilled(goal: &Goal, endpoint: i32) -> bool {
    endpoint == if goal.kind == 1 { 2 } else { 0 }
}

fn trace_saved_turn(board: &Live, sequence: Option<&[[usize; 4]]>) -> Result<Value, String> {
    let mut game = board.game.clone();
    let mut events = TerminalEvents::default();
    let mut bots = std::array::from_fn(|_| Strategist::new());
    let goal = board.goal.as_ref().ok_or("trace needs a fixed goal")?;
    let pov = board.pov;
    let start = super::trace_state(&game, &events);
    let start_progress = progress(&game, pov, goal);
    let mut actions = Vec::new();
    for ply in 0..MAX_PLIES {
        let view = observation(&game, pov);
        let legal = legal_in_view(&game, &view);
        let picked = match sequence {
            Some(codes) => {
                let expected = codes.get(ply).ok_or("trace sequence ended before the turn")?;
                legal.iter().position(|mv| move_code(mv.as_ref(), 11) == *expected)
            }
            None if ply + 1 == MAX_PLIES => legal.iter().position(|mv| mv.move_type() == MoveType::EndTurn),
            None => fork_panel::strategist_index(&mut bots[(pov - 1) as usize], &view, goal, &legal),
        }
        .ok_or("trace move is outside the legal list")?;
        let mv = legal[picked].as_ref();
        let ending = mv.move_type() == MoveType::EndTurn;
        let mut row = json!({"code":move_code(mv, 11), "description":mv.describe(&game.state),
            "command":mv.serialize(), "source_unit":super::trace_unit(&game, mv.source_idx()),
            "target_unit":super::trace_unit(&game, mv.target_idx()), "legal_count":legal.len()});
        let before_handoff = ending.then(|| (progress(&game, pov, goal), super::trace_state(&game, &events)));
        events.apply(&mut game, mv)?;
        row["target_after"] = json!(super::trace_unit(&game, mv.target_idx()));
        row["goal_progress"] = json!(before_handoff.as_ref().map_or_else(
            || progress(&game, pov, goal), |(progress, _)| *progress));
        actions.push(row);
        if ending || is_game_over(&game.state) || game.current_player_id() != pov {
            if sequence.is_some_and(|codes| codes.len() != actions.len()) {
                return Err("trace sequence contains actions after the turn".into());
            }
            let (endpoint, end) = before_handoff
                .unwrap_or_else(|| (progress(&game, pov, goal), super::trace_state(&game, &events)));
            if !is_game_over(&game.state) && game.current_player_id() != pov {
                fork_panel::fixed_turn(&mut game, &mut events, FixedPolicy::Strategist, &mut bots)?;
            }
            return Ok(json!({"id":board.id, "seed":board.seed, "seat":pov, "turn":board.game.turn(),
                "goal":goal, "start_progress":start_progress, "progress":endpoint,
                "achieved":fulfilled(goal, endpoint), "start":start, "actions":actions, "end":end,
                "reply_progress":progress(&game, pov, goal), "reply":super::trace_state(&game, &events)}));
        }
    }
    Err("trace exceeded the own-turn action guard".into())
}

fn completed_turn_row(board: &Live) -> Result<Value, String> {
    let endpoint = board.endpoint.ok_or("missing native turn endpoint")?;
    let goal = board.goal.as_ref().ok_or("missing native turn goal")?;
    let mut row = json!({"turn_done": true, "terminal": is_game_over(&board.game.state),
        "id": board.id, "seat": board.pov, "seed": board.seed,
        "progress": endpoint, "achieved": fulfilled(goal, endpoint)});
    board.arena_stats.add_to_row(&mut row);
    Ok(row)
}

#[derive(Clone, Copy)]
struct NativeExecution {
    single_move: bool,
    stop_after_turn: bool,
    trace_moves: bool,
    defer_followup_end_turn: bool,
    policy: FixedPolicy,
}

fn execute_native(
    b: &mut Live,
    root_index: usize,
    path: &[[usize; 4]],
    ranked: Option<&FollowupRanks>,
    candidates: usize,
    mode: NativeExecution,
) -> Result<Value, String> {
    let first = b
        .moves
        .get(root_index)
        .ok_or("native root index is invalid")?;
    if path.first() != Some(&move_code(first.as_ref(), 11)) {
        return Err("native root code and legal index differ".into());
    }
    let start = b.plies;
    let end = first.move_type() == MoveType::EndTurn;
    let (burst, stop) = if mode.single_move {
        if ranked.is_some() {
            return Err("ranked follow-ups require burst execution".into());
        }
        if end {
            b.endpoint = b.goal.as_ref().map(|goal| progress(&b.game, b.pov, goal));
        }
        b.events.apply(&mut b.game, first.as_ref())?;
        b.plies += 1;
        let mut burst = CommittedBurst {
            len: 1,
            ..CommittedBurst::default()
        };
        burst.codes[0] = path[0];
        (burst, None)
    } else {
        let (burst, stop) = apply_native_prefix(b, path, ranked, mode.defer_followup_end_turn)?;
        (burst, Some(stop))
    };
    let applied = burst.len;
    if applied == 0 {
        return Err("native first action did not execute".into());
    }
    b.arena_stats.record(start, end, b.moves.len(), applied);
    b.arena_stats.candidates += candidates;
    if let Some(stop) = stop {
        b.arena_stats.record_burst(stop);
    }
    let stats = b.arena_stats.native.get_or_insert_default();
    stats.execution(
        start,
        b.moves.len(),
        &burst.codes[..applied],
        stop == Some(BurstStop::DeferredEndTurn),
    );
    if ranked.is_some() {
        stats.ranked_followups += applied - 1;
        stats.ranked_corrections += burst.corrections;
    }
    if b.endpoint.is_some() || is_game_over(&b.game.state) || b.game.current_player_id() != b.pov {
        let goal = b.goal.as_ref().ok_or("native turn has no goal")?;
        // Non-EndTurn terminal actions have no pre-handoff sample.
        let endpoint = *b
            .endpoint
            .get_or_insert_with(|| progress(&b.game, b.pov, goal));
        stats.goal_turns_finished += 1;
        stats.goals_achieved += usize::from(fulfilled(goal, endpoint));
    }
    let mut row = if mode.stop_after_turn && b.endpoint.is_some() {
        b.moves.clear();
        completed_turn_row(b)?
    } else {
        let new_turn = !mode.stop_after_turn && finish_round(b, mode.policy)?;
        let mut row = arena_row(b, new_turn, true, false)?;
        row.as_object_mut()
            .ok_or("invalid arena row")?
            .remove("moves");
        if mode.stop_after_turn {
            row["turn_done"] = json!(false);
        }
        row
    };
    row["applied"] = json!(applied);
    row["candidates"] = json!(candidates);
    if mode.trace_moves {
        row["committed_moves"] = json!(burst.codes[..applied]);
    }
    if let Some(stop) = stop {
        row["burst_stop"] = json!(stop.name());
    }
    Ok(row)
}

fn finish_round(board: &mut Live, policy: FixedPolicy) -> Result<bool, String> {
    if !is_game_over(&board.game.state) && board.game.current_player_id() != board.pov {
        fork_panel::fixed_turn(&mut board.game, &mut board.events, policy, &mut board.bots)?;
        board.plies = 0;
        board.endpoint = None;
        board.goal = None;
        board.target = None;
        return Ok(true);
    }
    Ok(false)
}

fn arena_row(
    board: &mut Live,
    new_turn: bool,
    compact: bool,
    packed: bool,
) -> Result<Value, String> {
    if is_game_over(&board.game.state) {
        board.moves.clear();
        let (outcome, score, elimination) = result_of(&board.game, board.pov);
        let mut row = json!({"terminal": true, "id": board.id, "seed": board.seed,
            "seat": board.pov, "turn": board.game.turn(), "outcome": outcome,
            "score_result": score, "elimination": elimination, "moves": []});
        board.arena_stats.add_to_row(&mut row);
        return Ok(row);
    }
    let view = observation(&board.game, board.pov);
    if new_turn {
        board.catalog = catalog(&view.state, board.pov);
    }
    let mut row = if compact {
        board.moves = legal_in_view(&board.game, &view);
        if board.plies + 1 >= MAX_PLIES {
            board.moves.retain(|m| m.move_type() == MoveType::EndTurn);
        }
        if board.moves.is_empty() {
            return Err("live actor has no legal action".into());
        }
        json!({"moves": codes(&board.moves)})
    } else {
        let mut stats = Timings::default();
        let mut encoder = Encoder::new(false);
        observed_live(board, &mut encoder, &mut stats)?
    };
    if packed {
        let frame =
            Encoder::new(false).observed_frame(&board.game, &view.state, board.pov, false)?;
        row["packed"] = json!(pack_base64(&frame));
    }
    row["terminal"] = json!(false);
    row["id"] = json!(board.id);
    row["seed"] = json!(board.seed);
    row["seat"] = json!(board.pov);
    row["turn"] = json!(board.game.turn());
    if new_turn {
        row["goals"] = json!(board.catalog);
    }
    Ok(row)
}

pub(crate) fn run(args: &Args) -> Result<(), String> {
    #[cfg(all(feature = "metal-eval", target_os = "macos"))]
    let defer_followup_end_turn =
        std::env::var("POLYFISH_PILOT_DEFER_FOLLOWUP_ENDTURN").as_deref() == Ok("1");
    #[cfg(all(feature = "metal-eval", target_os = "macos"))]
    if defer_followup_end_turn && crate::ranked_followup_width()?.is_some() {
        return Err("ranked follow-ups require the follow-up EndTurn mask without deferral".into());
    }
    let entries = seeds(args)?;
    let mut chunks = args
        .actor_chunks_split
        .as_deref()
        .map(|split| ActorShard::open(args, split, &entries))
        .transpose()?;
    let workers = pool(args)?;
    let load_roots = |input, dense| -> Result<Vec<Root>, String> {
        Ok(workers
            .install(|| {
                entries
                    .par_iter()
                    .map(|&entry| match (args.factual_roots_per_game, dense) {
                        (Some(count), false) => factual_actor_roots::load(args, entry, input, count),
                        (Some(_), true) => Err("complete game replay already samples factual roots".into()),
                        (None, _) => roots_for(args, entry, input, dense),
                    })
                    .collect::<Result<Vec<_>, String>>()
            })?
            .into_iter()
            .flatten()
            .collect())
    };
    let root_metadata = |offset, roots: &[Root]| -> Vec<Value> {
        roots
            .iter()
            .enumerate()
            .map(|(id, root)| {
                json!({"id": offset + id, "seed": root.seed, "turn": root.game.turn(),
                   "seat": root.game.current_player_id()})
            })
            .collect()
    };
    let mut roots = match args.replay_input.as_deref() {
        Some(input) => load_roots(input, false)?,
        None => Vec::new(),
    };
    let exact_root_count = roots.len();
    let mut loaded_dense = false;
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    let send = |output: &mut std::io::BufWriter<_>, value: Value| -> Result<(), String> {
        serde_json::to_writer(&mut *output, &value).map_err(|e| e.to_string())?;
        writeln!(output)
            .and_then(|_| output.flush())
            .map_err(|e| e.to_string())
    };
    send(&mut output, json!(root_metadata(0, &roots)))?;

    let mut encoder = Encoder::new(false);
    let mut live: Vec<Live> = Vec::new();
    let mut branches: Vec<Branch> = Vec::new();
    let mut stats = Timings::default();
    let mut compact = false;
    let mut packed = false;
    #[cfg(all(feature = "metal-eval", target_os = "macos"))]
    let mut native: Option<arena_native_eval::NativeEval> = None;
    for line in std::io::stdin().lock().lines() {
        let started = Instant::now();
        let request: Request =
            serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let op = request.name();
        if args.actor_chunks_split.is_some() {
            let allowed = match &request {
                Request::ArenaBegin { .. } => live.is_empty(),
                Request::NativePlan { choices: None }
                | Request::ArenaNativeStep {
                    single_move: false,
                    stop_after_turn: false,
                    trace_moves: false,
                } => !live.is_empty() && chunks.is_some(),
                Request::NativeTimings | Request::Timings => true,
                _ => false,
            };
            if !allowed {
                return Err(format!(
                    "A1 capture requires a single native burst arena, got {op}"
                ));
            }
        }
        if let Request::Timings = request {
            send(&mut output, json!(std::mem::take(&mut stats)))?;
            continue;
        }
        stats.request_parse.record(started);
        let started = Instant::now();
        let reply = match request {
            Request::DenseRoots => {
                if !loaded_dense {
                    let input = args
                        .replay_input
                        .as_deref()
                        .ok_or("dense audit needs a replay archive")?;
                    roots.extend(load_roots(input, true)?);
                    loaded_dense = true;
                }
                json!(root_metadata(exact_root_count, &roots[exact_root_count..]))
            }
            Request::Begin { roots: ids } => {
                live.clear();
                branches.clear();
                let mut rows = Vec::new();
                for id in ids {
                    let root = roots.get(id).ok_or("invalid root index")?;
                    let mut board = Live {
                        id,
                        game: root.game.clone(),
                        moves: Vec::new(),
                        goal: None,
                        pov: root.game.current_player_id(),
                        plies: 0,
                        endpoint: None,
                        catalog: root.goals.clone(),
                        bots: std::array::from_fn(|_| Strategist::new()),
                        events: TerminalEvents::default(),
                        seed: root.seed,
                        target: None,
                        arena_stats: ArenaStats::default(),
                        chunks: None,
                    };
                    let mut row = observed_live(&mut board, &mut encoder, &mut stats)?;
                    row["goals"] = json!(root.goals);
                    row["goal_progress"] = json!(
                        root.goals
                            .iter()
                            .map(|goal| progress(&root.game, board.pov, goal))
                            .collect::<Vec<_>>()
                    );
                    rows.push(row);
                    live.push(board);
                }
                json!(rows)
            }
            Request::Goals { choices } => {
                if choices.len() != live.len() {
                    return Err("goal count differs from live board count".into());
                }
                for (row, choice) in live.iter_mut().zip(choices) {
                    if let Some(choice) = choice {
                        row.goal =
                            Some(row.catalog.get(choice).ok_or("invalid goal index")?.clone());
                    } else if row.goal.is_none() && !is_game_over(&row.game.state) {
                        return Err("missing goal for active board".into());
                    }
                }
                json!(null)
            }
            Request::TraceSavedTurn { sequences } => {
                if sequences.len() != live.len() {
                    return Err("trace count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter()
                        .zip(sequences.par_iter())
                        .map(|(board, sequence)| trace_saved_turn(board, sequence.as_deref()))
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::Imagine { first, steps } => {
                let next = workers.install(|| {
                    steps
                        .into_par_iter()
                        .map(|step| {
                            let mut local_stats = Timings::default();
                            if first {
                                let index = step.parent;
                                let row = live.get(index).ok_or("invalid live index")?;
                                let started = Instant::now();
                                let view = observation(&row.game, row.pov);
                                local_stats.shadow_observation.record(started);
                                advance(&view, &row.moves, step, index, true, &mut local_stats)
                            } else {
                                let parent =
                                    branches.get(step.parent).ok_or("invalid branch index")?;
                                advance(
                                    &parent.game,
                                    &parent.moves,
                                    step,
                                    parent.live,
                                    parent.valid,
                                    &mut local_stats,
                                )
                            }
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                branches = next;
                let rows = branches
                    .iter()
                    .map(|path| {
                        let root = &live[path.live];
                        let goal = root.goal.as_ref().ok_or("branch has no goal")?;
                        Ok(json!({"moves": codes(&path.moves), "valid": path.valid,
                        "progress": progress(&path.game, root.pov, goal)}))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                json!(rows)
            }
            Request::Commit { choices } => {
                if choices.len() != live.len() {
                    return Err("commit count differs from live board count".into());
                }
                let mut rows = Vec::new();
                for (root, choice) in live.iter_mut().zip(choices) {
                    if let Some(index) = choice {
                        let mv = root
                            .moves
                            .get(index)
                            .ok_or("real choice is outside its legal list")?;
                        let goal = root.goal.as_ref().ok_or("real move has no goal")?;
                        if mv.move_type() == MoveType::EndTurn {
                            root.endpoint = Some(progress(&root.game, root.pov, goal));
                        }
                        drop(commit(&mut root.game, mv.as_ref())?);
                        root.plies += 1;
                        if root.endpoint.is_none()
                            && (is_game_over(&root.game.state)
                                || root.game.current_player_id() != root.pov)
                        {
                            root.endpoint = Some(progress(&root.game, root.pov, goal));
                        }
                    } else if root.endpoint.is_none() {
                        return Err("missing action for an active board".into());
                    }
                    rows.push(observed_live(root, &mut encoder, &mut stats)?);
                }
                json!(rows)
            }
            Request::ArenaBegin {
                compact: use_compact,
                packed: use_packed,
            } => {
                compact = use_compact;
                packed = use_packed;
                branches.clear();
                live = workers.install(|| {
                    entries
                        .par_iter()
                        .enumerate()
                        .flat_map_iter(|(i, &entry)| {
                            [1, 2].into_iter().map(move |pov| (i, entry, pov))
                        })
                        .map(|(i, entry, pov)| {
                            let mut board = Live {
                                id: i * 2 + (pov - 1) as usize,
                                game: seed_game(entry, args.max_turns),
                                moves: Vec::new(),
                                pov,
                                goal: None,
                                plies: 0,
                                endpoint: None,
                                catalog: Vec::new(),
                                bots: std::array::from_fn(|_| Strategist::new()),
                                events: TerminalEvents::default(),
                                seed: entry.seed,
                                target: None,
                                arena_stats: ArenaStats::default(),
                                chunks: args.actor_chunks_split.as_ref().map(|_| Box::default()),
                            };
                            if board.game.current_player_id() != pov
                                && !is_game_over(&board.game.state)
                            {
                                fork_panel::fixed_turn(
                                    &mut board.game,
                                    &mut board.events,
                                    args.fixed_policy,
                                    &mut board.bots,
                                )?;
                            }
                            Ok(board)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                let rows = workers.install(|| {
                    live.par_iter_mut()
                        .map(|b| arena_row(b, true, compact, packed))
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::ArenaCommit { choices } => {
                if choices.len() != live.len() {
                    return Err("commit count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter_mut()
                        .zip(choices.into_par_iter())
                        .map(|(b, choice)| {
                            if is_game_over(&b.game.state) {
                                if choice.is_some() {
                                    return Err("terminal board received action".into());
                                }
                                return arena_row(b, false, compact, packed);
                            }
                            let index = choice.ok_or("missing action for active board")?;
                            let mv = b
                                .moves
                                .get(index)
                                .ok_or("real choice is outside its legal list")?;
                            b.events.apply(&mut b.game, mv.as_ref())?;
                            b.arena_stats.record(
                                b.plies,
                                mv.move_type() == MoveType::EndTurn,
                                b.moves.len(),
                                1,
                            );
                            b.plies += 1;
                            let new_turn = finish_round(b, args.fixed_policy)?;
                            arena_row(b, new_turn, compact, packed)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::ArenaCommitSequence { sequences } => {
                if sequences.len() != live.len() {
                    return Err("sequence count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter_mut()
                        .zip(sequences.into_par_iter())
                        .map(|(b, sequence)| {
                            if is_game_over(&b.game.state) {
                                if !sequence.is_empty() {
                                    return Err("terminal board received sequence".into());
                                }
                                return arena_row(b, false, compact, packed);
                            }
                            if sequence.is_empty() {
                                return Err("active board received empty sequence".into());
                            }
                            let start = b.plies;
                            let (applied, stop) = apply_real_sequence(b, &sequence, false)?;
                            if applied == 0 {
                                return Err("first sequence move is not legal".into());
                            }
                            b.arena_stats.record(
                                start,
                                sequence[0][0] == 10,
                                b.moves.len(),
                                applied,
                            );
                            b.arena_stats.record_burst(stop);
                            let new_turn = finish_round(b, args.fixed_policy)?;
                            let mut row = arena_row(b, new_turn, compact, packed)?;
                            row["applied"] = json!(applied);
                            row["burst_stop"] = json!(stop.name());
                            Ok(row)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::ArenaStrategist {
                choices,
                standalone,
            } => {
                if choices.len() != live.len() {
                    return Err("goal count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter_mut()
                        .zip(choices.into_par_iter())
                        .map(|(b, choice)| {
                            if is_game_over(&b.game.state) {
                                if choice.is_some() {
                                    return Err("terminal board received goal".into());
                                }
                                return arena_row(b, false, compact, packed);
                            }
                            let goal = if standalone {
                                None
                            } else {
                                Some(
                                    b.catalog
                                        .get(choice.ok_or("missing goal for active board")?)
                                        .ok_or("invalid goal index")?
                                        .clone(),
                                )
                            };
                            b.goal = goal.clone();
                            for ply in 0..MAX_PLIES {
                                let view = observation(&b.game, b.pov);
                                let moves = legal_in_view(&b.game, &view);
                                let index = if ply + 1 == MAX_PLIES {
                                    moves
                                        .iter()
                                        .position(|m| m.move_type() == MoveType::EndTurn)
                                } else if let Some(goal) = &goal {
                                    fork_panel::strategist_index(
                                        &mut b.bots[(b.pov - 1) as usize],
                                        &view,
                                        goal,
                                        &moves,
                                    )
                                } else {
                                    fork_panel::fixed_index(
                                        FixedPolicy::Strategist,
                                        &mut b.bots[(b.pov - 1) as usize],
                                        &view,
                                        &moves,
                                    )
                                }
                                .ok_or("strategist has no legal action")?;
                                b.events.apply(&mut b.game, moves[index].as_ref())?;
                                b.arena_stats.record(
                                    ply,
                                    moves[index].move_type() == MoveType::EndTurn,
                                    moves.len(),
                                    1,
                                );
                                b.plies += 1;
                                if is_game_over(&b.game.state)
                                    || b.game.current_player_id() != b.pov
                                {
                                    break;
                                }
                            }
                            finish_round(b, args.fixed_policy)?;
                            arena_row(b, true, compact, packed)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::AuditMany {
                sequences,
                reply,
                options,
            } => {
                if sequences.len() != live.len() {
                    return Err("audit count differs from live board count".into());
                }
                if options.complete_turn && !reply {
                    return Err("complete audit requires reply".into());
                }
                let rows = workers.install(|| {
                    live.par_iter()
                        .zip(sequences.into_par_iter())
                        .map(|(b, paths)| {
                            paths
                                .iter()
                                .map(|path| {
                                    audit_path_with_options(
                                        b,
                                        path,
                                        reply.then_some(args.fixed_policy),
                                        &options,
                                    )
                                })
                                .collect::<Result<Vec<_>, String>>()
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::SequenceDecodeAudit {
                vocabulary,
                boards,
                widths,
                decoder_nodes,
                oracle_nodes,
            } => sequence_decode_audit::run(
                &workers,
                &live,
                &vocabulary,
                &boards,
                &widths,
                decoder_nodes,
                oracle_nodes,
            )?,
            Request::NativePlan { choices } => {
                #[cfg(all(feature = "metal-eval", target_os = "macos"))]
                {
                    use crate::native::PlanInput;
                    if native.is_none() {
                        native = Some(arena_native_eval::NativeEval::load(args)?);
                    }
                    let positions: Vec<usize> = live
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| {
                            b.endpoint.is_none() && !is_game_over(&b.game.state) && b.goal.is_none()
                        })
                        .map(|(i, _)| i)
                        .collect();
                    let forced = if let Some(choices) = choices {
                        if positions.len() != live.len() || choices.len() != live.len() {
                            return Err(
                                "forced planner choices require a fresh goal for every live board"
                                    .into(),
                            );
                        }
                        choices.into_iter().map(Some).collect()
                    } else {
                        vec![None; positions.len()]
                    };
                    let inputs = workers.install(|| {
                        positions
                            .par_iter()
                            .map(|&i| {
                                let b = &live[i];
                                let view = observation(&b.game, b.pov);
                                let frame = Encoder::new(false).observed_frame(
                                    &b.game,
                                    &view.state,
                                    b.pov,
                                    false,
                                )?;
                                Ok(PlanInput {
                                    obs: frame.pack_compact(),
                                    goals: b.catalog.clone(),
                                })
                            })
                            .collect::<Result<Vec<_>, String>>()
                    })?;
                    let predictions = native.as_ref().unwrap().plans(inputs, forced)?;
                    let mut rows = vec![Value::Null; live.len()];
                    for (i, (choice, target)) in positions.into_iter().zip(predictions) {
                        let b = &mut live[i];
                        b.goal = Some(
                            b.catalog
                                .get(choice)
                                .ok_or("native goal out of bounds")?
                                .clone(),
                        );
                        b.target = Some(target);
                        rows[i] = json!(choice);
                    }
                    json!(rows)
                }
                #[cfg(not(all(feature = "metal-eval", target_os = "macos")))]
                {
                    let _ = choices;
                    return Err("native planning requires macOS metal-eval".into());
                }
            }
            Request::NativeSearch | Request::ArenaNativeStep { .. } => {
                #[cfg(all(feature = "metal-eval", target_os = "macos"))]
                {
                    use crate::native::ActorInput;
                    if native.is_none() {
                        native = Some(arena_native_eval::NativeEval::load(args)?);
                    }
                    let positions: Vec<usize> = live
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| b.endpoint.is_none() && !is_game_over(&b.game.state))
                        .map(|(i, _)| i)
                        .collect();
                    let inputs = workers.install(|| {
                        positions
                            .par_iter()
                            .map(|&i| {
                                let b = &live[i];
                                let view = observation(&b.game, b.pov);
                                let frame = Encoder::new(false).observed_frame(
                                    &b.game,
                                    &view.state,
                                    b.pov,
                                    false,
                                )?;
                                Ok(ActorInput {
                                    obs: frame.pack_compact(),
                                    goal: b.goal.clone().ok_or("native board has no goal")?,
                                    target: b
                                        .target
                                        .clone()
                                        .ok_or("native board has no plan target")?,
                                    legal: codes(&b.moves),
                                    shared_board: None,
                                })
                            })
                            .collect::<Result<Vec<_>, String>>()
                    })?;
                    let temperature = args.self_play_temperature;
                    let seeds: Vec<_> = if temperature > 0.0 {
                        positions
                            .iter()
                            .map(|&i| {
                                let b = &live[i];
                                crate::sampling::decision_seed(
                                    args.self_play_sampling_seed, 0, b.seed, b.pov,
                                    b.game.turn(), b.plies,
                                )
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let outputs = native.as_ref().unwrap().search(inputs, temperature, &seeds)?;
                    match request {
                        Request::ArenaNativeStep {
                            single_move,
                            stop_after_turn,
                            trace_moves,
                        } => {
                            let mode = NativeExecution {
                                single_move,
                                stop_after_turn,
                                trace_moves,
                                defer_followup_end_turn,
                                policy: args.fixed_policy,
                            };
                            let mut paths: Vec<_> = (0..live.len()).map(|_| None).collect();
                            for (i, candidates) in positions.into_iter().zip(outputs) {
                                paths[i] = Some(candidates);
                            }
                            let rows = workers.install(|| {
                                live.par_iter_mut()
                                    .zip(paths.into_par_iter())
                                    .map(|(b, paths)| {
                                        let Some(paths) = paths else {
                                            if stop_after_turn {
                                                return completed_turn_row(b);
                                            }
                                            return arena_row(b, false, true, false);
                                        };
                                        let chosen = paths.first().ok_or(
                                            "native search returned no legal root candidate",
                                        )?;
                                        let stats = b.arena_stats.native.get_or_insert_with(|| NativeStats {
                                            depth: args.search_depth,
                                            ..NativeStats::default()
                                        });
                                        for (i, path) in paths.iter().enumerate() {
                                            stats.proposal(&path.moves, i == 0);
                                        }
                                        execute_native(
                                            b,
                                            chosen.root_index,
                                            &chosen.moves,
                                            chosen.ranked.as_deref(),
                                            paths.len(),
                                            mode,
                                        )
                                    })
                                    .collect::<Result<Vec<_>, String>>()
                            })?;
                            json!(rows)
                        }
                        _ => {
                            let mut rows = vec![Value::Null; live.len()];
                            for (i, paths) in positions.into_iter().zip(outputs) {
                                rows[i] = arena_native_eval::paths_json(paths);
                            }
                            json!(rows)
                        }
                    }
                }
                #[cfg(not(all(feature = "metal-eval", target_os = "macos")))]
                {
                    return Err("native search requires macOS metal-eval".into());
                }
            }
            Request::NativeTimings => {
                #[cfg(all(feature = "metal-eval", target_os = "macos"))]
                {
                    native.as_ref().map_or(Value::Null, |n| n.timing_report())
                }
                #[cfg(not(all(feature = "metal-eval", target_os = "macos")))]
                {
                    Value::Null
                }
            }
            Request::Audit { sequences, reply } => {
                if sequences.len() != live.len() {
                    return Err("audit count differs from live board count".into());
                }
                let rows = workers.install(|| {
                    live.par_iter()
                        .zip(sequences.into_par_iter())
                        .map(|(b, seq)| audit_path(b, &seq, reply.then_some(args.fixed_policy)))
                        .collect::<Result<Vec<_>, String>>()
                })?;
                json!(rows)
            }
            Request::Results => {
                let rows = live.par_iter_mut().map(|root| {
                    let endpoint = root.endpoint.ok_or("actor did not finish its turn")?;
                    let goal = root.goal.as_ref().ok_or("result has no goal")?;
                    let mut events = TerminalEvents::default();
                    let mut bots = std::array::from_fn(|_| Strategist::new());
                    if !is_game_over(&root.game.state) {
                        fork_panel::fixed_turn(&mut root.game, &mut events, args.fixed_policy, &mut bots)?;
                    }
                    let reply = progress(&root.game, root.pov, goal);
                    while !is_game_over(&root.game.state) {
                        fork_panel::fixed_turn(&mut root.game, &mut events, args.fixed_policy, &mut bots)?;
                    }
                    let (outcome, _, _) = result_of(&root.game, root.pov);
                    Ok(json!({"end": endpoint, "reply": reply, "outcome": outcome, "plies": root.plies}))
                }).collect::<Result<Vec<_>, String>>()?;
                json!(rows)
            }
            Request::Timings => unreachable!(),
        };
        if let Some(shards) = chunks.as_mut()
            && matches!(op, "arena_begin" | "arena_native_step")
        {
            let done = live.iter().all(|b| is_game_over(&b.game.state));
            workers.install(|| {
                shards
                    .par_iter_mut()
                    .zip_eq(live.par_chunks_mut(2))
                    .try_for_each(|(shard, pair)| {
                        for b in pair {
                            shard.drain(
                                b.seed,
                                b.pov,
                                b.chunks.as_mut().ok_or("missing actor trace")?,
                            )?;
                        }
                        if done {
                            shard.finish()?;
                        }
                        Ok::<_, String>(())
                    })
            })?;
            if done {
                chunks = None;
            }
        }
        stats.handlers.entry(op).or_default().record(started);
        let started = Instant::now();
        send(&mut output, reply)?;
        stats.send.entry(op).or_default().record(started);
    }
    if chunks.is_some() {
        return Err("A1 capture ended before both seats finished".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_game(seed: i64) -> Game {
        seed_game(SeedEntry { seed, tribes: None }, 30)
    }

    #[test]
    fn shadow_legal_order_matches_research_intersection() {
        let game = test_game(900001);
        let view = observation(&game, game.current_player_id());
        let mut fast = view.legal_moves();
        fast.retain(|m| m.move_type() != MoveType::Resign);
        fast.sort_by_cached_key(|m| m.serialize().to_string());
        let expected = legal_in_view(&view, &view);
        assert_eq!(codes(&fast), codes(&expected));
    }

    fn test_board(revealed: bool) -> Live {
        test_board_at_seed(900001, revealed)
    }

    fn test_board_at_seed(seed: i64, revealed: bool) -> Live {
        let mut game = test_game(seed);
        let pov = game.current_player_id();
        if revealed {
            for tile in game.state.tiles.values_mut() {
                tile.explorers.insert(pov);
            }
        }
        let moves = legal_in_view(&game, &observation(&game, pov));
        Live {
            id: 0,
            game,
            moves,
            goal: Some(Goal {
                kind: 2,
                tile: 0,
                reserve: 10,
            }),
            pov,
            plies: 0,
            endpoint: None,
            catalog: Vec::new(),
            bots: std::array::from_fn(|_| Strategist::new()),
            events: TerminalEvents::default(),
            seed,
            target: Some(vec![0.25]),
            arena_stats: ArenaStats::default(),
            chunks: None,
        }
    }

    fn code(board: &Live, kind: MoveType) -> [usize; 4] {
        let mv = board.moves.iter().find(|m| m.move_type() == kind).unwrap();
        move_code(mv.as_ref(), 11)
    }

    fn run_path(board: &mut Live, path: &[[usize; 4]], defer: bool) -> Value {
        let mode = NativeExecution {
            single_move: false,
            stop_after_turn: true,
            trace_moves: false,
            defer_followup_end_turn: defer,
            policy: FixedPolicy::Strategist,
        };
        let index = codes(&board.moves)
            .iter()
            .position(|m| m == &path[0])
            .unwrap();
        board
            .arena_stats
            .native
            .get_or_insert_default()
            .proposal(path, true);
        execute_native(board, index, path, None, 1, mode).unwrap()
    }

    #[test]
    fn ranked_followups_replace_an_illegal_move_and_keep_sequence_stop_separate() {
        use polyfish::coords::Coords;
        use polyfish::types::{TerrainType, UnitType};

        let mut board = test_board(true);
        let pov = board.pov;
        board.game.state.settings._fow = false;
        for tile in board.game.state.tiles.values_mut() {
            tile.terrain_type = TerrainType::Field;
            tile._unit_owner_id = None;
        }
        let own = &mut board.game.state.tribes.get_mut(&pov).unwrap().units[0];
        own.coords = Coords::from_index(60, 11);
        own.moved = false;
        let enemy = &mut board.game.state.tribes.get_mut(&(3 - pov)).unwrap().units[0];
        enemy.coords = Coords::from_index(119, 11);
        drop(polyfish::actions::units::spawn_unit(
            &mut board.game.state,
            pov,
            UnitType::Warrior,
            30,
            true,
        ));
        board.game.state.tribes.get_mut(&pov).unwrap().units[1].moved = false;
        board.game.post_load();
        board.catalog = vec![board.goal.clone().unwrap()];
        board.chunks = Some(Box::default());

        let step = DecomposedMapper::move_type_to_idx(MoveType::Step);
        let root = [step, 60, 61, 192];
        let replacement = [step, 30, 31, 192];
        let stop = [SEQUENCE_PAD, 121, 121, 192];
        let ranks = [
            vec![root, replacement],
            vec![stop, replacement],
            vec![],
            vec![],
        ];
        let (burst, ending) =
            apply_native_prefix(&mut board, &[root], Some(&ranks), false).unwrap();
        assert_eq!(&burst.codes[..burst.len], &[root, replacement]);
        assert_eq!(burst.corrections, 1);
        assert_eq!(ending, BurstStop::SequenceStop);
        assert_eq!(board.game.current_player_id(), pov);
        assert_eq!(board.plies, 2);
    }

    #[test]
    fn actor_chunks_only_write_committed_prefixes_from_both_seats() {
        use flate2::read::GzDecoder;
        use std::io::BufReader;

        let dir =
            std::env::temp_dir().join(format!("polyfish-actor-chunks-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let mut shard = ActorShard::new(&dir, 900001).unwrap();
        let mut first = test_board(true);
        first.chunks = Some(Box::default());
        arena_row(&mut first, true, true, false).unwrap();
        let before = Encoder::default()
            .frame(&first.game, first.pov, false)
            .unwrap();
        let legal = codes(&first.moves);
        let step = code(&first, MoveType::Step);
        let end = code(&first, MoveType::EndTurn);
        let row = run_path(&mut first, &[step, step, end], false);
        assert_eq!(row["burst_stop"], "illegal_move");
        assert_eq!(row["applied"], 1);
        shard
            .drain(first.seed, first.pov, first.chunks.as_mut().unwrap())
            .unwrap();
        let pre_pass = codes(&first.moves);
        run_path(&mut first, &[end], false);
        shard
            .drain(first.seed, first.pov, first.chunks.as_mut().unwrap())
            .unwrap();

        let mut second = test_board(true);
        fork_panel::fixed_turn(
            &mut second.game,
            &mut second.events,
            FixedPolicy::Strategist,
            &mut second.bots,
        )
        .unwrap();
        second.pov = second.game.current_player_id();
        assert_ne!(first.pov, second.pov);
        for tile in second.game.state.tiles.values_mut() {
            tile.explorers.insert(second.pov);
        }
        second.chunks = Some(Box::default());
        arena_row(&mut second, true, true, false).unwrap();
        let step2 = code(&second, MoveType::Step);
        let row = run_path(&mut second, &[step2, end, step2], false);
        assert_eq!(row["applied"], 2);
        shard
            .drain(second.seed, second.pov, second.chunks.as_mut().unwrap())
            .unwrap();
        let path = dir.join("900001.jsonl.gz");
        assert!(!path.exists());
        shard.finish().unwrap();
        let gzip = GzDecoder::new(fs::File::open(&path).unwrap());
        let rows: Vec<Value> = BufReader::new(gzip)
            .lines()
            .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
            .collect();
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
        assert_eq!(rows.len(), 5);
        assert!(
            rows.iter()
                .all(|r| r["teacher"] == "a1" && r["seed"] == 900001)
        );
        assert!(serde_json::from_value::<Frame>(rows[0]["before"].clone()).unwrap() == before);
        assert_eq!(rows[0]["states"][0]["legal"], json!(legal));
        assert_eq!(rows[0]["states"][1]["legal"], json!(pre_pass));
        for (pair, (seat, mv)) in rows[..4]
            .chunks_exact(2)
            .zip([(first.pov, step), (second.pov, step2)])
        {
            assert_eq!(pair[0]["seat"], seat);
            assert_eq!(pair[0]["paths"][0]["moves"], json!([mv]));
            assert_eq!(pair[0]["paths"][0]["stop"], "before_end_turn");
            assert_eq!(pair[1]["type"], "turn_boundary");
            assert_eq!(pair[1]["seat"], seat);
            assert_eq!(pair[1]["end_turn"], true);
            assert_eq!(pair[1]["pre_end"], 1);
        }
        assert_eq!(rows[4]["type"], "counts");
        assert_eq!(rows[4]["actions"], 2);
        assert_eq!(rows[4]["passes"], 2);
        assert_eq!(rows[4]["decisions"], 2);
    }

    #[test]
    fn sequence_stops_after_root_end_turn_even_with_deferral() {
        for defer in [false, true] {
            let mut board = test_board(false);
            let end = code(&board, MoveType::EndTurn);
            let result = apply_real_sequence(&mut board, &[end, end], defer).unwrap();
            assert_eq!(result, (1, BurstStop::EndTurn));
            assert_ne!(board.game.current_player_id(), board.pov);
        }
    }

    #[test]
    fn default_native_step_counts_the_goal_before_the_opponent_and_resets_the_plan() {
        let request = json!({"op": "arena_native_step", "single_move": false});
        let Request::ArenaNativeStep {
            single_move,
            stop_after_turn,
            trace_moves,
        } = serde_json::from_value(request).unwrap()
        else {
            unreachable!()
        };
        assert!(!stop_after_turn);
        let mode = NativeExecution {
            single_move,
            stop_after_turn,
            trace_moves,
            defer_followup_end_turn: false,
            policy: FixedPolicy::Strategist,
        };
        let mut board = test_board(false);
        let reserve = board.game.state.tribes[&board.pov].stars + 1;
        board.goal = Some(Goal {
            kind: 2,
            tile: 0,
            reserve,
        });
        let end = code(&board, MoveType::EndTurn);
        let index = codes(&board.moves).iter().position(|m| m == &end).unwrap();
        let row = execute_native(&mut board, index, &[end], None, 1, mode).unwrap();
        assert!(row.get("turn_done").is_none());
        assert!(row["goals"].is_array());
        assert_eq!(board.game.current_player_id(), board.pov);
        assert!(board.game.state.tribes[&board.pov].stars >= reserve);
        assert_eq!(board.plies, 0);
        assert!(board.endpoint.is_none() && board.goal.is_none() && board.target.is_none());
        let stats = board.arena_stats.native.unwrap();
        assert_eq!(stats.goal_turns_finished, 1);
        assert_eq!(stats.goals_achieved, 0);
    }

    #[test]
    fn deferred_end_turn_keeps_the_step_and_goal_then_refreshes_legal_actions() {
        let mut board = test_board(true);
        let step = code(&board, MoveType::Step);
        let end = code(&board, MoveType::EndTurn);
        let goal = Goal {
            kind: 0,
            tile: step[2] as i32,
            reserve: 0,
        };
        assert!(progress(&board.game, board.pov, &goal) < 0);
        board.goal = Some(goal.clone());
        let row = run_path(&mut board, &[step, end], true);
        assert_eq!(row["applied"], 1);
        assert_eq!(row["burst_stop"], "deferred_end_turn");
        assert_eq!(row["turn_done"], false);
        assert_eq!(board.game.current_player_id(), board.pov);
        assert_eq!(board.plies, 1);
        assert_eq!(board.goal.as_ref(), Some(&goal));
        assert_eq!(board.target, Some(vec![0.25]));
        assert_eq!(board.endpoint, None);
        assert_eq!(progress(&board.game, board.pov, &goal), 0);
        assert!(!codes(&board.moves).contains(&step));
        assert!(board.moves.len() > 1);
        let row = run_path(&mut board, &[end], true);
        assert_eq!(row["turn_done"], true);
        assert_eq!(row["achieved"], true);
        assert_eq!(row["progress"], 0);
        assert_eq!(row["end_turn_proposed"], json!([1, 1, 0, 0, 0]));
        assert_eq!(row["end_turn_selected"], row["end_turn_proposed"]);
        assert_eq!(row["end_turn_executed"], json!([1, 0, 0, 0, 0]));
        let actor = &row["actor"];
        assert_eq!(actor["actions"], 2);
        assert_eq!(actor["non_end_actions"], 1);
        assert_eq!(actor["turns"], 1);
        assert_eq!(actor["goal_turns_finished"], 1);
        assert_eq!(actor["goals_achieved"], 1);
        assert_eq!(actor["mid_turn_replans"], 1);
        assert_eq!(actor["root_end_turn_on_replan"], 1);
        assert_eq!(actor["end_turn_deferred"], 1);
        assert_eq!(actor["end_turn_after_defer"], 1);
        assert_eq!(actor["forced_end_turn_after_defer"], 0);
        assert_ne!(board.game.current_player_id(), board.pov);
        assert!(board.moves.is_empty());
        let frozen = completed_turn_row(&board).unwrap();
        assert_eq!(frozen["actor"], *actor);
        assert!(frozen.get("applied").is_none());
    }

    #[test]
    fn control_executes_the_followup_and_deferred_ply_cap_cannot_spin() {
        for defer in [false, true] {
            let mut board = test_board(true);
            board.plies = MAX_PLIES - 2;
            let step = code(&board, MoveType::Step);
            let end = code(&board, MoveType::EndTurn);
            let mut row = run_path(&mut board, &[step, end], defer);
            if defer {
                assert_eq!(board.plies, MAX_PLIES - 1);
                assert_eq!(codes(&board.moves), vec![end]);
                row = run_path(&mut board, &[end], true);
                assert_eq!(row["actor"]["forced_end_turn_after_defer"], 1);
                assert_eq!(row["end_turn_executed"], json!([1, 0, 0, 0, 0]));
            } else {
                assert_eq!(row["applied"], 2);
                assert_eq!(row["end_turn_executed"], json!([0, 1, 0, 0, 0]));
            }
            assert_eq!(board.plies, MAX_PLIES);
            assert_eq!(row["turn_done"], true);
            assert_eq!(row["burst_stop"], "end_turn");
        }
    }

    #[test]
    fn end_turn_counts_use_candidate_slots_and_only_the_applied_prefix() {
        let depth = 8;
        let mut stats = NativeStats { depth, ..NativeStats::default() };
        let mut path = vec![[0; 4]; depth];
        for slot in 0..depth {
            path[slot][0] = END_TURN;
            stats.proposal(&path, true);
            stats.proposal(&path, false);
            stats.execution(0, 2, &path[..=slot], false);
            path[slot][0] = 0;
        }
        assert_eq!(stats.end_turn_proposed[..depth], [2; 8]);
        assert_eq!(stats.end_turn_selected[..depth], [1; 8]);
        assert_eq!(stats.end_turn_executed[..depth], [1; 8]);
        assert_eq!(stats.non_end_actions, depth * (depth - 1) / 2);
        stats.execution(0, 2, &path[..1], true);
        stats.execution(1, 2, &path[..1], false);
        path[0][0] = END_TURN;
        stats.execution(2, 2, &path[..1], false);
        assert_eq!(stats.end_turn_after_defer, 0);
        assert_eq!(stats.root_end_turn_on_replan, 1);
    }

    #[test]
    fn sequence_distinguishes_illegal_suffix_from_ply_guard() {
        let mut board = test_board(true);
        let valid = code(&board, MoveType::Step);
        assert_eq!(
            apply_real_sequence(&mut board, &[valid], false).unwrap(),
            (1, BurstStop::CompletedPlan)
        );
        let mut board = test_board(true);
        let mut invalid = code(&board, MoveType::EndTurn);
        invalid[3] += 1;
        assert_eq!(
            apply_real_sequence(&mut board, &[valid, invalid], true).unwrap(),
            (1, BurstStop::IllegalMove)
        );
        let mut board = test_board(true);
        board.plies = MAX_PLIES - 2;
        assert_eq!(
            apply_real_sequence(&mut board, &[valid, valid], true).unwrap(),
            (1, BurstStop::PlyLimit)
        );
    }

    #[test]
    fn audit_labels_attempts_and_replies_on_cloned_board() {
        let mut board = test_board(false);
        let pov = board.pov;
        let end = code(&board, MoveType::EndTurn);
        let policy = Some(FixedPolicy::Strategist);
        let passed = audit_path(&board, &[end, end], policy).unwrap();
        assert_eq!(passed["stop_reason"], "end_turn");
        assert_eq!(passed["position_status"], json!(["legal", "unreached"]));
        assert_eq!(passed["reply_start"], "end_turn");
        assert!(passed["reply_progress"].is_i64());

        let held = audit_path(&board, &[[0; 4], end], policy).unwrap();
        assert_eq!(held["stop_reason"], "illegal_move");
        assert_eq!(held["position_status"], json!(["illegal", "unreached"]));
        assert_eq!(held["reply_start"], "hold_then_end_turn");
        assert_eq!(held["reply_progress"], passed["reply_progress"]);
        assert_eq!(board.game.current_player_id(), pov);

        let options = AuditOptions {
            complete_turn: true,
            ..AuditOptions::default()
        };
        let completed = audit_path_with_options(&board, &[end], policy, &options).unwrap();
        assert_eq!(completed["reply_progress"], passed["reply_progress"]);
        assert!(completed["packed"].as_str().is_some_and(|frame| !frame.is_empty()));
        assert_eq!(board.game.current_player_id(), pov);

        let city = &mut board.game.state.tribes.get_mut(&pov).unwrap().cities[0];
        city.level = 2;
        city.rewards.clear();
        let forced = audit_path(&board, &[], policy).unwrap();
        assert_eq!(forced["reply_start"], "forced_choice");
        assert!(forced["reply_progress"].is_null());
        assert_eq!(forced["start_progress"], forced["end_progress"]);
    }

    #[test]
    fn audit_captures_end_turn_as_a_legal_pass_at_the_original_endpoint() {
        let mut board = test_board(false);
        let end = code(&board, MoveType::EndTurn);
        let request = serde_json::from_value::<Request>(json!({"op": "audit_many",
            "sequences": [[[end]]], "capture_endpoint": true, "stop_at_replan": true}))
        .unwrap();
        let Request::AuditMany { options, .. } = request else {
            panic!("expected AuditMany");
        };
        assert!(options.capture_endpoint && options.stop_at_replan);
        let row = audit_path_with_options(&board, &[end, end], None, &options).unwrap();
        assert_eq!(row["stop_reason"], "end_turn");
        assert_eq!(row["legal_prefix"], 1);
        assert_eq!(row["position_status"], json!(["legal", "unreached"]));
        assert_eq!(row["start_progress"], row["end_progress"]);
        let root_frame = arena_row(&mut board, false, true, true).unwrap();
        assert_eq!(row["endpoint_packed"], root_frame["packed"]);
        let reply =
            audit_path_with_options(&board, &[end], Some(FixedPolicy::Strategist), &options)
                .unwrap();
        assert_eq!(reply["endpoint_packed"], root_frame["packed"]);
        assert_eq!(reply["reply_start"], "end_turn");
        assert!(reply["reply_progress"].is_i64());
    }

    #[test]
    fn audit_captures_the_exact_endpoint_at_native_replans() {
        let options = AuditOptions {
            capture_endpoint: true,
            stop_at_replan: true,
            ..AuditOptions::default()
        };
        for reason in [BurstStop::NonStep, BurstStop::FogReveal] {
            let mut board = test_board_at_seed(900003, false);
            let end = code(&board, MoveType::EndTurn);
            let action = board
                .moves
                .iter()
                .find(|mv| {
                    let mut trial = board.game.clone();
                    let kind = mv.move_type();
                    let explored = explored_tiles(&trial, board.pov);
                    commit(&mut trial, mv.as_ref()).is_ok()
                        && burst_stop_after_move(&trial, board.pov, kind, explored) == Some(reason)
                })
                .map(|mv| move_code(mv.as_ref(), 11))
                .expect("seed has the tested replan action");
            let row = audit_path_with_options(&board, &[action, end], None, &options).unwrap();
            assert_eq!(row["stop_reason"], reason.name());
            assert_eq!(row["legal_prefix"], 1);
            assert_eq!(row["position_status"], json!(["legal", "unreached"]));

            assert_eq!(
                apply_real_sequence(&mut board, &[action, end], false).unwrap(),
                (1, reason)
            );
            assert_eq!(
                row["end_progress"],
                progress(&board.game, board.pov, board.goal.as_ref().unwrap())
            );
            let endpoint = arena_row(&mut board, false, true, true).unwrap();
            assert_eq!(row["endpoint_packed"], endpoint["packed"]);
        }
    }

    #[test]
    fn audit_prefixes_keep_the_exact_legal_list_at_a_failed_suffix_or_pass() {
        let mut board = test_board(true);
        let step = code(&board, MoveType::Step);
        let pass = code(&board, MoveType::EndTurn);
        let request = serde_json::from_value::<Request>(json!({"op": "audit_many",
            "sequences": [[[step, pass]]], "capture_prefixes": true, "capture_endpoint": true}))
        .unwrap();
        let Request::AuditMany { options, .. } = request else {
            panic!("expected AuditMany");
        };
        assert!(options.capture_prefixes && options.capture_endpoint);

        let rejected =
            audit_path_with_options(&board, &[step, step, pass], None, &options).unwrap();
        let passed = audit_path_with_options(&board, &[step, pass], None, &options).unwrap();
        assert_eq!(
            rejected["position_status"],
            json!(["legal", "illegal", "unreached"])
        );
        assert_eq!(passed["position_status"], json!(["legal", "legal"]));
        assert_eq!(rejected["prefix_states"], passed["prefix_states"]);
        let states = rejected["prefix_states"].as_array().unwrap();
        assert_eq!(states.len(), 2);
        let root = arena_row(&mut board, false, true, true).unwrap();
        assert_eq!(states[0]["packed"], root["packed"]);
        assert_eq!(states[0]["legal"], root["moves"]);
        assert_eq!(states[0]["progress"], rejected["start_progress"]);

        apply_real_sequence(&mut board, &[step], false).unwrap();
        let after_step = arena_row(&mut board, false, true, true).unwrap();
        assert_eq!(states[1]["packed"], after_step["packed"]);
        assert_eq!(states[1]["legal"], after_step["moves"]);
        assert!(
            !states[1]["legal"]
                .as_array()
                .unwrap()
                .contains(&json!(step))
        );
        assert_eq!(states[1]["packed"], passed["endpoint_packed"]);
        assert_eq!(states[1]["progress"], passed["end_progress"]);
    }

    #[test]
    fn audit_prefixes_include_the_terminal_state_after_a_winning_capture() {
        let mut board = test_board(true);
        board.game.state.settings.mode = polyfish::types::ModeType::Might;
        let opponent = board.game.state.tribes.get_mut(&(3 - board.pov)).unwrap();
        let capital = opponent.starting_tile_coords;
        opponent.units.clear();
        let unit = &mut board.game.state.tribes.get_mut(&board.pov).unwrap().units[0];
        unit.coords = capital;
        unit.moved = false;
        unit.attacked = false;
        for tile in board.game.state.tiles.values_mut() {
            tile._unit_owner_id = None;
        }
        board.game.post_load();
        board.moves = legal_in_view(&board.game, &observation(&board.game, board.pov));
        board.goal = Some(Goal {
            kind: 1,
            tile: capital.idx,
            reserve: 0,
        });
        let capture = code(&board, MoveType::Capture);
        let options = AuditOptions {
            capture_prefixes: true,
            ..AuditOptions::default()
        };
        let row = audit_path_with_options(&board, &[capture, capture], None, &options).unwrap();
        assert_eq!(row["stop_reason"], "terminal");
        assert_eq!(row["position_status"], json!(["legal", "unreached"]));
        let states = row["prefix_states"].as_array().unwrap();
        assert_eq!(states.len(), 2);
        assert_eq!(states[1]["legal"], json!([]));
        assert_eq!(states[1]["progress"], 2);
        assert!(
            states[1]["packed"]
                .as_str()
                .is_some_and(|packed| !packed.is_empty())
        );
    }
}
