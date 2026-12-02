//! Value-head corpus from Greedy-vs-Greedy games (EXP_VALUE_001).
//!
//! Plays the arena's `greedy` backend against itself, records a sparse sample
//! of positions per game together with the game's raw result, and writes
//! safetensors shards that `value_lab.py` trains and grades value heads on.
//! Labels are derived in Python, so a label change never needs regeneration.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use rand::distr::{Distribution, weighted::WeightedIndex};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use safetensors::tensor::{Dtype, TensorView};

use crate::ai::eval_server::Evaluator;
use crate::ai::features::{self, state_to_cpu_features};
use crate::ai::greedy_judge::GreedyJudgeAgent;
use crate::ai::heuristic_mcts::GreedyHeuristicAgent;
use crate::ai::mcts_types::MoveVisit;
use crate::game::Game;
use crate::mapgen::{MapGenSettings, generate};
use crate::moves::Move;
use crate::states::{GameState, PlayerId};
use crate::types::{MapSize, MapType, ModeType, TribeType};

pub const SCHEMA: &str = "value_corpus/1";

/// First decision of a player-turn.
pub const KIND_TURN_START: i32 = 0;
/// A uniformly random later decision of the same player-turn.
pub const KIND_MID_TURN: i32 = 1;

pub const SPATIAL_LEN: usize = features::NUM_CHANNELS * features::MAP_SIZE * features::MAP_SIZE;
pub const PLAYER_DIM: usize = features::RawFeatures::PLAYER_STATE_DIM;

// The sparse index is a u16.
const _: () = assert!(SPATIAL_LEN <= u16::MAX as usize + 1);

/// Column order of the `opp` tensor (and of `side_scalars`).
pub const OPP_COLUMNS: [&str; 5] = ["score", "cities", "units", "spt", "techs"];
/// Column order of the `meta` tensor.
pub const META_COLUMNS: [&str; 18] = [
    "pov",
    "turn",
    "move_idx",
    "kind",
    "my_score",
    "opp_score",
    "my_units",
    "opp_units",
    "my_cities",
    "opp_cities",
    "my_spt",
    "opp_spt",
    "my_techs",
    "opp_techs",
    "my_stars",
    "opp_stars",
    "my_tribe",
    "opp_tribe",
];
/// Column order of the `result` tensor; turns are -1 when the event never happened.
pub const RESULT_COLUMNS: [&str; 8] = [
    "elim",
    "decisive",
    "my_final_score",
    "opp_final_score",
    "final_turn",
    "game_moves",
    "my_capital_lost_turn",
    "opp_capital_lost_turn",
];

const GAME_SALT: u64 = 0x9E37_79B9_7F4A_7C15;
const SAMPLE_SALT: u64 = 0xC2B2_AE3D_27D4_EB4F;

#[derive(Clone, Debug)]
pub struct CorpusConfig {
    /// Each game draws two distinct tribes from this pool (unless `pair` is set).
    pub pool: Vec<TribeType>,
    /// Fixed `[P1, P2]` tribes, e.g. the arena's Imperius mirror.
    pub pair: Option<[TribeType; 2]>,
    pub max_turns: i32,
    pub gamemode: u8,
    pub symmetric: bool,
    /// Per-move probability of playing a draw from Greedy's softmax, not its argmax.
    pub explore_eps: f32,
    /// Per-player-turn probability of recording that turn.
    pub sample_rate: f32,
    pub max_moves: usize,
    /// Each mover decides on its fog-obscured view, as in the arena, not on the true board.
    pub fog_view: bool,
}

impl Default for CorpusConfig {
    fn default() -> Self {
        Self {
            pool: vec![
                TribeType::Imperius,
                TribeType::Bardur,
                TribeType::Oumaji,
                TribeType::Kickoo,
                TribeType::XinXi,
            ],
            pair: None,
            max_turns: 45,
            gamemode: 2,
            symmetric: true,
            explore_eps: 0.03,
            sample_rate: 0.1,
            max_moves: 50_000,
            fog_view: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SideStats {
    pub score: i32,
    pub units: i32,
    pub cities: i32,
    pub spt: i32,
    pub techs: i32,
    pub stars: i32,
    pub tribe: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub pov: PlayerId,
    pub turn: i32,
    pub move_idx: usize,
    pub kind: i32,
    pub sp_idx: Vec<u16>,
    pub sp_val: Vec<f32>,
    pub player: Vec<f32>,
    pub my: SideStats,
    pub opp: SideStats,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GameRecord {
    pub seed: i64,
    pub tribes: [TribeType; 2],
    pub samples: Vec<Sample>,
    /// Sole surviving player id, or 0 when the game reached the turn cap.
    pub winner: PlayerId,
    /// Final score of player 1 and player 2.
    pub final_scores: [i32; 2],
    pub final_turn: i32,
    pub moves: usize,
    /// Turn player 1 / player 2 first lost its starting capital; -1 = never.
    pub capital_lost_turn: [i32; 2],
    /// Moves drawn from the softmax (not its argmax).
    pub explored: usize,
}

impl GameRecord {
    pub fn decisive(&self) -> bool {
        self.winner != 0
    }
}

fn side_stats(state: &GameState, pid: PlayerId) -> SideStats {
    let Some(t) = state.tribes.get(&pid) else {
        return SideStats::default();
    };
    SideStats {
        score: t.score,
        units: t.units.len() as i32,
        cities: t.cities.len() as i32,
        spt: crate::functions::get_tribe_spt(state, t),
        techs: t.tech_vanilla.iter().filter(|x| x.discovered).count() as i32,
        stars: t.stars,
        tribe: t.tribe_type as i8 as i32,
    }
}

/// One side's scalars in `OPP_COLUMNS` order, scaled the way `features.rs`
/// scales the POV's own; `side_scalars_match_the_player_vector` pins the two.
pub fn side_scalars(s: &SideStats) -> [f32; 5] {
    let unit = |v: i32, max: f32| (v as f32 / max).clamp(0.0, 1.0);
    [
        unit(s.score, crate::states::default_max_score() as f32),
        unit(s.cities, 5.0),
        unit(s.units, crate::states::default_max_units() as f32),
        unit(s.spt, crate::states::default_max_spt() as f32),
        unit(s.techs, 25.0),
    ]
}

pub fn sparse_encode(dense: &[f32]) -> (Vec<u16>, Vec<f32>) {
    let mut idx = Vec::new();
    let mut val = Vec::new();
    for (i, &v) in dense.iter().enumerate() {
        if v != 0.0 {
            idx.push(i as u16);
            val.push(v);
        }
    }
    (idx, val)
}

pub fn sparse_decode(idx: &[u16], val: &[f32]) -> Vec<f32> {
    let mut dense = vec![0.0f32; SPATIAL_LEN];
    for (&i, &v) in idx.iter().zip(val) {
        dense[i as usize] = v;
    }
    dense
}

fn opponent_of(state: &GameState, pov: PlayerId) -> PlayerId {
    state
        .tribes
        .keys()
        .copied()
        .find(|&id| id != pov)
        .unwrap_or(0)
}

fn make_sample(state: &GameState, pov: PlayerId, move_idx: usize, kind: i32) -> Sample {
    let feat = state_to_cpu_features(state, pov)
        .expect("BUG: feature extraction failed on a state the engine produced");
    let (sp_idx, sp_val) = sparse_encode(&feat.spatial);
    Sample {
        pov,
        turn: state.settings.turn,
        move_idx,
        kind,
        sp_idx,
        sp_val,
        player: feat.player,
        my: side_stats(state, pov),
        opp: side_stats(state, opponent_of(state, pov)),
    }
}

fn same_move(m: &dyn Move, v: &MoveVisit) -> bool {
    m.move_type() == v.move_type
        && m.source_idx().ok() == v.source_idx
        && m.target_idx().ok() == v.target_idx
        && m.structure_type().ok() == v.structure_type
        && m.unit_type().ok() == v.unit_type
        && m.tech_type().ok() == v.tech_type
        && m.ability_type().ok() == v.ability_type
        && m.reward_type().ok() == v.reward_type
}

/// Draw a move from Greedy's softmax and resolve it against the legal set.
fn sample_from_visits(
    game: &Game,
    visits: &[MoveVisit],
    rng: &mut impl Rng,
) -> Option<Box<dyn Move>> {
    let weights: Vec<f32> = visits.iter().map(|v| v.visits.max(0.0)).collect();
    let pick = &visits[WeightedIndex::new(&weights).ok()?.sample(rng)];
    game.legal_moves()
        .into_iter()
        .find(|m| same_move(m.as_ref(), pick))
}

fn pick_tribes(cfg: &CorpusConfig, rng: &mut impl Rng) -> [TribeType; 2] {
    if let Some(pair) = cfg.pair {
        return pair;
    }
    let n = cfg.pool.len();
    assert!(n > 0, "tribe pool is empty");
    let a = rng.random_range(0..n);
    if n == 1 {
        return [cfg.pool[a], cfg.pool[a]];
    }
    let mut b = rng.random_range(0..n - 1);
    if b >= a {
        b += 1;
    }
    [cfg.pool[a], cfg.pool[b]]
}

/// Play one game and sample it. The trajectory depends on `seed` and the game
/// knobs only: sampling draws from its own stream, so `sample_rate` never
/// changes which game is played. `None` if the engine rejected a legal move.
pub fn play_game(seed: i64, cfg: &CorpusConfig) -> Option<GameRecord> {
    play_game_with(seed, cfg, None)
}

/// `play_game` with both seats played by `greedy-judge` reading `judge`
/// (knobs from the `GREEDY_JUDGE_*` environment), or by Greedy when it is `None`.
pub fn play_game_with(
    seed: i64,
    cfg: &CorpusConfig,
    judge: Option<&Evaluator>,
) -> Option<GameRecord> {
    let mut game_rng = SmallRng::seed_from_u64((seed as u64).wrapping_mul(GAME_SALT));
    let mut sample_rng =
        SmallRng::seed_from_u64((seed as u64).wrapping_mul(SAMPLE_SALT).wrapping_add(1));
    let tribes = pick_tribes(cfg, &mut game_rng);

    let mut game = Game::new();
    game.state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes: tribes.to_vec(),
        seed,
        symmetric: cfg.symmetric,
        ..Default::default()
    });
    game.state.settings.mode = ModeType::from_repr(cfg.gamemode).unwrap_or(ModeType::Domination);
    game.state.settings.max_turns = cfg.max_turns;
    game.post_load();

    // Capture rewrites `capital_of` to the captor, so remember the start tiles.
    let capitals: Vec<(PlayerId, i32)> = game
        .state
        .tiles
        .iter()
        .filter(|(_, t)| t.capital_of > 0)
        .map(|(&idx, t)| (t.capital_of, idx))
        .collect();
    let mut capital_lost_turn = [-1i32; 2];

    let agent = GreedyHeuristicAgent::new().with_search_seed(seed as u64);
    let mut judged = judge.map(GreedyJudgeAgent::new);
    let mut samples: Vec<Sample> = Vec::new();
    let mut pending_mid: Option<Sample> = None;
    let mut player_turn = (0, i32::MIN);
    let mut turn_sampled = false;
    let mut later_decisions = 0usize;
    let mut moves = 0usize;
    let mut explored = 0usize;

    while !crate::functions::is_game_over(&game.state) && moves < cfg.max_moves {
        let pov = game.state.settings.current_player_turn_id;
        let turn = game.state.settings.turn;

        if (pov, turn) != player_turn {
            samples.extend(pending_mid.take());
            player_turn = (pov, turn);
            later_decisions = 0;
            turn_sampled = sample_rng.random::<f32>() < cfg.sample_rate;
            if turn_sampled {
                samples.push(make_sample(&game.state, pov, moves, KIND_TURN_START));
            }
        } else if turn_sampled {
            // Reservoir of one over this turn's later decisions.
            later_decisions += 1;
            if sample_rng.random_range(0..later_decisions) == 0 {
                pending_mid = Some(make_sample(&game.state, pov, moves, KIND_MID_TURN));
            }
        }

        let mut view = cfg.fog_view.then(|| game.clone_for_mcts(pov));
        let board = view.as_mut().unwrap_or(&mut game);
        let (greedy, visits) = agent.select_move_with_decomposed_visits(board, usize::MAX);
        let mut chosen = match judged.as_mut() {
            Some(judged) => judged.select_move(board),
            None => greedy,
        };
        if visits.len() > 1
            && game_rng.random::<f32>() < cfg.explore_eps
            && let Some(m) = sample_from_visits(board, &visits, &mut game_rng)
        {
            chosen = Some(m);
            explored += 1;
        }
        let Some(m) = chosen else { break };
        let _undo = game.play_generated(m.as_ref())?;
        moves += 1;

        for &(pid, idx) in &capitals {
            let slot = (pid - 1) as usize;
            if slot < 2
                && capital_lost_turn[slot] < 0
                && game.state.tiles.get(&idx).is_some_and(|t| t.owner != pid)
            {
                capital_lost_turn[slot] = game.state.settings.turn;
            }
        }
    }
    samples.extend(pending_mid.take());

    let alive: Vec<PlayerId> = game
        .state
        .tribes
        .iter()
        .filter(|(_, t)| t.killed_turn <= 0 && t.resigned_turn <= 0)
        .map(|(&id, _)| id)
        .collect();
    let winner = if alive.len() == 1 { alive[0] } else { 0 };
    let score_of = |pid: PlayerId| game.state.tribes.get(&pid).map(|t| t.score).unwrap_or(0);

    Some(GameRecord {
        seed,
        tribes,
        samples,
        winner,
        final_scores: [score_of(1), score_of(2)],
        final_turn: game.state.settings.turn,
        moves,
        capital_lost_turn,
        explored,
    })
}

fn le_bytes<T: Copy, const W: usize>(values: &[T], to_le: fn(T) -> [u8; W]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * W);
    for &v in values {
        out.extend_from_slice(&to_le(v));
    }
    out
}

/// Write `games` as one shard; returns the number of samples written.
/// `config` (the generator's knobs) is stored in the header next to the column
/// names, as one sorted JSON string so equal inputs give byte-equal files.
pub fn write_shard(
    path: &Path,
    games: &[GameRecord],
    config: &BTreeMap<String, String>,
) -> anyhow::Result<usize> {
    let n: usize = games.iter().map(|g| g.samples.len()).sum();
    let mut sp_ptr: Vec<i64> = Vec::with_capacity(n + 1);
    let mut sp_idx: Vec<u16> = Vec::new();
    let mut sp_val: Vec<f32> = Vec::new();
    let mut player: Vec<f32> = Vec::with_capacity(n * PLAYER_DIM);
    let mut opp: Vec<f32> = Vec::with_capacity(n * OPP_COLUMNS.len());
    let mut meta: Vec<i32> = Vec::with_capacity(n * META_COLUMNS.len());
    let mut result: Vec<i32> = Vec::with_capacity(n * RESULT_COLUMNS.len());
    let mut seed: Vec<i64> = Vec::with_capacity(n);

    sp_ptr.push(0);
    for g in games {
        for s in &g.samples {
            sp_idx.extend_from_slice(&s.sp_idx);
            sp_val.extend_from_slice(&s.sp_val);
            sp_ptr.push(sp_idx.len() as i64);
            anyhow::ensure!(
                s.player.len() == PLAYER_DIM,
                "player vector is not {PLAYER_DIM} wide"
            );
            player.extend_from_slice(&s.player);
            opp.extend_from_slice(&side_scalars(&s.opp));
            meta.extend_from_slice(&[
                s.pov,
                s.turn,
                s.move_idx as i32,
                s.kind,
                s.my.score,
                s.opp.score,
                s.my.units,
                s.opp.units,
                s.my.cities,
                s.opp.cities,
                s.my.spt,
                s.opp.spt,
                s.my.techs,
                s.opp.techs,
                s.my.stars,
                s.opp.stars,
                s.my.tribe,
                s.opp.tribe,
            ]);

            let me = (s.pov - 1).clamp(0, 1) as usize;
            let elim = match g.winner {
                0 => 0,
                w if w == s.pov => 1,
                _ => -1,
            };
            result.extend_from_slice(&[
                elim,
                g.decisive() as i32,
                g.final_scores[me],
                g.final_scores[1 - me],
                g.final_turn,
                g.moves as i32,
                g.capital_lost_turn[me],
                g.capital_lost_turn[1 - me],
            ]);
            seed.push(g.seed);
        }
    }

    let sp_ptr_b = le_bytes(&sp_ptr, i64::to_le_bytes);
    let sp_idx_b = le_bytes(&sp_idx, u16::to_le_bytes);
    let sp_val_b = le_bytes(&sp_val, f32::to_le_bytes);
    let player_b = le_bytes(&player, f32::to_le_bytes);
    let opp_b = le_bytes(&opp, f32::to_le_bytes);
    let meta_b = le_bytes(&meta, i32::to_le_bytes);
    let result_b = le_bytes(&result, i32::to_le_bytes);
    let seed_b = le_bytes(&seed, i64::to_le_bytes);

    let tensors = vec![
        (
            "sp_ptr",
            TensorView::new(Dtype::I64, vec![n + 1], &sp_ptr_b)?,
        ),
        (
            "sp_idx",
            TensorView::new(Dtype::U16, vec![sp_idx.len()], &sp_idx_b)?,
        ),
        (
            "sp_val",
            TensorView::new(Dtype::F32, vec![sp_val.len()], &sp_val_b)?,
        ),
        (
            "player",
            TensorView::new(Dtype::F32, vec![n, PLAYER_DIM], &player_b)?,
        ),
        (
            "opp",
            TensorView::new(Dtype::F32, vec![n, OPP_COLUMNS.len()], &opp_b)?,
        ),
        (
            "meta",
            TensorView::new(Dtype::I32, vec![n, META_COLUMNS.len()], &meta_b)?,
        ),
        (
            "result",
            TensorView::new(Dtype::I32, vec![n, RESULT_COLUMNS.len()], &result_b)?,
        ),
        ("seed", TensorView::new(Dtype::I64, vec![n], &seed_b)?),
    ];

    let header: BTreeMap<&str, serde_json::Value> = BTreeMap::from([
        ("schema", SCHEMA.into()),
        ("spatial_len", SPATIAL_LEN.into()),
        ("channels", features::NUM_CHANNELS.into()),
        ("map_size", features::MAP_SIZE.into()),
        ("opp_columns", OPP_COLUMNS.to_vec().into()),
        ("meta_columns", META_COLUMNS.to_vec().into()),
        ("result_columns", RESULT_COLUMNS.to_vec().into()),
        ("games", games.len().into()),
        ("config", serde_json::to_value(config)?),
    ]);
    let metadata = HashMap::from([("value_corpus".to_string(), serde_json::to_string(&header)?)]);

    // tmp + rename, so an interrupted write never leaves a half shard behind.
    let tmp = path.with_extension("safetensors.tmp");
    safetensors::serialize_to_file(tensors, &Some(metadata), &tmp)?;
    std::fs::rename(&tmp, path)?;
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn short(sample_rate: f32, explore_eps: f32) -> CorpusConfig {
        CorpusConfig {
            max_turns: 6,
            sample_rate,
            explore_eps,
            ..Default::default()
        }
    }

    #[test]
    fn sparse_round_trip() {
        let mut dense = vec![0.0f32; SPATIAL_LEN];
        dense[0] = 1.0;
        dense[777] = -1.0;
        dense[SPATIAL_LEN - 1] = 0.25;
        let (idx, val) = sparse_encode(&dense);
        assert_eq!(idx, vec![0, 777, (SPATIAL_LEN - 1) as u16]);
        assert_eq!(sparse_decode(&idx, &val), dense);
    }

    #[test]
    fn same_seed_same_record() {
        let _switches = crate::game::hold_switches();
        let cfg = short(1.0, 0.2);
        assert_eq!(play_game(11, &cfg), play_game(11, &cfg));
    }

    /// A judge that scores every board the same is Greedy, so its corpus is Greedy's.
    #[test]
    fn a_blind_judge_plays_the_greedy_corpus() {
        use crate::ai::eval_server::DummyEvalHandle;
        let _switches = crate::game::hold_switches();
        let blind = Evaluator::Dummy(DummyEvalHandle::new());
        for fog_view in [false, true] {
            let cfg = CorpusConfig {
                fog_view,
                ..short(1.0, 0.2)
            };
            let greedy = play_game_with(12, &cfg, None).unwrap();
            assert!(greedy.moves > 40, "game ended after {} moves", greedy.moves);
            assert_eq!(play_game_with(12, &cfg, Some(&blind)), Some(greedy));
        }
    }

    /// A judge with opinions is consulted: its games are its own, and they repeat.
    #[test]
    fn a_judge_with_opinions_changes_the_game() {
        use crate::ai::eval_server::InlineEvalHandle;
        use crate::ai::network::PolyZeroNet;
        let _switches = crate::game::hold_switches();
        let varmap = candle_nn::VarMap::new();
        let vs = candle_nn::VarBuilder::from_varmap(
            &varmap,
            candle_core::DType::F32,
            &candle_core::Device::Cpu,
        );
        let net = std::sync::Arc::new(PolyZeroNet::new(vs).unwrap());
        let judge = Evaluator::Inline(InlineEvalHandle::new(net));
        let cfg = CorpusConfig {
            max_turns: 3,
            fog_view: true,
            ..short(1.0, 0.0)
        };
        let judged = play_game_with(13, &cfg, Some(&judge));
        assert!(judged.is_some());
        assert_eq!(judged, play_game_with(13, &cfg, Some(&judge)));
        assert_ne!(judged, play_game_with(13, &cfg, None));
    }

    /// Deciding on the fogged view is a different player from deciding on the true board.
    #[test]
    fn the_fog_view_changes_what_is_played() {
        let _switches = crate::game::hold_switches();
        let on_board = CorpusConfig {
            max_turns: 14,
            ..short(0.2, 0.0)
        };
        let in_fog = CorpusConfig {
            fog_view: true,
            ..on_board.clone()
        };
        assert!(
            (20..26).any(|seed| play_game(seed, &on_board) != play_game(seed, &in_fog)),
            "six games came out the same with and without the fog view"
        );
    }

    #[test]
    fn sampling_does_not_change_the_game() {
        let _switches = crate::game::hold_switches();
        let all = play_game(12, &short(1.0, 0.2)).unwrap();
        let none = play_game(12, &short(0.0, 0.2)).unwrap();
        assert!(none.samples.is_empty());
        assert!(!all.samples.is_empty());
        assert_eq!(
            (
                all.final_scores,
                all.moves,
                all.winner,
                all.explored,
                all.tribes
            ),
            (
                none.final_scores,
                none.moves,
                none.winner,
                none.explored,
                none.tribes
            )
        );
    }

    #[test]
    fn exploration_changes_the_game_and_zero_is_pure_greedy() {
        let _switches = crate::game::hold_switches();
        let pure = play_game(13, &short(0.0, 0.0)).unwrap();
        assert_eq!(pure.explored, 0);
        let noisy = play_game(13, &short(0.0, 0.5)).unwrap();
        assert!(noisy.explored > 0);
    }

    #[test]
    fn every_sampled_turn_has_a_start_and_at_most_one_mid_sample() {
        let _switches = crate::game::hold_switches();
        let g = play_game(14, &short(1.0, 0.0)).unwrap();
        let mut seen: HashMap<(PlayerId, i32), (usize, usize)> = HashMap::new();
        for s in &g.samples {
            let e = seen.entry((s.pov, s.turn)).or_default();
            match s.kind {
                KIND_TURN_START => e.0 += 1,
                KIND_MID_TURN => e.1 += 1,
                k => panic!("unknown kind {k}"),
            }
        }
        assert!(seen.len() >= 8, "only {} player-turns sampled", seen.len());
        for ((pov, turn), (starts, mids)) in seen {
            assert_eq!(starts, 1, "player {pov} turn {turn}");
            assert!(mids <= 1, "player {pov} turn {turn}");
        }
        for pair in g.samples.windows(2) {
            assert!(pair[0].move_idx <= pair[1].move_idx);
        }
    }

    #[test]
    fn side_scalars_match_the_player_vector() {
        let _switches = crate::game::hold_switches();
        // features.rs layout: [3]=spt [4]=score [5]=techs [9]=cities [10]=units.
        let g = play_game(15, &short(1.0, 0.0)).unwrap();
        for s in &g.samples {
            let [score, cities, units, spt, techs] = side_scalars(&s.my);
            let got = [
                s.player[4],
                s.player[9],
                s.player[10],
                s.player[3],
                s.player[5],
            ];
            for (a, b) in [score, cities, units, spt, techs].iter().zip(got) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "turn {} pov {}: {a} vs {b}",
                    s.turn,
                    s.pov
                );
            }
            let me = (s.pov - 1) as usize;
            assert_eq!(s.my.tribe, g.tribes[me] as i8 as i32);
            assert_eq!(s.opp.tribe, g.tribes[1 - me] as i8 as i32);
        }
    }

    #[test]
    fn fixed_pair_and_pool_draw() {
        let _switches = crate::game::hold_switches();
        let mirror = CorpusConfig {
            pair: Some([TribeType::Imperius, TribeType::Imperius]),
            ..short(0.0, 0.0)
        };
        assert_eq!(
            play_game(16, &mirror).unwrap().tribes,
            [TribeType::Imperius; 2]
        );
        for seed in 0..20 {
            let mut rng = SmallRng::seed_from_u64(seed);
            let [a, b] = pick_tribes(&CorpusConfig::default(), &mut rng);
            assert_ne!(a, b);
        }
    }

    fn read_i32(st: &safetensors::SafeTensors, name: &str) -> Vec<i32> {
        st.tensor(name)
            .unwrap()
            .data()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn result_rows_are_from_the_samples_point_of_view() {
        let _switches = crate::game::hold_switches();
        // No 6-turn game ends by elimination, so decide one by hand: player 2
        // eliminated player 1, whose capital fell on turn 9.
        let mut g = play_game(17, &short(1.0, 0.0)).unwrap();
        g.winner = 2;
        g.final_scores = [300, 4000];
        g.capital_lost_turn = [9, -1];
        let povs: Vec<PlayerId> = g.samples.iter().map(|s| s.pov).collect();
        assert!(povs.contains(&1) && povs.contains(&2));

        let dir = std::env::temp_dir().join(format!("value_corpus_pov_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("value_pov.safetensors");
        write_shard(&path, std::slice::from_ref(&g), &BTreeMap::new()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let result = read_i32(&st, "result");
        for (row, pov) in povs.iter().enumerate() {
            let r = &result[row * RESULT_COLUMNS.len()..(row + 1) * RESULT_COLUMNS.len()];
            let want = if *pov == 2 {
                [1, 1, 4000, 300, g.final_turn, g.moves as i32, -1, 9]
            } else {
                [-1, 1, 300, 4000, g.final_turn, g.moves as i32, 9, -1]
            };
            assert_eq!(r, want, "row {row}, pov {pov}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn shard_round_trip() {
        let _switches = crate::game::hold_switches();
        let cfg = short(1.0, 0.1);
        let games: Vec<GameRecord> = (20..23).filter_map(|s| play_game(s, &cfg)).collect();
        let n: usize = games.iter().map(|g| g.samples.len()).sum();
        let dir = std::env::temp_dir().join(format!("value_corpus_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("value_test.safetensors");
        let config = BTreeMap::from([("explore_eps".to_string(), "0.1".to_string())]);
        assert_eq!(write_shard(&path, &games, &config).unwrap(), n);

        let bytes = std::fs::read(&path).unwrap();
        let again = dir.join("value_again.safetensors");
        write_shard(&again, &games, &config).unwrap();
        assert_eq!(
            bytes,
            std::fs::read(&again).unwrap(),
            "equal games, unequal files"
        );

        let (_, md) = safetensors::SafeTensors::read_metadata(&bytes).unwrap();
        let header: serde_json::Value =
            serde_json::from_str(&md.metadata().as_ref().unwrap()["value_corpus"]).unwrap();
        assert_eq!(header["schema"], SCHEMA);
        assert_eq!(header["spatial_len"], SPATIAL_LEN);
        assert_eq!(
            header["meta_columns"].as_array().unwrap().len(),
            META_COLUMNS.len()
        );
        assert_eq!(header["config"]["explore_eps"], "0.1");

        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let shape = |name: &str| st.tensor(name).unwrap().shape().to_vec();
        assert_eq!(shape("sp_ptr"), vec![n + 1]);
        assert_eq!(shape("player"), vec![n, PLAYER_DIM]);
        assert_eq!(shape("opp"), vec![n, OPP_COLUMNS.len()]);
        assert_eq!(shape("meta"), vec![n, META_COLUMNS.len()]);
        assert_eq!(shape("result"), vec![n, RESULT_COLUMNS.len()]);
        assert_eq!(shape("seed"), vec![n]);

        let ptr: Vec<i64> = st
            .tensor("sp_ptr")
            .unwrap()
            .data()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(ptr[0], 0);
        assert!(ptr.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(*ptr.last().unwrap() as usize, shape("sp_idx")[0]);
        assert_eq!(shape("sp_idx"), shape("sp_val"));

        let result = read_i32(&st, "result");
        let mut row = 0;
        for g in &games {
            for s in &g.samples {
                let r = &result[row * RESULT_COLUMNS.len()..(row + 1) * RESULT_COLUMNS.len()];
                let me = (s.pov - 1) as usize;
                assert_eq!(r[1], g.decisive() as i32);
                assert_eq!((r[2], r[3]), (g.final_scores[me], g.final_scores[1 - me]));
                assert_eq!(r[0] != 0, g.decisive());
                row += 1;
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
