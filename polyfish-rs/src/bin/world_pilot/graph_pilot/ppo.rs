use super::*;
use polyfish::ai::eval_backend::{self, PlayerBackend};
use polyfish::ai::eval_server::{EvalServerConfig, Evaluator};
use polyfish::ai::network::PolyZeroNet;
use std::sync::Arc;
use std::time::Duration;

use crate::sampling::{self, ActorDecision, SamplingSpec};
use flate2::{Compression, write::GzEncoder};
use polyfish::ai::features::{MAP_SIZE, RawFeatures, state_to_cpu_features};
use polyfish::ai::mapper::{DecomposedMapper, NUM_MOVE_OPTIONS};
use polyfish::ai::policy_composer::compute_move_log_probs_raw;
use std::fs::File;
use std::io::{BufWriter, Write};

const MAGIC: &[u8; 8] = b"PFPPO002";
const CODE_LIMITS: [usize; 4] = [
    DecomposedMapper::move_type_to_idx(MoveType::Resign) + 1,
    MAP_SIZE * MAP_SIZE + 1,
    MAP_SIZE * MAP_SIZE + 1,
    NUM_MOVE_OPTIONS + 1,
];

fn observation(view: &Game) -> Result<RawFeatures, String> {
    state_to_cpu_features(&view.state, view.current_player_id()).map_err(|e| e.to_string())
}

fn evaluate(
    evaluator: &Evaluator,
    input: RawFeatures,
    moves: &[Box<dyn Move>],
    spec: Option<SamplingSpec>,
) -> Result<(f32, ActorDecision), String> {
    let (value, _, raw) = evaluator
        .evaluate(vec![input])
        .pop()
        .ok_or("PPO evaluator returned no row")?;
    let scores = compute_move_log_probs_raw(&raw, moves, 11);
    if !value.is_finite() || scores.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite PPO logits or value".into());
    }
    sampling::choose(&scores, spec).map(|choice| (value.tanh(), choice))
}

fn codes(moves: &[Box<dyn Move>]) -> Result<Vec<[u8; 4]>, String> {
    moves
        .iter()
        .map(|mv| {
            let code = move_code(mv.as_ref(), 11);
            if code.iter().zip(CODE_LIMITS).any(|(&x, width)| x >= width) {
                return Err("PPO legal move exceeds policy head dimensions".into());
            }
            Ok(code.map(|x| x as u8))
        })
        .collect()
}

fn sparse(input: &RawFeatures, buffer: &mut Vec<u8>) -> Result<u16, String> {
    buffer.clear();
    if input.spatial.len() != RawFeatures::spatial_len()
        || input.player.len() != RawFeatures::player_len()
    {
        return Err("PPO observation shape differs from the network".into());
    }
    let mut count = 0u16;
    for (index, &value) in input.spatial.iter().chain(&input.player).enumerate() {
        if value != 0.0 {
            if !value.is_finite() {
                return Err("nonfinite PPO observation".into());
            }
            count += 1;
            buffer.extend_from_slice(&(index as u16).to_le_bytes());
            buffer.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(count)
}

#[derive(Default, Serialize)]
struct Counts {
    decisions: usize,
    moves: usize,
    turns: usize,
    early_turns: usize,
    early_immediate_passes: usize,
    middle_turns: usize,
    middle_immediate_passes: usize,
    eliminations: usize,
    verified: usize,
}

impl Counts {
    fn add(&mut self, other: Self) {
        self.decisions += other.decisions;
        self.moves += other.moves;
        self.turns += other.turns;
        self.early_turns += other.early_turns;
        self.early_immediate_passes += other.early_immediate_passes;
        self.middle_turns += other.middle_turns;
        self.middle_immediate_passes += other.middle_immediate_passes;
        self.eliminations += other.eliminations;
        self.verified += other.verified;
    }
}

struct ReplayPly {
    command: Action,
    features: Option<u64>,
    candidate_codes: Vec<[u8; 4]>,
}

fn verify_replay(
    mut game: Game,
    tape: &[ReplayPly],
    result: (f32, f32, bool),
) -> Result<(), String> {
    for row in tape {
        if is_game_over(&game.state) {
            return Err("PPO replay continued after a terminal state".into());
        }
        let view = polyfish::research::observation(&game, game.current_player_id());
        let moves = legal_in_view(&game, &view);
        if let Some(hash) = row.features {
            if observation(&view)?.hash() != hash || codes(&moves)? != row.candidate_codes {
                return Err("PPO replay feature or legal-candidate mismatch".into());
            }
        }
        let selected = moves
            .iter()
            .find(|mv| Action::from_move(mv.as_ref()).is_ok_and(|action| action == row.command))
            .ok_or("PPO replay action was illegal")?;
        let _undo = commit(&mut game, selected.as_ref())?;
    }
    if !is_game_over(&game.state) || result_of(&game, 1) != result {
        return Err("PPO replay terminal mismatch".into());
    }
    Ok(())
}

fn write_decision(
    stream: &mut impl Write,
    header: (i32, i32, usize),
    candidates: &[[u8; 4]],
    encoded: &[u8],
    count: u16,
    value: f32,
    choice: ActorDecision,
) -> Result<(), String> {
    let (pov, turn, ply) = header;
    let mut data = [0u8; 20];
    data[0] = 1;
    data[1] = pov as u8;
    data[2..4].copy_from_slice(&(turn as u16).to_le_bytes());
    data[4..6].copy_from_slice(&(ply as u16).to_le_bytes());
    data[6..8].copy_from_slice(&(choice.index as u16).to_le_bytes());
    data[8..10].copy_from_slice(&(candidates.len() as u16).to_le_bytes());
    data[10..12].copy_from_slice(&count.to_le_bytes());
    let logp = choice
        .behavior_logp
        .ok_or("PPO sample has no probability")? as f32;
    data[12..16].copy_from_slice(&logp.to_le_bytes());
    data[16..20].copy_from_slice(&value.to_le_bytes());
    stream
        .write_all(&data)
        .and_then(|_| stream.write_all(candidates.as_flattened()))
        .and_then(|_| stream.write_all(encoded))
        .map_err(|e| e.to_string())
}

fn write_ending(
    stream: &mut impl Write,
    game: &Game,
    result: (f32, f32, bool),
    counts: &Counts,
) -> Result<(), String> {
    let mut end = [0u8; 18];
    end[0] = 2;
    end[1] = u8::from(result.2);
    end[2..4].copy_from_slice(&(game.state.settings.turn as u16).to_le_bytes());
    end[4..8].copy_from_slice(&result.0.to_le_bytes());
    end[8..10].copy_from_slice(&(counts.moves as u16).to_le_bytes());
    end[10..12].copy_from_slice(&(counts.early_turns as u16).to_le_bytes());
    end[12..14].copy_from_slice(&(counts.early_immediate_passes as u16).to_le_bytes());
    end[14..16].copy_from_slice(&(counts.middle_turns as u16).to_le_bytes());
    end[16..18].copy_from_slice(&(counts.middle_immediate_passes as u16).to_le_bytes());
    stream.write_all(&end).map_err(|e| e.to_string())
}

fn play(
    args: &Args,
    entry: SeedEntry,
    evaluator: &Evaluator,
    output: &Path,
) -> Result<Counts, String> {
    let mut game = seed_game(entry, args.max_turns);
    let initial = args.ppo_verify_shapes.then(|| game.clone());
    let staging = output.join(format!("{}.staging.gz", entry.seed));
    let target = output.join(format!("{}.ppo.gz", entry.seed));
    let file = File::create(&staging).map_err(|e| e.to_string())?;
    let mut stream = GzEncoder::new(BufWriter::new(file), Compression::fast());
    stream
        .write_all(MAGIC)
        .and_then(|_| stream.write_all(&entry.seed.to_le_bytes()))
        .map_err(|e| e.to_string())?;
    let mut counts = Counts::default();
    let mut encoded = Vec::new();
    let mut tape = Vec::new();
    for _ in 0..80 {
        if is_game_over(&game.state) {
            break;
        }
        counts.turns += 1;
        let pov = game.current_player_id();
        let turn = game.state.settings.turn;
        counts.early_turns += usize::from(turn < 10);
        counts.middle_turns += usize::from(turn >= 10);
        if args.ppo_verify_shapes && turn <= 1 {
            let mut altered = game.clone();
            if let Some(enemy) = altered.state.tribes.get_mut(&(3 - pov)) {
                enemy.stars = enemy.stars.saturating_add(100);
            }
            let visible = polyfish::research::observation(&game, pov);
            let redacted = polyfish::research::observation(&altered, pov);
            if observation(&visible)?.hash() != observation(&redacted)?.hash() {
                return Err("PPO observation depends on the opponent's hidden stars".into());
            }
        }
        for ply in 0..MAX_PLIES {
            let view = polyfish::research::observation(&game, pov);
            let moves = legal_in_view(&game, &view);
            if moves.is_empty() {
                return Err("PPO has no legal actions before the game ended".into());
            }
            let mut recorded_codes = Vec::new();
            let mut recorded_hash = None;
            let choice = if moves.len() == 1 {
                0
            } else {
                let input = observation(&view)?;
                let count = sparse(&input, &mut encoded)?;
                recorded_codes = codes(&moves)?;
                if args.ppo_verify_shapes {
                    recorded_hash = Some(input.hash());
                }
                let spec = SamplingSpec {
                    temperature: 1.0,
                    draw: sampling::draw(31602, 0, entry.seed, pov, turn, ply),
                };
                let (value, choice) = evaluate(evaluator, input, &moves, Some(spec))?;
                write_decision(
                    &mut stream,
                    (pov, turn, counts.moves),
                    &recorded_codes,
                    &encoded,
                    count,
                    value,
                    choice,
                )?;
                counts.decisions += 1;
                choice.index
            };
            let action = &moves[choice];
            if ply == 0 && moves.len() > 1 && action.move_type() == MoveType::EndTurn {
                counts.early_immediate_passes += usize::from(turn < 10);
                counts.middle_immediate_passes += usize::from(turn >= 10);
            }
            if args.ppo_verify_shapes {
                tape.push(ReplayPly {
                    command: Action::from_move(action.as_ref()).map_err(|e| e.to_string())?,
                    features: recorded_hash,
                    candidate_codes: recorded_codes,
                });
            }
            let _undo = commit(&mut game, action.as_ref())?;
            counts.moves += 1;
            if is_game_over(&game.state) || game.current_player_id() != pov {
                break;
            }
        }
        if !is_game_over(&game.state) && game.current_player_id() == pov {
            return Err("PPO exceeded the turn's legal-move guard".into());
        }
    }
    if !is_game_over(&game.state) {
        return Err("PPO failed to reach a valid ending".into());
    }
    let result = result_of(&game, 1);
    counts.eliminations = usize::from(result.2);
    if let Some(initial) = initial {
        verify_replay(initial, &tape, result)?;
        counts.verified = 1;
    }
    write_ending(&mut stream, &game, result, &counts)?;
    let mut file = stream.finish().map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())?;
    fs::rename(staging, target).map_err(|e| e.to_string())?;
    Ok(counts)
}

fn collect(args: &Args, evaluator: &Evaluator) -> Result<(), String> {
    let start = Instant::now();
    let output = graph_output(args)?;
    let seeds = seeds(args)?;
    let rows: Result<Vec<_>, _> = pool(args)?.install(|| {
        seeds
            .par_iter()
            .map(|&entry| {
                play(args, entry, evaluator, output)
                    .map_err(|e| format!("PPO seed {}: {e}", entry.seed))
            })
            .collect()
    });
    let mut totals = Counts::default();
    let rows = rows?;
    let games = rows.len();
    for row in rows {
        totals.add(row);
    }
    println!(
        "{}",
        json!({"games":games, "seconds":start.elapsed().as_secs_f64(), "counts":totals})
    );
    Ok(())
}

fn backend(args: &Args) -> Result<(eval_backend::EvalBackendKind, usize), String> {
    let kind =
        eval_backend::resolve_eval_backend_kind(&args.ppo_backend).map_err(|e| e.to_string())?;
    let workers = eval_backend::resolve_eval_servers(kind, args.comparison_eval_servers)
        .map_err(|_| "--ppo-backend candle supports only one --comparison-eval-servers worker")?;
    Ok((kind, workers))
}

pub(super) fn run(args: &Args) -> Result<(), String> {
    let model_path = args
        .comparison_ppo
        .as_deref()
        .ok_or("ppo-collect needs --comparison-ppo")?;
    let (backend, workers) = backend(args)?;
    let device = eval_backend::select_device().map_err(|e| e.to_string())?;
    let vb = unsafe {
        candle_nn::VarBuilder::from_mmaped_safetensors(
            &[model_path],
            candle_core::DType::F32,
            &device,
        )
    }
    .map_err(|e| e.to_string())?;
    let model = Arc::new(PolyZeroNet::new(vb).map_err(|e| e.to_string())?);
    let (servers, _, evaluator, _) = eval_backend::build_two_player_evaluators(
        backend,
        workers,
        EvalServerConfig {
            max_batch: 256,
            coalesce_timeout: Duration::from_millis(1),
            cache_capacity: eval_backend::split_cache_capacity(524288, workers),
            pipeline_workers: 2,
        },
        PlayerBackend {
            model_path,
            candle_net: &model,
        },
        None,
    );

    let result = collect(args, &evaluator);
    drop(evaluator);
    for server in servers {
        server.shutdown();
    }
    result
}

#[test]
fn candle_collection_uses_one_server() {
    let mut args = Args::parse_from(["world_pilot", "ppo-collect", "--ppo-backend", "candle"]);
    assert_eq!(backend(&args).unwrap().1, 1);
    args.comparison_eval_servers = 1;
    assert_eq!(backend(&args).unwrap().1, 1);
    args.comparison_eval_servers = 2;
    assert!(backend(&args).is_err());
}
