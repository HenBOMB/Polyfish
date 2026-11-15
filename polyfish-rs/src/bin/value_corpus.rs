//! Generates the value-head corpus `value_lab.py` trains and grades on
//! (EXP_VALUE_001): a sparse sample of positions per game and raw results.
//! Both seats are Greedy, or `greedy-judge` reading `--judge` (EXP_VALUE_003).
//! CPU only.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use candle_core::Device;
use clap::Parser;
use polyfish::ai::eval_server::{Evaluator, InlineEvalHandle};
use polyfish::ai::network::PolyZeroNet;
use polyfish::ai::value_corpus::{CorpusConfig, GameRecord, play_game_with, write_shard};
use polyfish::types::TribeType;
use rayon::prelude::*;
use strum::IntoEnumIterator;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Games to play; game i uses seed + i, one game per seed.
    #[arg(long, default_value_t = 1000)]
    games: usize,

    /// Base seed. Keep train and test corpora on disjoint ranges.
    #[arg(long, default_value_t = 1)]
    seed: i64,

    #[arg(long, default_value = "value_corpus")]
    out_dir: PathBuf,

    #[arg(long, default_value_t = 2000)]
    games_per_shard: usize,

    /// Per-move chance of playing a draw from Greedy's softmax; 0 = pure Greedy.
    #[arg(long, default_value_t = 0.03)]
    explore_eps: f32,

    /// Per-player-turn chance of recording that turn (its first decision plus
    /// one random later one).
    #[arg(long, default_value_t = 0.1)]
    sample_rate: f32,

    #[arg(long, default_value_t = 45)]
    max_turns: i32,

    /// Tribe pool; each game draws two distinct tribes from it.
    #[arg(long, default_value = "Imperius,Bardur,Oumaji,Kickoo,XinXi")]
    tribes: String,

    /// Fixed "P1,P2" tribes instead of the pool, e.g. Imperius,Imperius.
    #[arg(long)]
    pair: Option<String>,

    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    symmetric: bool,

    /// 2 = Domination, what the training loop and the arena play.
    #[arg(long, default_value_t = 2)]
    gamemode: u8,

    /// Worker threads; 0 = all cores.
    #[arg(long, default_value_t = 0)]
    workers: usize,

    /// Each mover decides on its fog-obscured view, as in the arena. Implied by --judge.
    #[arg(long, default_value_t = false)]
    fog_view: bool,

    /// Value checkpoint: both seats are played by greedy-judge reading it
    /// (GREEDY_JUDGE_* knobs apply; adversarial search is switched on).
    #[arg(long)]
    judge: Option<PathBuf>,
}

fn parse_tribe(s: &str) -> anyhow::Result<TribeType> {
    TribeType::iter()
        .filter(|t| !matches!(t, TribeType::None | TribeType::Nature))
        .find(|t| format!("{t:?}").eq_ignore_ascii_case(s.trim()))
        .ok_or_else(|| anyhow::anyhow!("unknown tribe {s:?}"))
}

fn parse_tribes(s: &str) -> anyhow::Result<Vec<TribeType>> {
    s.split(',')
        .filter(|p| !p.trim().is_empty())
        .map(parse_tribe)
        .collect()
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let pool = parse_tribes(&args.tribes)?;
    anyhow::ensure!(!pool.is_empty(), "--tribes is empty");
    let pair = match &args.pair {
        Some(p) => {
            let t = parse_tribes(p)?;
            anyhow::ensure!(t.len() == 2, "--pair takes exactly two tribes, got {p:?}");
            Some([t[0], t[1]])
        }
        None => None,
    };
    anyhow::ensure!(
        args.games_per_shard > 0,
        "--games-per-shard must be positive"
    );
    anyhow::ensure!(
        (0.0..=1.0).contains(&args.explore_eps),
        "--explore-eps must be in [0, 1]"
    );
    anyhow::ensure!(
        (0.0..=1.0).contains(&args.sample_rate),
        "--sample-rate must be in [0, 1]"
    );

    let fog_view = args.fog_view || args.judge.is_some();
    let cfg = CorpusConfig {
        pool,
        pair,
        max_turns: args.max_turns,
        gamemode: args.gamemode,
        symmetric: args.symmetric,
        explore_eps: args.explore_eps,
        sample_rate: args.sample_rate,
        fog_view,
        ..Default::default()
    };
    let judge = match &args.judge {
        Some(path) => {
            polyfish::game::set_adversarial_search(true);
            let vs = unsafe {
                candle_nn::VarBuilder::from_mmaped_safetensors(
                    &[path],
                    candle_core::DType::F32,
                    &Device::Cpu,
                )?
            };
            Some(Arc::new(PolyZeroNet::new(vs)?))
        }
        None => None,
    };
    std::fs::create_dir_all(&args.out_dir)?;

    let mut info = BTreeMap::new();
    info.insert("explore_eps".to_string(), args.explore_eps.to_string());
    info.insert("sample_rate".to_string(), args.sample_rate.to_string());
    info.insert("max_turns".to_string(), args.max_turns.to_string());
    info.insert("gamemode".to_string(), args.gamemode.to_string());
    info.insert("symmetric".to_string(), args.symmetric.to_string());
    info.insert("fog_view".to_string(), fog_view.to_string());
    let player = match &args.judge {
        Some(path) => format!(
            "greedy-judge:{}:margin={}",
            path.file_stem().unwrap_or_default().to_string_lossy(),
            std::env::var("GREEDY_JUDGE_MARGIN").unwrap_or_else(|_| "0".to_string()),
        ),
        None => "greedy".to_string(),
    };
    info.insert("player".to_string(), player.clone());
    info.insert(
        "tribes".to_string(),
        args.pair
            .clone()
            .map(|p| format!("pair:{p}"))
            .unwrap_or_else(|| args.tribes.clone()),
    );

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.workers)
        .build()?;
    println!(
        "value_corpus: {} games from seed {} -> {} ({} threads, player {}, fog view {}, explore {}, sample rate {}, {} turns)",
        args.games,
        args.seed,
        args.out_dir.display(),
        pool.current_num_threads(),
        player,
        fog_view,
        args.explore_eps,
        args.sample_rate,
        args.max_turns,
    );

    let started = Instant::now();
    let (mut played, mut aborted, mut samples, mut decisive, mut moves) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut first = 0usize;
    while first < args.games {
        let count = args.games_per_shard.min(args.games - first);
        let base = args.seed + first as i64;
        let records: Vec<Option<GameRecord>> = pool.install(|| {
            (0..count as i64)
                .into_par_iter()
                .map_init(
                    || {
                        judge
                            .as_ref()
                            .map(|net| Evaluator::Inline(InlineEvalHandle::new(net.clone())))
                    },
                    |evaluator, i| play_game_with(base + i, &cfg, evaluator.as_ref()),
                )
                .collect()
        });
        let games: Vec<GameRecord> = records.into_iter().flatten().collect();
        aborted += count - games.len();
        played += games.len();
        decisive += games.iter().filter(|g| g.decisive()).count();
        moves += games.iter().map(|g| g.moves).sum::<usize>();

        let path = args
            .out_dir
            .join(format!("value_{base}_{count}.safetensors"));
        samples += write_shard(&path, &games, &info)?;
        first += count;
        println!(
            "  {first}/{} games  {samples} samples  {:.0}s",
            args.games,
            started.elapsed().as_secs_f32()
        );
    }

    let secs = started.elapsed().as_secs_f64();
    let per = |x: usize| {
        if played > 0 {
            x as f64 / played as f64
        } else {
            0.0
        }
    };
    println!(
        "VALUE_CORPUS: {}",
        serde_json::json!({
            "games": played,
            "aborted": aborted,
            "samples": samples,
            "samples_per_game": per(samples),
            "eliminations": decisive,
            "elimination_share": per(decisive),
            "moves_per_game": per(moves),
            "seconds": secs,
            "games_per_second": if secs > 0.0 { played as f64 / secs } else { 0.0 },
        })
    );
    Ok(())
}
