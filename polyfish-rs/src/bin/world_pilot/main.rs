use clap::{Parser, ValueEnum};
use polyfish::TribeType;
use polyfish::types::{MapSize, MapType, ModeType};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

mod seeding;

mod collect;

use collect::*;

#[cfg(all(feature = "metal-eval", target_os = "macos"))]
mod choice;
mod features;
mod goal;
mod graph_pilot;
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
mod metal_pilot;
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
mod native;
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
mod native_batch;
mod sampling;
mod terminal;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Mode {
    StrategistReplay,
    GraphPortfolio,
    GraphMirror,
    GraphReplay,
    GraphParity,
    PpoCollect,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum GoalChoice {
    Model,
    SlowOnly,
}

#[derive(Parser)]
#[command(about = "Collect world-model trajectories and PPO rollouts")]
struct Args {
    #[arg(value_enum)]
    mode: Mode,
    #[arg(long)]
    output: Option<String>,
    #[arg(long)]
    replay_input: Option<PathBuf>,
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    native_model: Option<String>,
    #[arg(long, default_value_t = 8)]
    native_workers: usize,
    #[arg(long, default_value_t = 1)]
    native_evaluators: usize,
    #[arg(long, default_value_t = 64)]
    native_batch_size: usize,
    #[arg(long, default_value_t = 6144)]
    native_batch_work: usize,
    #[arg(long, default_value_t = 1000)]
    native_coalesce_us: u64,
    #[arg(long, default_value_t = 1)]
    games: usize,
    #[arg(long, default_value_t = 30000)]
    base_seed: i64,
    #[arg(long)]
    seed_file: Option<PathBuf>,
    #[arg(long, default_value_t = 30)]
    max_turns: i32,
    #[arg(long, default_value = "model")]
    goal_choice: GoalChoice,
    #[arg(long)]
    comparison_ppo: Option<String>,
    #[arg(long, default_value = "metal")]
    ppo_backend: String,
    /// Zero selects the backend default (one Candle server or three Metal servers).
    #[arg(long, default_value_t = 0)]
    comparison_eval_servers: usize,
    #[arg(long)]
    ppo_verify_shapes: bool,
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    if args.games == 0 || !(1..=30).contains(&args.max_turns) {
        return Err("require positive games and 1–30 max turns".into());
    }
    if [
        args.native_workers,
        args.native_evaluators,
        args.native_batch_size,
        args.native_batch_work,
    ]
    .contains(&0)
    {
        return Err("worker and batch limits must be positive".into());
    }
    graph_pilot::run(&args)
}

#[test]
fn rejects_retired_opponent_selector() {
    assert!(Args::try_parse_from(["world_pilot", "graph-portfolio"]).is_ok());
    assert!(
        Args::try_parse_from(["world_pilot", "graph-portfolio", "--fixed-policy", "greedy"])
            .is_err()
    );
}
