use clap::{Parser, ValueEnum};
use polyfish::TribeType;
use polyfish::types::{MapSize, MapType, ModeType};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

mod seeding;

#[cfg(feature = "world-pilot")]
mod collect;

#[cfg(feature = "world-pilot")]
use collect::*;

mod choice;
mod features;
mod goal;
mod graph_pilot;
#[cfg(all(feature = "world-pilot", feature = "metal-eval", target_os = "macos"))]
mod metal_pilot;
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
mod native;
#[cfg(all(feature = "world-pilot", feature = "metal-eval", target_os = "macos"))]
mod native_batch;
mod sampling;
mod terminal;
mod trajectory;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Mode {
    GreedyReplay,
    StrategistReplay,
    GraphForkPanel,
    GraphMoveForks,
    GraphActorSearchProbe,
    GraphMirror,
    GraphReplay,
    GraphParity,
    ComparisonArena,
    PpoCollect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
enum FixedPolicy {
    Greedy,
    Strategist,
}

fn legacy_prefix() -> FixedPolicy {
    FixedPolicy::Greedy
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
enum GoalExecutor {
    Strategist,
    StrategistSearch,
    Directed,
    Model,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum GoalChoice {
    Model,
    FirstReach,
    ReachValue,
    Guarded,
    PolicyOnly,
    Direct,
    SlowOnly,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum NativeBackend {
    Tch,
    Metal,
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
    #[arg(long, conflicts_with = "replay_input", requires = "output")]
    graph_fresh_forks: bool,
    #[arg(long, requires = "graph_fresh_forks")]
    graph_fork_build_structure: Option<i8>,
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    native_model: Option<String>,
    #[arg(long, default_value = "metal")]
    native_backend: NativeBackend,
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
    #[arg(long, default_value = "strategist")]
    goal_executor: GoalExecutor,
    #[arg(long, default_value = "strategist")]
    fixed_policy: FixedPolicy,
    #[arg(long, default_value_t = 0.02)]
    goal_margin: f64,
    #[arg(long)]
    graph_discard_records: bool,
    #[arg(long)]
    comparison_trace: bool,
    #[arg(long)]
    comparison_ppo: Option<String>,
    #[arg(long, default_value = "metal")]
    ppo_backend: String,
    #[arg(long, default_value_t = 2)]
    comparison_eval_servers: usize,
    #[arg(long)]
    ppo_verify_shapes: bool,
    #[arg(long, default_value_t = 3)]
    graph_fork_min_turn: i32,
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    if args.graph_fresh_forks && args.mode != Mode::GraphMoveForks {
        return Err("--graph-fresh-forks requires graph-move-forks".into());
    }
    if args.mode == Mode::GraphForkPanel && args.goal_executor == GoalExecutor::Model {
        return Err("graph-fork-panel requires a deterministic goal executor".into());
    }
    if args.games == 0 || !(1..=30).contains(&args.max_turns) {
        return Err("require positive games and 1–30 max turns".into());
    }
    if args.native_workers == 0
        || args.native_evaluators == 0
        || args.native_batch_size == 0
        || args.native_batch_work == 0
        || args.comparison_eval_servers == 0
        || args.graph_fork_min_turn < 0
    {
        return Err(
            "worker and batch limits must be positive and the fork turn nonnegative".into(),
        );
    }
    graph_pilot::run(&args)
}
