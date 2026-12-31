use clap::{CommandFactory, FromArgMatches, Parser, ValueEnum, parser::ValueSource};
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

const RANKED_FOLLOWUPS_ENV: &str = "POLYFISH_LATENT_SEQUENCE_RANKED_FOLLOWUPS";
const DEFAULT_SEARCH_WIDTH: usize = 12;
const DEFAULT_SEARCH_DEPTH: usize = 5;
const MAX_SEARCH_WIDTH: usize = 16;
const MAX_SEARCH_DEPTH: usize = 16;

fn ranked_followup_width() -> Result<Option<usize>, String> {
    match std::env::var(RANKED_FOLLOWUPS_ENV) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok(value) if value == "0" => Ok(None),
        Ok(value) => value
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=6506).contains(n))
            .map(Some)
            .ok_or_else(|| format!("{RANKED_FOLLOWUPS_ENV} must be 0 through 6506")),
        Err(error) => Err(format!("{RANKED_FOLLOWUPS_ENV}: {error}")),
    }
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Mode {
    GreedyReplay,
    StrategistReplay,
    GraphForkPanel,
    GraphMoveForks,
    GraphSequenceCorpus,
    GraphActorSearchProbe,
    GraphAttackArena,
    GraphPortfolio,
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
    A1,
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
    /// Sample this many exact turn starts per complete graph-mirror game.
    #[arg(long, requires = "replay_input")]
    factual_roots_per_game: Option<usize>,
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
    #[arg(long, default_value_t = 24)]
    sequence_paths_per_decision: usize,
    #[arg(long, requires = "seed_file")]
    sequence_draft_input: Option<PathBuf>,
    /// Collect contiguous plain Strategist demonstrations from the training split.
    #[arg(long, value_name = "SPLIT_JSON", requires_all = ["seed_file", "output"],
        conflicts_with_all = ["replay_input", "sequence_draft_input", "sequence_paths_per_decision"])]
    strategist_chunks: Option<PathBuf>,
    /// Record real A1 turns from both native arena seats on training maps.
    #[arg(long, value_name = "SPLIT_JSON", requires_all = ["seed_file", "output", "model", "native_model"],
        conflicts_with_all = ["replay_input", "strategist_chunks", "sequence_draft_input"])]
    actor_chunks_split: Option<PathBuf>,
    /// Explore actor choices during mirror self-play or native actor capture.
    #[arg(long, default_value_t = 0.0)]
    self_play_temperature: f32,
    /// Reproducible exploration seed for the collection.
    #[arg(long, default_value_t = 0)]
    self_play_sampling_seed: u64,
    /// Maximum distinct legal first moves per native sequence search.
    #[arg(long, default_value_t = DEFAULT_SEARCH_WIDTH)]
    search_width: usize,
    /// Maximum actions per imagined native sequence, including the first move.
    #[arg(long, default_value_t = DEFAULT_SEARCH_DEPTH)]
    search_depth: usize,
}

fn main() -> Result<(), String> {
    let matches = Args::command().get_matches();
    let mut args = Args::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    if matches.value_source("goal_executor") == Some(ValueSource::DefaultValue)
        && args.mode == Mode::GraphMirror
        && args.native_backend == NativeBackend::Metal
        && std::env::var_os("POLYFISH_LATENT_PROPOSAL").is_some()
    {
        args.goal_executor = GoalExecutor::A1;
    }
    let a1_mirror = args.mode == Mode::GraphMirror && args.goal_executor == GoalExecutor::A1;
    if args.goal_executor == GoalExecutor::A1
        && (!a1_mirror || args.native_backend != NativeBackend::Metal)
    {
        return Err("the A1 goal executor requires graph-mirror with Metal".into());
    }
    if args.graph_fresh_forks && args.mode != Mode::GraphMoveForks {
        return Err("--graph-fresh-forks requires graph-move-forks".into());
    }
    if args.mode == Mode::GraphForkPanel && args.goal_executor == GoalExecutor::Model {
        return Err("graph-fork-panel requires a deterministic goal executor".into());
    }
    if args.factual_roots_per_game.is_some_and(|count| {
        count == 0 || args.mode != Mode::GraphActorSearchProbe
    }) {
        return Err("--factual-roots-per-game needs a positive count in graph-actor-search-probe".into());
    }
    if args.games == 0 || !(1..=30).contains(&args.max_turns) {
        return Err("require positive games and 1–30 max turns".into());
    }
    if args.mode == Mode::GraphSequenceCorpus
        && !(1..=128).contains(&args.sequence_paths_per_decision)
    {
        return Err("require 1–128 sequence paths per decision".into());
    }
    if args.sequence_draft_input.is_some() && args.mode != Mode::GraphSequenceCorpus {
        return Err("--sequence-draft-input requires graph-sequence-corpus".into());
    }
    if args.strategist_chunks.is_some()
        && (args.mode != Mode::GraphSequenceCorpus || args.fixed_policy != FixedPolicy::Strategist)
    {
        return Err("--strategist-chunks requires graph-sequence-corpus with Strategist".into());
    }
    if args.actor_chunks_split.is_some()
        && (args.mode != Mode::GraphActorSearchProbe
            || args.fixed_policy != FixedPolicy::Strategist)
    {
        return Err(
            "--actor-chunks-split requires graph-actor-search-probe with Strategist".into(),
        );
    }
    if !args.self_play_temperature.is_finite() || args.self_play_temperature < 0.0 {
        return Err("--self-play-temperature must be finite and nonnegative".into());
    }
    if args.self_play_temperature > 0.0
        && !(args.actor_chunks_split.is_some()
            || args.mode == Mode::GraphMirror && args.goal_executor == GoalExecutor::Model
            || a1_mirror)
    {
        return Err("--self-play-temperature requires actor capture or graph-mirror with the model actor".into());
    }
    if !(1..=MAX_SEARCH_WIDTH).contains(&args.search_width)
        || !(1..=MAX_SEARCH_DEPTH).contains(&args.search_depth)
    {
        return Err(format!(
            "--search-width must be 1 through {MAX_SEARCH_WIDTH} and --search-depth 1 through {MAX_SEARCH_DEPTH}"
        ));
    }
    let variable_search =
        args.search_width != DEFAULT_SEARCH_WIDTH || args.search_depth != DEFAULT_SEARCH_DEPTH;
    if variable_search
        && (args.mode != Mode::GraphActorSearchProbe && !a1_mirror
            || args.native_model.is_none()
            || args.model.is_none())
    {
        return Err("custom search width or depth requires the native actor probe or A1 graph-mirror".into());
    }
    if args.actor_chunks_split.is_some()
        && args.search_depth > DEFAULT_SEARCH_DEPTH
        && ranked_followup_width()?.is_some()
    {
        return Err("ranked actor capture uses five-action training chunks".into());
    }
    if std::env::var("POLYFISH_PILOT_A1_REPAIR_DIAGNOSTIC").as_deref() == Ok("1")
        && (args.mode != Mode::GraphActorSearchProbe || args.actor_chunks_split.is_some())
    {
        return Err("unvalidated A1 repair is available only in the evaluation probe".into());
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
