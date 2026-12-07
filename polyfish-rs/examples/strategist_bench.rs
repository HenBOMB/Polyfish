use anyhow::{Context, Result, bail};
use clap::Parser;
use polyfish::{
    Action, Game,
    ai::{
        strategist::MacroGoal,
        strategist_input::{FixedAgent, FixedOpponent, Input},
    },
    mapgen::{MapGenSettings, generate},
    types::{MapSize, MapType, ModeType},
};
use serde_json::json;
use std::{collections::BTreeMap, time::Instant};

const POLICIES: [FixedOpponent; 2] = [FixedOpponent::Greedy, FixedOpponent::Strategist];

#[derive(Parser)]
#[command(about = "Compare Strategist and Greedy on fixed pre-action positions")]
struct Args {
    #[arg(long, default_value_t = 101)]
    seed_start: i64,
    #[arg(long, default_value_t = 32)]
    seeds: usize,
    #[arg(long, default_value_t = 2000)]
    positions: usize,
    #[arg(long, default_value_t = 30)]
    max_turns: i32,
    #[arg(long, default_value_t = 3)]
    repeats: usize,
    #[arg(long, default_value = "imperius")]
    tribe1: String,
    #[arg(long, default_value = "bardur")]
    tribe2: String,
    /// Apply the optional goal to Strategist.
    #[arg(long)]
    goal: Option<MacroGoal>,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn cpu_ns() -> Option<u64> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the process clock writes into a live, aligned timespec.
    if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) } == 0 {
        Some((time.tv_sec as u64) * 1_000_000_000 + time.tv_nsec as u64)
    } else {
        None
    }
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn cpu_ns() -> Option<u64> {
    None
}

fn game(seed: i64, args: &Args) -> Result<Game> {
    let tribes = vec![
        polyfish::research::research_tribe(&args.tribe1).context("tribe1")?,
        polyfish::research::research_tribe(&args.tribe2).context("tribe2")?,
    ];
    let mut g = Game::new();
    g.state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes,
        seed,
        symmetric: true,
        ..Default::default()
    });
    g.state.settings.mode = ModeType::Domination;
    g.state.settings.max_turns = args.max_turns;
    g.post_load();
    Ok(g)
}

// Positions enter the corpus only when the entire acting-player turn completes.
fn corpus(args: &Args) -> Result<Vec<(usize, Game)>> {
    let mut positions = Vec::new();
    for offset in 0..args.seeds {
        let seed = args
            .seed_start
            .checked_add(offset as i64)
            .context("seed overflow")?;
        let mut g = game(seed, args)?;
        let mut agents = [(); 2].map(|_| FixedOpponent::Greedy.agent());
        let mut pending = Vec::new();
        let mut count = 0;
        while !polyfish::functions::is_game_over(&g.state) && count < 2000 {
            let seat = g.current_player_id();
            let turn = g.state.settings.turn;
            // Ruin rewards advance the live RNG seed without starting another game.
            pending.push((offset, g.clone()));
            let decision = g.decision();
            let input = Input::new(&decision)?;
            let index = agents[(seat - 1) as usize]
                .choose(&input.view, &input.moves)
                .context("Greedy returned no action")?;
            let action = input.action(index)?;
            let _undo = decision.play(&action).context("corpus action rejected")?;
            count += 1;
            if g.current_player_id() != seat
                || g.state.settings.turn != turn
                || polyfish::functions::is_game_over(&g.state)
            {
                positions.append(&mut pending);
                if positions.len() >= args.positions {
                    break;
                }
            }
        }
        if positions.len() >= args.positions {
            break;
        }
    }
    Ok(positions)
}

fn select(g: &mut Game, agent: &mut FixedAgent, goal: Option<&MacroGoal>) -> Result<Action> {
    let decision = g.decision();
    let input = Input::new(&decision)?;
    let index = agent
        .choose_with_goal(&input.view, &input.moves, goal)
        .context("policy returned no action")?;
    input.action(index)
}

fn distribution(samples: &mut [u64]) -> serde_json::Value {
    samples.sort_unstable();
    if samples.is_empty() {
        return json!(null);
    }
    let n = samples.len();
    let percentile = |p: usize| samples[((n * p).div_ceil(100)).saturating_sub(1)];
    let mean = samples.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
    json!({"n": n, "mean_ns": mean, "p50_ns": percentile(50), "p95_ns": percentile(95), "p99_ns": percentile(99)})
}

fn agents_for_game() -> [[FixedAgent; 2]; 2] {
    POLICIES.map(|policy| [(); 2].map(|_| policy.agent()))
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.positions == 0 || args.seeds == 0 || args.repeats == 0 || args.max_turns < 1 {
        bail!("positions, seeds, repeats and max-turns must be positive");
    }
    let corpus = corpus(&args)?;
    if corpus.is_empty() {
        bail!("no completed player turns in corpus");
    }
    let mut full: [Vec<u64>; 2] = Default::default();
    let mut policy: [Vec<u64>; 2] = Default::default();
    let mut late: [Vec<u64>; 2] = Default::default();
    let mut cpu = [0u64; 2];
    let mut cpu_available = true;
    let mut agreement = 0;
    let mut turns = BTreeMap::<i32, usize>::new();
    for (_, state) in &corpus {
        *turns.entry(state.turn()).or_default() += 1;
    }
    for repeat in 0..args.repeats {
        let mut previous = corpus[0].0;
        let mut full_agents = agents_for_game();
        let mut policy_agents = agents_for_game();
        for (pos, (game_id, state)) in corpus.iter().enumerate() {
            if previous != *game_id {
                full_agents = agents_for_game();
                policy_agents = agents_for_game();
                previous = *game_id;
            }
            let seat = (state.current_player_id() - 1) as usize;
            let mut observed = state.clone();
            let input = Input::new(&observed.decision())?;
            let mut actions = [None, None];
            for offset in 0..POLICIES.len() {
                let i = (pos + repeat + offset) % POLICIES.len();
                let goal = args
                    .goal
                    .as_ref()
                    .filter(|_| POLICIES[i] == FixedOpponent::Strategist);
                let mut live = state.clone();
                let before_cpu = cpu_ns();
                let start = Instant::now();
                let action = select(&mut live, &mut full_agents[i][seat], goal)?;
                let elapsed = start.elapsed().as_nanos() as u64;
                if let (Some(a), Some(b)) = (before_cpu, cpu_ns()) {
                    cpu[i] += b.saturating_sub(a);
                } else {
                    cpu_available = false;
                }
                full[i].push(elapsed);
                if state.turn() >= 20 {
                    late[i].push(elapsed);
                }
                actions[i] = Some(action);

                let start = Instant::now();
                let index = std::hint::black_box(policy_agents[i][seat].choose_with_goal(
                    &input.view,
                    &input.moves,
                    goal,
                ));
                policy[i].push(start.elapsed().as_nanos() as u64);
                index.context("policy returned no action")?;
            }
            if repeat == 0 && actions[0] == actions[1] {
                agreement += 1;
            }
        }
    }
    let rows: Vec<_> = (0..POLICIES.len())
        .map(|i| {
            json!({
                "policy": POLICIES[i].name(),
                "end_to_end": distribution(&mut full[i]),
                "turn_20_onward": distribution(&mut late[i]),
                "policy_only": distribution(&mut policy[i]),
                "end_to_end_cpu_ns": cpu_available.then_some(cpu[i]),
            })
        })
        .collect();
    let report = json!({
        "goal": args.goal,
        "positions": corpus.len(), "requested_positions": args.positions,
        "seeds": args.seeds, "seed_start": args.seed_start,
        "max_turns": args.max_turns, "repeats": args.repeats,
        "tribes": [args.tribe1, args.tribe2], "turn_coverage": turns, "policies": rows,
        "action_agreement": agreement,
        "notes": concat!("The corpus contains whole turns played by Greedy. Each seat's positions are ",
            "replayed in game order. End-to-end timing includes legal moves, fog filtering and action ",
            "conversion. CPU is summed end-to-end process time."),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[test]
fn history_resets_only_between_corpus_games() {
    let mut args = Args::parse_from(["bench"]);
    args.seeds = 2;
    args.max_turns = 12;
    args.positions = usize::MAX;
    let positions = corpus(&args).unwrap();
    assert_eq!(positions.first().unwrap().0, 0);
    assert_eq!(positions.last().unwrap().0, 1);
    let boundaries = positions
        .windows(2)
        .filter(|pair| pair[0].0 != pair[1].0)
        .count();
    assert_eq!(boundaries, 1);
}
