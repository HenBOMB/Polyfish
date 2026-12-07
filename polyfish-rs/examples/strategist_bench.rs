use anyhow::{Context, Result, bail};
use clap::Parser;
use polyfish::{
    Action, Game,
    ai::{
        heuristic_mcts::GreedyHeuristicAgent,
        strategist::{MacroGoal, Strategist, Variant},
        strategist_input::Input,
    },
    mapgen::{MapGenSettings, generate},
    types::{MapSize, MapType, ModeType},
};
use serde_json::json;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Compare strategist and legacy Greedy on fixed pre-action positions")]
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
    /// Apply the optional goal to the full Strategist row only.
    #[arg(long)]
    goal: Option<MacroGoal>,
    #[arg(long)]
    paired: bool,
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
fn corpus(args: &Args) -> Result<Vec<Game>> {
    let mut positions = Vec::new();
    for offset in 0..args.seeds {
        let seed = args
            .seed_start
            .checked_add(offset as i64)
            .context("seed overflow")?;
        let mut g = game(seed, args)?;
        let mut agent = Strategist::new(Variant::Control);
        let mut pending = Vec::new();
        let mut count = 0;
        while !polyfish::functions::is_game_over(&g.state) && count < 2000 {
            let seat = g.current_player_id();
            let turn = g.state.settings.turn;
            pending.push(g.clone());
            let decision = g.decision();
            let input = Input::new(&decision)?;
            let index = agent
                .choose(&input.view, &input.moves)
                .context("control returned no action")?;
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

fn variant(i: usize) -> Variant {
    match i {
        1 => Variant::Control,
        2 => Variant::Movement,
        _ => Variant::Full,
    }
}

fn select_full(
    g: &mut Game,
    i: usize,
    agents: &mut [Strategist; 3],
    legacy: &GreedyHeuristicAgent,
    goal: Option<&MacroGoal>,
) -> Result<Action> {
    let decision = g.decision();
    if i == 0 {
        let mut view = decision
            .game()
            .clone_for_mcts(decision.game().current_player_id());
        let mv = legacy
            .select_move(&mut view)
            .context("legacy returned no action")?;
        Ok(Action::from_move(mv.as_ref())?)
    } else {
        let input = Input::new(&decision)?;
        let idx = agents[i - 1]
            .choose_with_goal(&input.view, &input.moves, goal)
            .context("policy returned no action")?;
        input.action(idx)
    }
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

#[cfg(frozen_strategist)]
fn paired(args: &Args, corpus: &[Game]) -> Result<()> {
    use polyfish::ai::incumbent as old;
    let mut cpu = [0u64; 2];
    let mut times: [Vec<u64>; 2] = Default::default();
    let mut late: [Vec<u64>; 2] = Default::default();
    for repeat in 0..=args.repeats {
        let mut previous = None;
        let mut incumbent = [(); 2].map(|_| old::Strategist::new(old::Variant::Full));
        let mut candidate = [(); 2].map(|_| Strategist::new(Variant::Full));
        for (p, state) in corpus.iter().enumerate() {
            let seed = state.state.settings.seed;
            if previous != Some(seed) {
                incumbent = [(); 2].map(|_| old::Strategist::new(old::Variant::Full));
                candidate = [(); 2].map(|_| Strategist::new(Variant::Full));
                previous = Some(seed);
            }
            let seat = (state.current_player_id() - 1) as usize;
            for offset in 0..2 {
                let i = (p + repeat + offset) % 2;
                let mut g = state.clone();
                let before = cpu_ns().context("CPU clock unavailable")?;
                let start = Instant::now();
                {
                    let decision = g.decision();
                    let input = Input::new(&decision)?;
                    let index = if i == 0 {
                        incumbent[seat].choose(&input.view, &input.moves)
                    } else {
                        candidate[seat].choose(&input.view, &input.moves)
                    }
                    .context("empty action")?;
                    std::hint::black_box(input.action(index)?);
                }
                let ns = start.elapsed().as_nanos() as u64;
                let delta = cpu_ns().unwrap().saturating_sub(before);
                if repeat != 0 {
                    cpu[i] += delta;
                    times[i].push(ns);
                    if state.turn() >= 20 {
                        late[i].push(ns);
                    }
                }
            }
        }
    }
    println!(
        "{}",
        json!({"positions":corpus.len(),"repeats":args.repeats,"cpu_ns":cpu,
        "ratio":cpu[1] as f64/cpu[0] as f64,"wall":times.each_mut().map(|a|distribution(a)),
        "late":late.each_mut().map(|a|distribution(a))})
    );
    Ok(())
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
    if args.paired {
        if args.goal.is_some() {
            bail!("paired timing uses autonomous play");
        }
        #[cfg(frozen_strategist)]
        return paired(&args, &corpus);
        #[cfg(not(frozen_strategist))]
        bail!("paired timing requires strategist-study and the incumbent commit");
    }
    let mut agents = [
        Strategist::new(variant(1)),
        Strategist::new(variant(2)),
        Strategist::new(variant(3)),
    ];
    let mut other = [
        Strategist::new(variant(1)),
        Strategist::new(variant(2)),
        Strategist::new(variant(3)),
    ];
    let mut previous = None;
    let legacy = GreedyHeuristicAgent::new();
    let mut full: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut policy: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut late: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut cpu: [u64; 4] = [0; 4];
    let mut cpu_available = true;
    let mut agreement = [0usize; 4];
    let mut unavailable = [0usize; 4];
    let mut turns = std::collections::BTreeMap::<i32, usize>::new();
    for (pos, state) in corpus.iter().enumerate() {
        if previous != Some(state.state.settings.seed) {
            for set in [&mut agents, &mut other] {
                set[2] = Strategist::new(Variant::Full);
            }
            previous = Some(state.state.settings.seed);
        }
        let agents = if state.current_player_id() == 1 {
            &mut agents
        } else {
            &mut other
        };
        *turns.entry(state.state.settings.turn).or_default() += 1;
        let mut live = state.clone();
        let decision = live.decision();
        let input = Input::new(&decision)?;
        let control = agents[0]
            .choose(&input.view, &input.moves)
            .context("control")?;
        let control = input.action(control)?;
        for repeat in 0..args.repeats {
            for shift in 0..4 {
                let i = (shift + pos + repeat) % 4;
                let goal = args.goal.as_ref().filter(|_| i == 3);
                let mut fixed = state.clone();
                let before_cpu = cpu_ns();
                let start = Instant::now();
                let action = select_full(&mut fixed, i, agents, &legacy, goal)?;
                full[i].push(start.elapsed().as_nanos() as u64);
                if let (Some(a), Some(b)) = (before_cpu, cpu_ns()) {
                    cpu[i] += b.saturating_sub(a);
                } else {
                    cpu_available = false;
                }
                if state.state.settings.turn >= 20 {
                    late[i].push(*full[i].last().unwrap());
                }
                if repeat == 0 {
                    if action == control {
                        agreement[i] += 1;
                    }
                    let mut found = false;
                    for j in 0..input.moves.len() {
                        if input.action(j)? == action {
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        unavailable[i] += 1;
                    }
                }
                let mut legacy_view = if i == 0 {
                    Some(state.clone_for_mcts(state.current_player_id()))
                } else {
                    None
                };
                let start = Instant::now();
                if let Some(view) = &mut legacy_view {
                    std::hint::black_box(legacy.select_move(view));
                } else {
                    std::hint::black_box(agents[i - 1].choose_with_goal(
                        &input.view,
                        &input.moves,
                        goal,
                    ));
                }
                policy[i].push(start.elapsed().as_nanos() as u64);
            }
        }
    }
    let names = ["legacy_greedy", "control", "movement", "full"];
    let rows: Vec<_> = (0..4)
        .map(|i| {
            json!({
                "policy": names[i],
                "end_to_end": distribution(&mut full[i]),
                "turn_20_onward": distribution(&mut late[i]),
                "policy_only": distribution(&mut policy[i]),
                "end_to_end_cpu_ns": cpu_available.then_some(cpu[i]),
                "matches_control": agreement[i],
                "unavailable_on_filtered_input": unavailable[i],
            })
        })
        .collect();
    let report = json!({
        "goal": args.goal,
        "positions": corpus.len(), "requested_positions": args.positions,
        "seeds": args.seeds, "seed_start": args.seed_start,
        "max_turns": args.max_turns, "repeats": args.repeats,
        "tribes": [args.tribe1, args.tribe2], "turn_coverage": turns, "policies": rows,
        "notes": concat!("Full timing includes live movegen and fog view. ",
            "Only legacy policy-only includes movegen. CPU is summed full-decision ",
            "process-clock duration excluding corpus creation and serialization."),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
