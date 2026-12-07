#[path = "strategist_study/knight_stats.rs"]
mod knight_stats;
use anyhow::{Context, Result, bail};
use clap::Parser;
use polyfish::{
    ai::{
        strategist::{Strategist, Variant},
        strategist_input::Input,
    },
    game::Game,
    mapgen::{MapGenSettings, generate},
    types::{MapSize, MapType, ModeType, TribeType},
};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

#[derive(Parser)]
#[command(about = "Paired, fog-safe model-free strategist study")]
struct Args {
    #[arg(long, value_enum, default_value = "control")]
    variant1: Variant,
    #[arg(long, value_enum, default_value = "movement")]
    variant2: Variant,
    #[arg(long, default_value_t = 101)]
    seed_start: i64,
    #[arg(long, default_value_t = 32)]
    seeds: usize,
    #[arg(long, default_value = "imperius")]
    tribe1: String,
    #[arg(long, default_value = "bardur")]
    tribe2: String,
    #[arg(long, default_value_t = 30)]
    max_turns: i32,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    symmetric: bool,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    incumbent: bool,
    #[arg(long, default_value_t=6, value_parser=clap::value_parser!(u8).range(1..=6))]
    stage: u8,
    #[arg(long)]
    trace: bool,
    #[arg(long)]
    forecast: bool,
}

fn snapshot(game: &Game, swap: bool) -> Value {
    let seats = if swap { [2, 1] } else { [1, 2] };
    let players: Vec<Value> = seats
        .into_iter()
        .map(|pid| match game.state.tribes.get(&pid) {
            Some(t) => json!({
                "seat": pid, "score": t.score,
                "spt": polyfish::functions::get_tribe_spt(&game.state, t),
                "cities": t.cities.len(), "units": t.units.len(),
                "upgrades_held": t.cities.iter().map(|city| (city.level - 1).max(0)).sum::<i32>(),
                "alive": t.killed_turn <= 0 && t.resigned_turn <= 0,
            }),
            None => json!({"seat": pid, "missing": true}),
        })
        .collect();
    json!({"turn": game.state.settings.turn, "players": players})
}

// Record only what the acting player could see, before the action was committed.
fn matchup(view: &Game, action: &polyfish::Action) -> Option<Value> {
    use polyfish::{Action, UnitType};
    let player = view.current_player_id();
    let turn = view.state.settings.turn;
    let (name, city) = match action {
        Action::Summon { target, unit } => (format!("{unit:?}"), Some(*target)),
        Action::Research { technology } => (format!("{technology:?}"), None),
        Action::Build { structure, .. } => return Some(json!([turn, format!("{structure:?}")])),
        Action::EndTurn => return Some(json!([turn, "EndTurn"])),
        _ => return None,
    };
    let size = view.map_size();
    let mut foes = 0;
    let mut riders = 0;
    let mut near = 0;
    let mut local_riders = 0;
    let mut close_riders = 0;
    for tribe in view.state.tribes.values().filter(|t| t.id != player) {
        for enemy in &tribe.units {
            let rider = enemy.unit_type == UnitType::Rider;
            foes += 1;
            riders += i32::from(rider);
            if let Some(source) = city {
                let idx = enemy.coords.idx;
                let distance = (source % size - idx % size)
                    .abs()
                    .max((source / size - idx / size).abs());
                if distance <= 4 {
                    near += 1;
                    local_riders += i32::from(rider);
                    close_riders += i32::from(rider && distance <= 3);
                }
            }
        }
    }
    Some(json!([
        turn,
        name,
        foes,
        riders,
        near,
        local_riders,
        close_riders,
        city
    ]))
}

fn play(seed: i64, swap: bool, tribes: [TribeType; 2], args: &Args) -> Value {
    let mut game = Game::new();
    game.state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes: tribes.to_vec(),
        seed,
        symmetric: args.symmetric,
        ..Default::default()
    });
    game.state.settings.mode = ModeType::Domination;
    game.state.settings.max_turns = args.max_turns;
    game.post_load();
    let mut agents = [
        Strategist::new(args.variant1),
        Strategist::new(args.variant2),
    ];
    #[cfg(feature = "strategist-study")]
    {
        agents[0] = Strategist::new(args.variant1).with_study_stage(args.stage);
    }
    #[cfg(frozen_strategist)]
    let mut frozen =
        polyfish::ai::incumbent::Strategist::new(polyfish::ai::incumbent::Variant::Full);
    let mut knights = knight_stats::KnightStats::new(&game);
    let mut trace = Vec::<Value>::new();
    let mut observations = Vec::<Value>::new();
    let mut actions = 0usize;
    let mut matchups: [Vec<Value>; 2] = Default::default();
    let mut ns = [0u128; 2];
    let mut counts = [0usize; 2];
    let mut first_village = [None; 2];
    let mut first_reward = [None; 2];
    let mut recruits = [0usize; 2];
    let mut rewards = [0usize; 2];
    let mut mix = [
        std::collections::BTreeMap::new(),
        std::collections::BTreeMap::new(),
    ];
    let mut purchases: [std::collections::BTreeMap<String, i32>; 2] = Default::default();
    let mut giants: [Vec<i32>; 2] = Default::default();
    let mut super_rewards = [0; 2];
    let mut snap = None;
    let mut failure = None;
    let game_start = Instant::now();
    while !polyfish::functions::is_game_over(&game.state) && actions < 2000 {
        if snap.is_none() && game.state.settings.turn >= 10 && game.current_player_id() == 1 {
            snap = Some(snapshot(&game, swap));
        }
        let seat = game.current_player_id();
        let config = if (seat == 1) != swap { 0 } else { 1 };
        let start = Instant::now();
        let decision = game.decision();
        let attempt = (|| -> Result<_> {
            let input = Input::new(&decision).context("input")?;
            let index = if args.incumbent && config == 1 {
                #[cfg(frozen_strategist)]
                {
                    frozen.choose(&input.view, &input.moves)
                }
                #[cfg(not(frozen_strategist))]
                {
                    None
                }
            } else {
                agents[config].choose(&input.view, &input.moves)
            }
            .context("policy returned no move")?;
            let action = input.action(index).context("selected action identity")?;
            if args.forecast && config == 0 {
                use polyfish::UnitType::*;
                let v = &input.view;
                let mut counts = [0u16; 4];
                let mut local = std::collections::BTreeMap::new();
                for city in &v.state.tribes[&seat].cities {
                    local.insert(city.idx, 0u16);
                }
                for enemy in v
                    .state
                    .tribes
                    .values()
                    .filter(|t| t.id != seat)
                    .flat_map(|t| &t.units)
                {
                    counts[match enemy.unit_type {
                        Rider | Knight => 0,
                        Archer | Catapult => 1,
                        Warrior | Swordsman | Defender => 2,
                        _ => 3,
                    }] += 1;
                    for (city, n) in &mut local {
                        let idx = enemy.coords.idx;
                        let w = v.map_size();
                        if (*city % w - idx % w).abs().max((*city / w - idx / w).abs()) <= 4 {
                            *n += 1;
                        }
                    }
                }
                observations.push(json!([v.turn(), counts, local]));
            }
            if args.trace {
                let mut row =
                    json!({"seat":seat,"turn":input.view.turn(),"action":format!("{action:?}")});
                #[cfg(feature = "strategist-study")]
                if config == 0 {
                    row["reason"] = agents[0].diagnostics(&input.view, &input.moves);
                }
                trace.push(row);
            }
            let record = matchup(&input.view, &action);
            #[cfg(feature = "strategist-study")]
            let prediction = Strategist::projected_kills(&input.view, input.moves[index].as_ref());
            #[cfg(not(feature = "strategist-study"))]
            let prediction = None;
            let pending = knights.before(decision.game(), &action, prediction);
            Ok((action, record, pending))
        })();
        match attempt {
            Ok((action, record, pending)) => {
                let state = &decision.game().state;
                let turn = state.settings.turn;
                let village = matches!(&action, polyfish::Action::Capture { source, .. }
                    if state.tiles.get(source).is_some_and(|tile| tile.owner == 0)
                    && polyfish::functions::get_structure_at(state, *source)
                        .is_some_and(|s| s.structure_type == polyfish::StructureType::Village));
                if let Err(e) = decision.play(&action) {
                    failure = Some(format!("commit: {e}"));
                } else {
                    knights.after(pending, &game);
                    if let Some(record) = record {
                        matchups[config].push(record);
                    }
                    if village {
                        first_village[config].get_or_insert(turn);
                    }
                    match action {
                        polyfish::Action::Summon { unit, .. } => {
                            recruits[config] += 1;
                            *mix[config].entry(format!("{unit:?}")).or_insert(0usize) += 1;
                        }
                        polyfish::Action::Research { technology } => {
                            purchases[config].insert(format!("{technology:?}"), turn);
                        }
                        polyfish::Action::Reward { target, reward, .. } => {
                            if reward == polyfish::CityRewardType::SuperUnit {
                                super_rewards[config] += 1;
                                // A reward can commit even if the attempted spawn failed.
                                if game.state.tribes[&seat].units.last().is_some_and(|unit| {
                                    unit.coords.idx == target
                                        && unit.unit_type == polyfish::UnitType::Giant
                                }) {
                                    giants[config].push(turn);
                                }
                            }
                            first_reward[config].get_or_insert(turn);
                            rewards[config] += 1;
                        }
                        _ => {}
                    }
                }
            }
            Err(e) => {
                failure = Some(format!("{e:#}"));
            }
        }
        ns[config] += start.elapsed().as_nanos();
        counts[config] += 1;
        if failure.is_some() {
            break;
        }
        actions += 1;
    }
    let finished = polyfish::functions::is_game_over(&game.state);
    let stop = !finished && failure.is_none() && actions >= 2000;
    let scores = [1, 2].map(|p| game.state.tribes.get(&p).map_or(0, |t| t.score));
    let alive = [1, 2].map(|p| {
        game.state
            .tribes
            .get(&p)
            .is_some_and(|t| t.killed_turn <= 0 && t.resigned_turn <= 0)
    });
    let decisive = alive[0] != alive[1];
    let winner_seat = if decisive {
        if alive[0] { 1 } else { 2 }
    } else if scores[0] > scores[1] {
        1
    } else if scores[1] > scores[0] {
        2
    } else {
        0
    };
    let winner_config = if !finished || failure.is_some() || winner_seat == 0 {
        None
    } else if swap {
        Some(3 - winner_seat)
    } else {
        Some(winner_seat)
    };
    let censored = snap.is_none();
    let status = if failure.is_some() {
        "failure"
    } else if stop {
        "action_limit"
    } else if finished {
        "complete"
    } else {
        "incomplete"
    };
    json!({
        "seed": seed, "swap": swap,
        "variant1": format!("{:?}", args.variant1).to_lowercase(),
        "variant2": if args.incumbent {"incumbent".to_string()} else {format!("{:?}", args.variant2).to_lowercase()},
        "knights":knights.finish(), "stage":args.stage, "trace":trace, "observations":observations,
        "tribe_seats": [&args.tribe1, &args.tribe2], "symmetric": args.symmetric,
        "max_turns": args.max_turns, "status": status, "failure": failure,
        "failure_turn": (!finished).then_some(game.state.settings.turn),
        "winner_config": winner_config, "draw": finished && winner_seat == 0,
        "decisive": finished && decisive, "seat_scores": scores,
        "turn": game.state.settings.turn, "actions": actions,
        "snapshot_turn_10": snap, "snapshot_censored": censored,
        "first_village": first_village, "first_reward": first_reward,
        "matchups": matchups,
        "recruits": recruits, "recruit_mix": mix, "city_rewards": rewards,
        "tech_turns": purchases, "giant_turns": giants, "super_rewards": super_rewards,
        "end_to_end_ns": ns.map(|n| n as u64), "decisions": counts,
        "game_elapsed_ns": game_start.elapsed().as_nanos() as u64,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.max_turns < 1 || args.seeds == 0 {
        bail!("--max-turns and --seeds must be positive");
    }
    if args.incumbent && !cfg!(frozen_strategist) {
        bail!("build with --features strategist-study and fetch bd80f1a8");
    }
    if args.stage != 6 && !cfg!(feature = "strategist-study") {
        bail!("stages require --features strategist-study");
    }
    let tribes = [
        polyfish::research::research_tribe(&args.tribe1).context("unsupported tribe1")?,
        polyfish::research::research_tribe(&args.tribe2).context("unsupported tribe2")?,
    ];
    let mut out = BufWriter::new(
        File::create(&args.output).with_context(|| format!("create {}", args.output.display()))?,
    );
    let mut failed = 0;
    for i in 0..args.seeds {
        let seed = args
            .seed_start
            .checked_add(i as i64)
            .context("seed overflow")?;
        for swap in [false, true] {
            let result = play(seed, swap, tribes, &args);
            if result["status"] != "complete" {
                failed += 1;
            }
            serde_json::to_writer(&mut out, &result)?;
            writeln!(out)?;
            out.flush()?;
        }
    }
    eprintln!(
        "Wrote {} games, {} incomplete or failed, to {}",
        args.seeds * 2,
        failed,
        args.output.display()
    );
    if failed > 0 {
        bail!("study contains incomplete or failed games");
    }
    Ok(())
}
