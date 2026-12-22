//! One exact, non-overlapping cover of each real teacher turn.
use super::*;
use std::cmp::Reverse;
use std::path::PathBuf;

#[path = "actor_chunks.rs"]
mod actor_chunks;
pub(in super::super) use actor_chunks::ActorShard;

#[derive(Deserialize)]
struct Split {
    train: Vec<i64>,
    validation: Vec<i64>,
    test: Vec<i64>,
}

impl Split {
    fn check(&self, entries: &[SeedEntry]) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        for seed in self.train.iter().chain(&self.validation).chain(&self.test) {
            if !seen.insert(*seed) {
                return Err(format!("duplicate or overlapping split seed {seed}"));
            }
        }
        for entry in entries {
            if !self.train.contains(&entry.seed) {
                return Err(format!("seed {} is outside the training split", entry.seed));
            }
        }
        Ok(())
    }
}

#[derive(Default, Serialize)]
struct Counts {
    turns: usize,
    passes: usize,
    pass_only: usize,
    actions: usize,
    decisions: usize,
    lengths: BTreeMap<usize, usize>,
    stops: BTreeMap<&'static str, usize>,
    goals: BTreeMap<&'static str, usize>,
    #[serde(skip_serializing_if = "is_zero")]
    corrections: usize,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn linked(left: Code, right: Code) -> bool {
    // Keep move/attack/retreat chains and repeated attacks on one tile together.
    matches!(left[0], STEP | ATTACK)
        && (left[2] == right[1]
            || (left[0] == ATTACK && left[1] == right[1])
            || (left[0] == ATTACK && right[0] == ATTACK && left[2] == right[2]))
}

// Minimize chunk count, then broken tactical links, then prefer full-length chunks.
fn chunk_ends(actions: &[Code]) -> Vec<usize> {
    let mut best = vec![(0, 0, Reverse(0), Reverse(0)); actions.len() + 1];
    for start in (0..actions.len()).rev() {
        for end in start + 1..=(start + DEPTH).min(actions.len()) {
            if end > start + 1 && !tactical(actions[end - 1]) {
                break;
            }
            let (chunks, cuts, Reverse(full), _) = best[end];
            let cut = end < actions.len() && linked(actions[end - 1], actions[end]);
            let candidate = (
                chunks + 1,
                cuts + usize::from(cut),
                Reverse(full + usize::from(end - start == DEPTH)),
                Reverse(end),
            );
            if end == start + 1 || candidate < best[start] {
                best[start] = candidate;
            }
        }
    }
    let mut ends = Vec::new();
    let mut start = 0;
    while start < actions.len() {
        let Reverse(next) = best[start].3;
        start = next;
        ends.push(start);
    }
    ends
}

fn label(
    goals: &[Goal],
    before: &Sample,
    after: &Sample,
    pre_pass: &Sample,
) -> (usize, &'static str) {
    let mut chosen = first_goal(goals);
    let mut reason = "fallback";
    let mut score = (0, 0);
    for (i, goal) in goals.iter().enumerate() {
        let (start, end, last) = (before.progress[i], after.progress[i], pre_pass.progress[i]);
        // Defend requires a friendly unit on the owned city, as in the actor audit.
        let target = if goal.kind == 1 { 2 } else { 0 };
        let (rank, why) = if start < target && end == target {
            (5, "chunk_completed")
        } else if end > start {
            (4, "chunk_advanced")
        } else if end == start && start < target && last == target {
            (3, "turn_completed")
        } else if end == start && last > start {
            (2, "turn_advanced")
        } else if start == target && end == target && last == target {
            (1, "maintained")
        } else {
            continue;
        };
        let key = (rank, end - start);
        if key > score {
            (chosen, reason, score) = (i, why, key);
        }
    }
    (chosen, reason)
}

struct Sample {
    frame: Frame,
    legal: Vec<Code>,
    progress: Vec<i32>,
}

#[derive(Serialize)]
pub(in super::super) struct ActionCorrection {
    pub(in super::super) slot: usize,
    pub(in super::super) preferred: Code,
    pub(in super::super) committed: Code,
}

struct Dispatch {
    end: usize,
    goal: usize,
    corrections: Vec<ActionCorrection>,
}

#[derive(Default)]
pub(in super::super) struct ChunkTurn {
    turn: i32,
    seat: i32,
    goals: Vec<Goal>,
    samples: Vec<Sample>,
    actions: Vec<Code>,
    passed: bool,
    dispatches: Vec<Dispatch>,
}

impl ChunkTurn {
    fn snapshot(&mut self, game: &Game, frame: Frame, legal: Vec<Code>) {
        let progress = self
            .goals
            .iter()
            .map(|goal| actor_search_probe::progress(game, self.seat, goal))
            .collect();
        self.samples.push(Sample {
            frame,
            legal,
            progress,
        });
    }

    fn record(&mut self, code: Code) {
        if code[0] == END_TURN {
            self.passed = true;
        } else {
            self.actions.push(code);
        }
    }

    fn write(
        &self,
        seed: i64,
        counts: &mut Counts,
        write: impl Fn(Value) -> Result<(), String>,
    ) -> Result<(), String> {
        let (turn, seat, passed) = (self.turn, self.seat, self.passed);
        let (goals, samples, actions) = (&self.goals, &self.samples, &self.actions);
        if samples.len() != actions.len() + 1 || goals.is_empty() {
            return Err(format!(
                "incomplete turn {turn} seat {seat} for seed {seed}"
            ));
        }
        let pre_pass = &samples[actions.len()];
        counts.turns += 1;
        counts.passes += usize::from(passed);
        counts.pass_only += usize::from(passed && actions.is_empty());
        counts.actions += actions.len();
        let boundaries = if self.dispatches.is_empty() {
            chunk_ends(actions)
                .into_iter()
                .map(|end| (end, None))
                .collect::<Vec<_>>()
        } else {
            if self.dispatches.last().unwrap().end != actions.len() {
                return Err("ranked dispatches did not cover the committed actions".into());
            }
            self.dispatches
                .iter()
                .map(|dispatch| (dispatch.end, Some(dispatch)))
                .collect()
        };
        let mut start = 0;
        for (end, dispatch) in boundaries {
            let stop = if end == actions.len() {
                if passed {
                    "before_end_turn"
                } else {
                    "terminal"
                }
            } else if dispatch.is_some() {
                "dispatch_boundary"
            } else if !tactical(actions[end]) {
                "next_root_only"
            } else if end - start == DEPTH {
                "depth"
            } else {
                "tactical_boundary"
            };
            let (chosen, reason) = dispatch.map_or_else(
                || label(goals, &samples[start], &samples[end], pre_pass),
                |dispatch| (dispatch.goal, "requested"),
            );
            let goal = &goals[chosen];
            let before = &samples[start].frame;
            let states: Vec<_> = samples[start..=end]
                .iter()
                .enumerate()
                .map(|(i, sample)| {
                    saved_node(
                        &sample.legal,
                        sample.progress[chosen],
                        &sample.frame,
                        (i > 0).then_some(before),
                    )
                })
                .collect();
            let path = PathRecord {
                source: Source::Strategist,
                moves: actions[start..end].to_vec(),
                states: (0..=end - start).collect(),
                stop,
            };
            let mut row = json!({
                "schema": SCHEMA, "type": "decision", "seed": seed, "turn": turn,
                "seat": seat, "branch": chosen, "ply": start, "goal": goal, "hindsight": reason,
                "pre_end": actions.len(), "pre_end_progress": pre_pass.progress[chosen],
                "length": end - start, "before": before, "states": states, "paths": [path],
            });
            if let Some(dispatch) = dispatch.filter(|dispatch| !dispatch.corrections.is_empty()) {
                row["corrections"] = json!(dispatch.corrections);
                counts.corrections += dispatch.corrections.len();
            }
            write(row)?;
            counts.decisions += 1;
            *counts.lengths.entry(end - start).or_default() += 1;
            *counts.stops.entry(stop).or_default() += 1;
            *counts.goals.entry(reason).or_default() += 1;
            start = end;
        }
        write(json!({
            "schema": SCHEMA, "type": "turn_boundary", "seed": seed, "turn": turn,
            "seat": seat, "pre_end": actions.len(), "end_turn": passed,
            "forced_pass": passed && actions.len() + 1 == MAX_PLIES,
        }))?;
        Ok(())
    }
}

fn counts_row(seed: i64, counts: &Counts) -> Value {
    let mut row = json!(counts);
    row["schema"] = json!(SCHEMA);
    row["type"] = json!("counts");
    row["seed"] = json!(seed);
    row["sources"] = json!({"strategist": counts.decisions});
    row
}

fn collect(entry: SeedEntry, max_turns: i32, sink: &TrajectorySink) -> Result<Counts, String> {
    let mut game = seed_game(entry, max_turns);
    let mut bots = std::array::from_fn(|_| Strategist::new());
    let mut events = TerminalEvents::default();
    let mut encoder = Encoder::new(false);
    let mut counts = Counts::default();
    for _ in 0..80 {
        if is_game_over(&game.state) {
            break;
        }
        let (turn, seat) = (game.turn(), game.current_player_id());
        let goals = catalog(&polyfish::research::observation(&game, seat).state, seat);
        let mut tree = vec![Board::new(game.clone(), seat, None)];
        let mut trace = ChunkTurn {
            turn,
            seat,
            goals,
            ..ChunkTurn::default()
        };
        fork_panel::fixed_turn_observed(
            &mut game,
            &mut events,
            FixedPolicy::Strategist,
            &mut bots,
            |live, view, moves, ply, picked| {
                let board = &tree[ply];
                let observed = encoder.observed_frame(live, &view.state, seat, false)?;
                let command =
                    Action::from_move(moves[picked].as_ref()).map_err(|e| e.to_string())?;
                if !moves
                    .iter()
                    .map(|m| move_code(m.as_ref(), 11))
                    .eq(board.codes.iter().copied())
                    || archived_index(board, &command) != Some(picked)
                    || encoder.frame(&board.game, seat, false)? != observed
                {
                    return Err(format!(
                        "replay mismatch at turn {turn} seat {seat} ply {ply}"
                    ));
                }
                trace.snapshot(live, observed, board.codes.clone());
                let code = board.codes[picked];
                trace.record(code);
                if !trace.passed {
                    follow(&mut tree, ply, picked, seat, None)?;
                }
                Ok(())
            },
        )?;
        let pre_pass = &tree.last().unwrap().game;
        if !trace.passed {
            let end = encoder.frame(&game, seat, false)?;
            if !is_game_over(&game.state) || encoder.frame(pre_pass, seat, false)? != end {
                return Err(format!(
                    "unexpected turn boundary at turn {turn} seat {seat}"
                ));
            }
            trace.snapshot(&game, end, Vec::new());
        }
        trace.write(entry.seed, &mut counts, |row| sink.write(&row))?;
    }
    if !is_game_over(&game.state) {
        return Err("Strategist chunk game exceeded the turn guard".into());
    }
    sink.write(&counts_row(entry.seed, &counts))?;
    Ok(counts)
}

fn training_split(split: &Path, entries: &[SeedEntry]) -> Result<Split, String> {
    let file = fs::File::open(split).map_err(|e| format!("{}: {e}", split.display()))?;
    let split: Split = serde_json::from_reader(file).map_err(|e| e.to_string())?;
    split.check(entries)?;
    Ok(split)
}

pub(super) fn run(args: &Args, split: &Path) -> Result<(), String> {
    let entries = seeds(args)?;
    let split = training_split(split, &entries)?;
    let output = graph_output(args)?;
    let started = Instant::now();
    let rows = pool(args)?.install(|| {
        entries
            .par_iter()
            .map(|&entry| {
                let mut counts = Counts::default();
                file_game(output, entry.seed, |sink| {
                    counts = collect(entry, args.max_turns, sink)?;
                    Ok(())
                })
                .map_err(|e| format!("seed {}: {e}", entry.seed))?;
                Ok::<_, String>((entry.seed, counts))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()
    })?;
    println!(
        "{}",
        json!({
            "maps": rows.len(), "validation_excluded": split.validation.len(),
            "test_excluded": split.test.len(), "seconds": started.elapsed().as_secs_f64(),
            "shards": rows,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_cover_keeps_links_and_starts_a_new_root_for_economy() {
        let step = [STEP, 5, 6, 192];
        let hit = [ATTACK, 6, 7, 192];
        let retreat = [STEP, 6, 17, 192];
        let other = [STEP, 30, 31, 192];
        let economy = [0, 121, 121, 2];
        assert!(linked(step, hit));
        assert!(linked(hit, retreat));
        assert!(linked(hit, [ATTACK, 8, 7, 192]));
        assert!(chunk_ends(&[]).is_empty());
        assert_eq!(chunk_ends(&[other; 11]), [5, 10, 11]);
        let mut actions = vec![other; 4];
        actions.extend([step, hit, retreat, economy, economy, step]);
        let ends = chunk_ends(&actions);
        assert_eq!(ends, [2, 7, 8, 10]);
        let mut start = 0;
        for end in ends {
            assert!((1..=DEPTH).contains(&(end - start)));
            assert!(actions[start + 1..end].iter().copied().all(tactical));
            start = end;
        }
        assert_eq!(start, actions.len());
    }

    #[test]
    fn accepts_only_disjoint_training_maps() {
        let mut split = Split {
            train: vec![1],
            validation: vec![2],
            test: vec![3],
        };
        let entry = |seed| SeedEntry { seed, tribes: None };
        assert!(split.check(&[entry(1)]).is_ok());
        for seed in [2, 3, 4] {
            assert!(split.check(&[entry(seed)]).is_err());
        }
        split.test.push(1);
        assert!(split.check(&[entry(1)]).is_err());
    }

    #[test]
    fn exact_turn_cover_stops_before_pass_and_keeps_real_prefixes() {
        let file =
            std::env::temp_dir().join(format!("polyfish-chunks-{}.jsonl", std::process::id()));
        let sink = TrajectorySink::create(file.to_str().unwrap()).unwrap();
        let counts = collect(
            SeedEntry {
                seed: 900001,
                tribes: None,
            },
            3,
            &sink,
        )
        .unwrap();
        sink.finish().unwrap();
        let text = fs::read_to_string(&file).unwrap();
        fs::remove_file(file).unwrap();
        let mut ply = 0;
        let mut decisions = 0;
        let mut passes = 0;
        for line in text.lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            match row["type"].as_str().unwrap() {
                "turn_boundary" => {
                    assert_eq!(row["pre_end"], ply);
                    passes += usize::from(row["end_turn"].as_bool().unwrap());
                    ply = 0;
                }
                "decision" => {
                    assert_eq!(row["ply"], ply);
                    assert!(row["before"].get("enemy").is_none());
                    assert_eq!(row["paths"].as_array().unwrap().len(), 1);
                    let path = &row["paths"][0];
                    assert_eq!(path["source"], "strategist");
                    let codes: Vec<Code> = serde_json::from_value(path["moves"].clone()).unwrap();
                    assert!((1..=DEPTH).contains(&codes.len()));
                    assert!(codes[1..].iter().copied().all(tactical));
                    for (i, code) in codes.iter().enumerate() {
                        assert_ne!(code[0], END_TURN);
                        assert!(
                            row["states"][i]["legal"]
                                .as_array()
                                .unwrap()
                                .contains(&json!(code))
                        );
                    }
                    if path["stop"] == "before_end_turn" {
                        let last = &row["states"][codes.len()];
                        assert_eq!(last["progress"], row["pre_end_progress"]);
                        assert!(
                            last["legal"]
                                .as_array()
                                .unwrap()
                                .contains(&json!([END_TURN, 121, 121, 192]))
                        );
                    }
                    ply += codes.len();
                    decisions += 1;
                }
                "counts" => assert_eq!(row["decisions"], decisions),
                _ => panic!("unexpected record"),
            }
        }
        assert!(decisions > 0 && passes > 0);
        assert_eq!(passes, counts.passes);
        assert_eq!(decisions, counts.decisions);
        assert_eq!(ply, 0);
    }
}
