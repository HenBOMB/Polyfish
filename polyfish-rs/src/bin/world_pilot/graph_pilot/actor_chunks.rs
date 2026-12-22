//! Paired native A1 arena games share one training shard for each seed.
use super::*;

impl ChunkTurn {
    pub(in super::super::super) fn close_dispatch(
        &mut self,
        start: usize,
        goal: &Goal,
        corrections: Vec<ActionCorrection>,
    ) -> Result<(), String> {
        let end = self.actions.len();
        if self.dispatches.last().map_or(0, |row| row.end) != start
            || !(1..=DEPTH).contains(&(end.saturating_sub(start)))
            || self.actions[start + 1..end]
                .iter()
                .any(|&code| !tactical(code))
            || corrections.iter().any(|correction| {
                correction.slot == 0
                    || correction.slot >= end - start
                    || self.actions[start + correction.slot] != correction.committed
                    || self.samples[start + correction.slot]
                        .legal
                        .contains(&correction.preferred)
            })
        {
            return Err("ranked dispatch correction does not match the committed prefix".into());
        }
        let goal = self
            .goals
            .iter()
            .position(|candidate| candidate == goal)
            .ok_or("ranked dispatch goal missing from the actor catalog")?;
        self.dispatches.push(Dispatch {
            end,
            goal,
            corrections,
        });
        Ok(())
    }

    pub(in super::super::super) fn observe(
        &mut self,
        game: &Game,
        view: &Game,
        moves: &[Box<dyn Move>],
        goals: &[Goal],
        ply: usize,
    ) -> Result<(), String> {
        if self.samples.is_empty() {
            self.turn = game.turn();
            self.seat = game.current_player_id();
            self.goals = goals.to_vec();
        }
        if self.turn != game.turn()
            || self.seat != game.current_player_id()
            || self.samples.len() != ply
        {
            return Err("discontinuous actor turn".into());
        }
        let frame = Encoder::default().observed_frame(game, &view.state, self.seat, false)?;
        let legal = moves.iter().map(|mv| move_code(mv.as_ref(), 11)).collect();
        self.snapshot(game, frame, legal);
        Ok(())
    }

    pub(in super::super::super) fn committed(
        &mut self,
        game: &Game,
        code: Code,
    ) -> Result<(), String> {
        self.record(code);
        if !self.passed && is_game_over(&game.state) {
            self.snapshot(
                game,
                Encoder::default().frame(game, self.seat, false)?,
                Vec::new(),
            );
        } else if !self.passed && game.current_player_id() != self.seat {
            return Err("actor handed off a live turn without EndTurn".into());
        }
        Ok(())
    }
}

pub(in super::super::super) struct ActorShard {
    seed: i64,
    last_turn: [Option<i32>; 2],
    counts: Counts,
    sink: TrajectorySink,
    staging: PathBuf,
    path: PathBuf,
    finished: bool,
    teacher: &'static str,
}

impl ActorShard {
    pub(in super::super::super) fn open(
        args: &Args,
        split: &Path,
        entries: &[SeedEntry],
    ) -> Result<Vec<Self>, String> {
        training_split(split, entries)?;
        let ranked = crate::ranked_followup_width()?.is_some();
        let a1_draft = std::env::var("POLYFISH_PILOT_A1_DRAFT").as_deref() == Ok("1");
        if std::env::var_os("POLYFISH_LATENT_PROPOSAL").is_none()
            || (!ranked
                && [
                    "POLYFISH_LATENT_SEQUENCE_GENERATOR",
                    "POLYFISH_LATENT_SEQUENCE_MASK_FOLLOWUP_ENDTURN",
                ]
                .iter()
                .any(|key| std::env::var_os(key).is_some()))
            || (ranked
                && (std::env::var_os("POLYFISH_LATENT_SEQUENCE_GENERATOR").is_none()
                    || (!a1_draft
                        && std::env::var("POLYFISH_LATENT_SEQUENCE_MASK_FOLLOWUP_ENDTURN")
                            .as_deref()
                            != Ok("1"))))
            || [
                "POLYFISH_LATENT_SEQUENCE_REFINER",
                "POLYFISH_LATENT_SEQUENCE_REFINEMENT_PASSES",
            ]
            .iter()
            .any(|key| std::env::var_os(key).is_some())
            || std::env::var("POLYFISH_PILOT_DEFER_FOLLOWUP_ENDTURN").as_deref() == Ok("1")
        {
            return Err("actor capture requires plain A1 or ranked decoding without legacy refinement or deferral".into());
        }
        let output = graph_output(args)?;
        entries
            .iter()
            .map(|entry| {
                let mut shard = Self::new(output, entry.seed)?;
                if ranked {
                    shard.teacher = "guided";
                }
                Ok(shard)
            })
            .collect()
    }

    pub(in super::super::super) fn new(output: &Path, seed: i64) -> Result<Self, String> {
        let path = output.join(format!("{seed}.jsonl.gz"));
        let staging = output.join(format!("{seed}.staging.gz"));
        if path.exists() {
            return Err(format!("graph shard already exists at {}", path.display()));
        }
        let sink = TrajectorySink::create(staging.to_str().ok_or("non-UTF8 shard path")?)
            .map_err(|e| format!("{}: {e}", staging.display()))?;
        Ok(Self {
            seed,
            last_turn: [None; 2],
            counts: Counts::default(),
            sink,
            staging,
            path,
            finished: false,
            teacher: "a1",
        })
    }

    pub(in super::super::super) fn drain(
        &mut self,
        seed: i64,
        seat: i32,
        turn: &mut ChunkTurn,
    ) -> Result<(), String> {
        if turn.samples.len() == turn.actions.len() {
            return Ok(());
        }
        let previous = &mut self.last_turn[(seat - 1) as usize];
        if self.seed != seed || turn.seat != seat || previous.is_some_and(|n| n >= turn.turn) {
            return Err(format!(
                "unexpected or duplicate actor turn for {seed} seat {seat}"
            ));
        }
        *previous = Some(turn.turn);
        turn.write(seed, &mut self.counts, |mut row| {
            // Keep the demonstration sampling weight while naming the actual teacher.
            row["teacher"] = json!(self.teacher);
            self.sink.write(&row)
        })?;
        *turn = ChunkTurn::default();
        Ok(())
    }

    pub(in super::super::super) fn finish(&mut self) -> Result<(), String> {
        let mut row = counts_row(self.seed, &self.counts);
        row["teacher"] = json!(self.teacher);
        self.sink.write(&row)?;
        self.sink.finish()?;
        fs::rename(&self.staging, &self.path).map_err(|e| e.to_string())?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for ActorShard {
    fn drop(&mut self) {
        if !self.finished {
            let _ = fs::remove_file(&self.staging);
        }
    }
}
