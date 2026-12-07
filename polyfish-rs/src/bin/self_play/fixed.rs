use anyhow::{Result, ensure};
use polyfish::ai::strategist::MacroGoal;
use polyfish::ai::strategist_input::FixedOpponent;
use std::path::PathBuf;

#[derive(clap::Args, Clone, Debug)]
pub(super) struct Study {
    /// Play a paired opponent-only study. Outputs go under strategist_runs/.
    #[arg(long, value_enum, conflicts_with_all = ["opponent", "opponent_preset", "trace_villages"])]
    pub fixed_opponent: Option<FixedOpponent>,

    /// Optional JSON goal for the Strategist seat, held for the study.
    #[arg(long, requires = "fixed_opponent")]
    pub fixed_goal: Option<MacroGoal>,

    /// Bank this many more stars each turn and allow recruitment from the surplus.
    #[arg(long, requires = "fixed_goal")]
    pub fixed_save_per_turn: Option<i32>,

    /// Fraction of mirror pairs assigned to the fixed opponent (default 1).
    #[arg(long, requires = "fixed_opponent")]
    pub fixed_share: Option<f64>,

    /// Pin the study's maps, opening streams and per-seat search streams.
    #[arg(long, requires = "fixed_opponent")]
    pub study_seed: Option<u64>,
}

#[derive(Clone, Copy)]
pub(super) struct StudyGame<'a> {
    pub goal: Option<&'a MacroGoal>,
    pub pace: Option<i32>,
    pub opponent: Option<(FixedOpponent, i32)>,
}

impl Study {
    pub fn validate(&self, games: usize, anchor_frac: f32, mode: u8) -> Result<()> {
        ensure!(
            self.fixed_goal.is_none() || self.fixed_opponent == Some(FixedOpponent::Strategist),
            "--fixed-goal requires --fixed-opponent strategist"
        );
        polyfish::ai::strategist_input::check_saving_pace(
            self.fixed_goal.as_ref(),
            self.fixed_save_per_turn,
        )?;
        if self.fixed_opponent.is_some() {
            ensure!(
                anchor_frac == 0.0,
                "--fixed-opponent cannot mix with --anchor-frac"
            );
            ensure!(
                games >= 2 && games % 2 == 0,
                "fixed studies require complete game pairs"
            );
            ensure!(mode == 2, "fixed studies support Domination only");
            ensure!(
                (0.0..=1.0).contains(&self.share()),
                "--fixed-share must be in [0, 1]"
            );
            ensure!(
                self.study_seed.unwrap_or_default()
                    <= (i64::MAX as u64).saturating_sub((games / 2) as u64),
                "--study-seed too large"
            );
        }
        Ok(())
    }

    pub fn share(&self) -> f64 {
        self.fixed_share.unwrap_or(1.0)
    }

    pub fn game(&self, index: usize) -> Option<StudyGame<'_>> {
        let kind = self.fixed_opponent?;
        let pair = (index / 2) as f64;
        let assigned = ((pair + 1.0) * self.share()).floor() > (pair * self.share()).floor();
        let seat = if index % 2 == 0 { 2 } else { 1 };
        Some(StudyGame {
            goal: self.fixed_goal.as_ref().filter(|_| assigned),
            pace: self.fixed_save_per_turn.filter(|_| assigned),
            opponent: assigned.then_some((kind, seat)),
        })
    }

    pub fn output(&self, seed: u64) -> Result<Option<PathBuf>> {
        let Some(kind) = self.fixed_opponent else {
            return Ok(None);
        };
        let root = PathBuf::from("strategist_runs");
        std::fs::create_dir_all(&root)?;
        let dir = root.join(format!("{}-{seed}-{}", kind.name(), std::process::id()));
        std::fs::create_dir(&dir)?;
        println!("Study output: {}", dir.display());
        Ok(Some(dir))
    }
}

pub(super) fn relative_outcome(own: f32, partner: f32, index: usize, len: usize) -> f32 {
    let u = if len > 1 {
        index as f32 / (len - 1) as f32
    } else {
        1.0
    };
    (1.0 - u) * (0.5 * (own + partner)) + u * own
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opponent_plays_directly_and_counts_for_mirror_labels_without_rows() {
        replay_study(None, None);
        replay_study(Some(r#"{"stance":"save"}"#.parse().unwrap()), None);
        replay_study(
            Some(MacroGoal::save_for_technology(
                polyfish::TechnologyType::Mathematics,
            )),
            Some(1),
        );
    }

    fn replay_study(goal: Option<MacroGoal>, pace: Option<i32>) {
        use super::super::*;
        use polyfish::replay::ReplayExecutor;
        let network = PolyZeroNet::new(candle_nn::VarBuilder::zeros(
            candle_core::DType::F32,
            &Device::Cpu,
        ))
        .unwrap();
        let evaluator = Evaluator::Dummy(polyfish::ai::eval_server::DummyEvalHandle::new());
        let aborted = AtomicUsize::new(0);
        let study = Study {
            fixed_opponent: Some(FixedOpponent::Strategist),
            fixed_goal: goal,
            fixed_save_per_turn: pace,
            fixed_share: None,
            study_seed: Some(42),
        };
        for index in 0..2 {
            let result = play_single_game(
                &network,
                &network,
                &evaluator,
                &evaluator,
                1,
                index,
                42,
                vec![TribeType::Imperius, TribeType::Bardur],
                1,
                usize::MAX,
                2,
                None,
                study.game(index),
                SearchBackend::Greedy,
                SearchBackend::Greedy,
                None,
                None,
                ProgressMode::SampledFinish,
                true,
                usize::MAX,
                false,
                TraceTrigger::Adjacent,
                0,
                &AtomicUsize::new(0),
                &aborted,
            )
            .unwrap();
            let bot = result.fixed_seat.unwrap();
            if let Some(goal) = &study.fixed_goal {
                assert_eq!(
                    result.recap.metadata.source_diagnostics.as_ref().unwrap()["goal"],
                    serde_json::json!(goal)
                );
            }
            assert!(result.anchor_seat.is_none());
            assert!(!result.history.is_empty());
            assert_eq!(
                result.recap.metadata.game_mode,
                polyfish::ModeType::Domination
            );
            assert!(result.history.iter().all(|row| row.player_id != bot));
            let mut replay = ReplayExecutor::initialize(&result.recap).unwrap();
            let mut agent = FixedOpponent::Strategist.agent();
            let mut budget =
                pace.map(|n| polyfish::ai::strategist::TechnologyBudget::new(n).unwrap());
            let mut indices = Vec::new();
            let mut count = 0;
            for turn in &result.recap.turns {
                for action in &turn.commands {
                    let d = replay.decision();
                    if turn.player_id == bot {
                        let direct = polyfish::ai::strategist_input::select_for_study(
                            &mut agent,
                            &d,
                            study.fixed_goal.as_ref(),
                            budget.as_mut(),
                        )
                        .unwrap();
                        assert_eq!(ReplayCommand::from_move(direct.as_ref()).unwrap(), *action);
                    }
                    if d.moves()
                        .iter()
                        .filter(|m| m.move_type() != polyfish::MoveType::Resign)
                        .count()
                        > 1
                    {
                        if turn.player_id != bot {
                            indices.push(count);
                        }
                        count += 1;
                    }
                    let _undo = d.play(action).unwrap();
                }
            }
            assert_eq!(count, result.mirror_len);
            assert_eq!(
                indices,
                result
                    .history
                    .iter()
                    .map(|row| row.mirror_index)
                    .collect::<Vec<_>>()
            );
        }
        assert_eq!(aborted.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn pairs_swap_without_changing_opponent_or_share() {
        let study = Study {
            fixed_opponent: Some(FixedOpponent::Strategist),
            fixed_goal: None,
            fixed_save_per_turn: None,
            fixed_share: Some(0.25),
            study_seed: Some(1),
        };
        assert!(study.validate(7, 0.0, 2).is_err());
        assert!(study.validate(8, 0.1, 2).is_err());
        assert!(study.validate(8, 0.0, 1).is_err());
        for i in 0..6 {
            assert!(study.game(i).unwrap().opponent.is_none());
        }
        assert_eq!(
            study.game(6).unwrap().opponent,
            Some((FixedOpponent::Strategist, 2))
        );
        assert_eq!(
            study.game(7).unwrap().opponent,
            Some((FixedOpponent::Strategist, 1))
        );
    }

    #[test]
    fn omitted_rows_still_count_for_mirror_progress() {
        let interleaved = [1, 1, 2, 2, 2, 1, 2];
        let labels: Vec<_> = interleaved
            .iter()
            .enumerate()
            .filter(|(_, seat)| **seat == 1)
            .map(|(i, _)| relative_outcome(1., -1., i, interleaved.len()))
            .collect();
        assert_eq!(labels, vec![0., 1. / 6., 5. / 6.]);
        assert_eq!(relative_outcome(-1., 1., 0, 1), -1.);
    }
}
