//! Greedy with one round of look-ahead, read by the value head (EXP_VALUE_002).
//!
//! Greedy's own move and its next-best alternatives are each played out by
//! Greedy for both sides until control returns to the mover; the board reached
//! is scored by `v_win` and the best-scoring candidate is played. When no
//! alternative beats Greedy's move by more than `margin`, Greedy's move stands,
//! so a judge that cannot tell the candidates apart leaves plain Greedy.
//!
//! Needs `adversarial_search()` for the opponent's reply to be simulated;
//! without it the rollout stops at the mover's own next turn.

use crate::actions::UndoCallback;
use crate::ai::eval_server::Evaluator;
use crate::ai::features::{RawFeatures, state_to_cpu_features};
use crate::ai::heuristic_mcts::GreedyHeuristicAgent;
use crate::ai::mcts_types::MoveVisit;
use crate::game::Game;
use crate::moves::Move;
use crate::states::{GameState, PlayerId};
use crate::types::MoveType;

/// Value of a rollout that ends in the mover's elimination / the opponent's;
/// outside `v_win`'s [-1, 1] so no judged position outranks or undercuts them.
const ELIMINATED: f32 = -2.0;
const ELIMINATOR: f32 = 2.0;
/// Rollout safety cap, in moves.
const ROLLOUT_CAP: usize = 4000;

/// What scores the board a rollout reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judge {
    /// The network's `v_win` from the mover's point of view.
    Value,
    /// Score margin, mover minus opponent: the control arm.
    Score,
    /// No opinion: only an elimination inside the rollout separates candidates.
    None,
}

pub struct GreedyJudgeAgent<'a> {
    evaluator: &'a Evaluator,
    greedy: GreedyHeuristicAgent,
    /// Candidate moves per decision, Greedy's own included.
    pub candidates: usize,
    /// Game turns of Greedy play before the board is judged.
    pub horizon: i32,
    /// Edge over Greedy's own move an alternative needs to be played.
    pub margin: f32,
    pub judge: Judge,
    /// Decisions made / decisions where the judge overrode Greedy.
    pub decisions: u64,
    pub overrides: u64,
}

enum Leaf {
    Terminal(f32),
    Position(RawFeatures),
    Score(f32),
}

fn env<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn same_move(a: &dyn Move, b: &dyn Move) -> bool {
    a.move_type() == b.move_type()
        && a.source_idx().ok() == b.source_idx().ok()
        && a.target_idx().ok() == b.target_idx().ok()
        && a.structure_type().ok() == b.structure_type().ok()
        && a.unit_type().ok() == b.unit_type().ok()
        && a.tech_type().ok() == b.tech_type().ok()
        && a.ability_type().ok() == b.ability_type().ok()
        && a.reward_type().ok() == b.reward_type().ok()
}

fn alive(state: &GameState, pid: PlayerId) -> bool {
    state
        .tribes
        .get(&pid)
        .is_some_and(|t| t.killed_turn <= 0 && t.resigned_turn <= 0)
}

impl<'a> GreedyJudgeAgent<'a> {
    /// Knobs default to 4 candidates, 1 turn, margin 0, the value head, and are
    /// overridable through `GREEDY_JUDGE_K` / `_HORIZON` / `_MARGIN` / `_EVAL=score|none`.
    /// `GREEDY_JUDGE_STATS=1` prints each agent's override count when it is dropped.
    pub fn new(evaluator: &'a Evaluator) -> Self {
        Self {
            evaluator,
            greedy: GreedyHeuristicAgent::new(),
            candidates: env("GREEDY_JUDGE_K", 4usize).max(1),
            horizon: env("GREEDY_JUDGE_HORIZON", 1i32).max(1),
            margin: env("GREEDY_JUDGE_MARGIN", 0.0f32),
            judge: match env("GREEDY_JUDGE_EVAL", String::new()).as_str() {
                "score" => Judge::Score,
                "none" => Judge::None,
                _ => Judge::Value,
            },
            decisions: 0,
            overrides: 0,
        }
    }

    /// Greedy's move first, then its best-scored alternatives.
    fn candidate_moves(&self, game: &mut Game) -> Vec<Box<dyn Move>> {
        let Some(own) = self.greedy.select_move(game) else {
            return Vec::new();
        };
        if own.move_type() == MoveType::EndTurn || self.candidates <= 1 {
            return vec![own];
        }
        let mut scored: Vec<(f32, Box<dyn Move>)> = game
            .legal_moves()
            .into_iter()
            .filter(|m| m.move_type() != MoveType::EndTurn && !same_move(m.as_ref(), own.as_ref()))
            .map(|m| (crate::ai::scoring::score_move(game, m.as_ref()), m))
            .filter(|(s, _)| *s > f32::NEG_INFINITY)
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut out = vec![own];
        out.extend(scored.into_iter().take(self.candidates - 1).map(|(_, m)| m));
        out
    }

    /// Play `first`, let Greedy play both sides until the mover is next to act
    /// `horizon` turns on, record what the judge needs, and undo everything.
    fn rollout(&self, game: &mut Game, first: &dyn Move, me: PlayerId) -> Option<Leaf> {
        let start_turn = game.state.settings.turn;
        let mut undos: Vec<UndoCallback> = vec![game.simulate_move(first)?];
        let mut steps = 0usize;
        loop {
            if crate::functions::is_game_over(&game.state) || steps >= ROLLOUT_CAP {
                break;
            }
            let state = &game.state.settings;
            if state.current_player_turn_id == me && state.turn >= start_turn + self.horizon {
                break;
            }
            let Some(m) = self.greedy.select_move(game) else {
                break;
            };
            match game.simulate_move(m.as_ref()) {
                Some(u) => undos.push(u),
                None => break,
            }
            steps += 1;
        }

        let opponent_alive = game
            .state
            .tribes
            .keys()
            .any(|&pid| pid != me && alive(&game.state, pid));
        let leaf = if !alive(&game.state, me) {
            Leaf::Terminal(ELIMINATED)
        } else if !opponent_alive {
            Leaf::Terminal(ELIMINATOR)
        } else {
            match self.judge {
                Judge::Value => state_to_cpu_features(&game.state, me)
                    .map(Leaf::Position)
                    .unwrap_or(Leaf::Terminal(0.0)),
                Judge::Score => {
                    let (my, opp) = crate::ai::reward::score_snapshot(&game.state, me);
                    Leaf::Score((my - opp) as f32)
                }
                Judge::None => Leaf::Score(0.0),
            }
        };
        while let Some(undo) = undos.pop() {
            undo(&mut game.state);
        }
        Some(leaf)
    }

    pub fn select_move(&mut self, game: &mut Game) -> Option<Box<dyn Move>> {
        let me = game.state.settings.current_player_turn_id;
        let mut candidates = self.candidate_moves(game);
        if candidates.len() <= 1 {
            return candidates.pop();
        }

        let mut values = vec![f32::NEG_INFINITY; candidates.len()];
        let mut batch: Vec<RawFeatures> = Vec::new();
        let mut batch_slot: Vec<usize> = Vec::new();
        for (i, m) in candidates.iter().enumerate() {
            match self.rollout(game, m.as_ref(), me) {
                Some(Leaf::Terminal(v)) | Some(Leaf::Score(v)) => values[i] = v,
                Some(Leaf::Position(f)) => {
                    batch.push(f);
                    batch_slot.push(i);
                }
                None => {}
            }
        }
        if !batch.is_empty() {
            for (slot, (v, _, _)) in batch_slot.into_iter().zip(self.evaluator.evaluate(batch)) {
                values[slot] = v;
            }
        }

        // Greedy's own move is candidate 0 and keeps ties.
        let mut best = 0usize;
        for i in 1..values.len() {
            if values[i] > values[best] && values[i] > values[0] + self.margin {
                best = i;
            }
        }
        self.decisions += 1;
        self.overrides += (best != 0) as u64;
        Some(candidates.swap_remove(best))
    }

    /// Same contract as the search agents; this agent exports no policy target.
    pub fn select_move_with_decomposed_visits(
        &mut self,
        game: &mut Game,
        _move_count: usize,
    ) -> (Option<Box<dyn Move>>, Vec<MoveVisit>) {
        (self.select_move(game), Vec::new())
    }
}

impl Drop for GreedyJudgeAgent<'_> {
    fn drop(&mut self) {
        if std::env::var("GREEDY_JUDGE_STATS").is_ok() {
            eprintln!(
                "GREEDY_JUDGE decisions={} overrides={}",
                self.decisions, self.overrides
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::eval_server::DummyEvalHandle;
    use crate::mapgen::{MapGenSettings, generate};
    use crate::types::{MapSize, MapType, ModeType, TribeType};

    fn fresh_game(seed: i64) -> Game {
        let mut game = Game::new();
        game.state = generate(MapGenSettings {
            size: MapSize::Tiny,
            map_type: MapType::Drylands,
            tribes: vec![TribeType::Imperius, TribeType::Bardur],
            seed,
            symmetric: true,
            ..Default::default()
        });
        game.state.settings.mode = ModeType::Domination;
        game.state.settings.max_turns = 6;
        game.post_load();
        game
    }

    fn fingerprint(game: &Game) -> String {
        let tribes: Vec<(i32, i32, usize, usize)> = game
            .state
            .tribes
            .values()
            .map(|t| (t.score, t.stars, t.units.len(), t.cities.len()))
            .collect();
        format!(
            "{} {} {:?} {} {}",
            game.state.settings.turn,
            game.state.settings.current_player_turn_id,
            tribes,
            state_to_cpu_features(&game.state, 1).unwrap().hash(),
            state_to_cpu_features(&game.state, 2).unwrap().hash(),
        )
    }

    fn agent(evaluator: &Evaluator, margin: f32, judge: Judge) -> GreedyJudgeAgent<'_> {
        GreedyJudgeAgent {
            evaluator,
            greedy: GreedyHeuristicAgent::new(),
            candidates: 4,
            horizon: 1,
            margin,
            judge,
            decisions: 0,
            overrides: 0,
        }
    }

    /// A judge that scores every board the same must leave plain Greedy.
    #[test]
    fn a_blind_judge_plays_greedys_game() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, 0.0, Judge::Value);
        let greedy = GreedyHeuristicAgent::new();
        let (mut a, mut b) = (fresh_game(41), fresh_game(41));
        let mut moves = 0;
        while !crate::functions::is_game_over(&a.state) && moves < 400 {
            let ma = judged.select_move(&mut a).unwrap();
            let mb = greedy.select_move(&mut b).unwrap();
            assert!(
                same_move(ma.as_ref(), mb.as_ref()),
                "diverged at move {moves}"
            );
            let _ = a.play_move(ma.as_ref()).unwrap();
            let _ = b.play_move(mb.as_ref()).unwrap();
            moves += 1;
        }
        assert!(moves > 40, "game ended after {moves} moves");
        assert_eq!(judged.overrides, 0);
        assert!(judged.decisions > 0);
    }

    /// With no judge and no elimination in reach, nothing separates the candidates.
    #[test]
    fn no_judge_and_no_elimination_is_plain_greedy() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, 0.0, Judge::None);
        let mut game = fresh_game(45);
        let mut moves = 0;
        while !crate::functions::is_game_over(&game.state) && moves < 300 {
            let m = judged.select_move(&mut game).unwrap();
            let _ = game.play_move(m.as_ref()).unwrap();
            moves += 1;
        }
        assert!(judged.decisions > 0);
        assert_eq!(judged.overrides, 0);
    }

    /// Rollouts are simulate-and-undo; a decision must not move the game.
    #[test]
    fn deciding_leaves_the_game_untouched() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, 0.0, Judge::Score);
        let mut game = fresh_game(42);
        for _ in 0..25 {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let before = fingerprint(&game);
            let m = judged.select_move(&mut game).unwrap();
            assert_eq!(before, fingerprint(&game));
            let _ = game.play_move(m.as_ref()).unwrap();
        }
    }

    /// An unreachable margin pins the agent to Greedy whatever the judge says.
    #[test]
    fn an_infinite_margin_never_overrides() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, f32::INFINITY, Judge::Score);
        let greedy = GreedyHeuristicAgent::new();
        let mut game = fresh_game(43);
        for _ in 0..40 {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let want = greedy.select_move(&mut game).unwrap();
            let got = judged.select_move(&mut game).unwrap();
            assert!(same_move(got.as_ref(), want.as_ref()));
            let _ = game.play_move(got.as_ref()).unwrap();
        }
        assert_eq!(judged.overrides, 0);
    }

    /// The score judge is a real signal, so with no margin it must sometimes disagree with Greedy.
    #[test]
    fn the_score_judge_overrides_sometimes() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let mut judged = agent(&evaluator, 0.0, Judge::Score);
        let mut game = fresh_game(44);
        let mut moves = 0;
        while !crate::functions::is_game_over(&game.state) && moves < 300 {
            let m = judged.select_move(&mut game).unwrap();
            let _ = game.play_move(m.as_ref()).unwrap();
            moves += 1;
        }
        assert!(
            judged.overrides > 0,
            "no override in {} decisions",
            judged.decisions
        );
    }
}
