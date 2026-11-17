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
//!
//! Greedy never ends a turn while a move it values remains, so by default
//! neither does this agent. `Stop` adds "end the turn here" as one more
//! candidate where Greedy is about to spend stars, which is the only way the
//! judge can choose to bank them.

use crate::actions::UndoCallback;
use crate::ai::eval_server::Evaluator;
use crate::ai::features::{RawFeatures, state_to_cpu_features};
use crate::ai::heuristic_mcts::{GreedyHeuristicAgent, Hold};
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
const MOVE_TYPES: usize = MoveType::Resign as usize + 1;

/// What scores the board a rollout reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judge {
    /// The network's `v_win` from the mover's point of view.
    Value,
    /// Score margin, mover minus opponent: the control arm.
    Score,
    /// No opinion: only an elimination inside the rollout separates candidates.
    None,
    /// Stars in hand: a judge that wants to bank, so tests can force a stop.
    #[cfg(test)]
    Bank,
}

/// When ending the turn is offered against a move Greedy wants to make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// Never: the turn ends where Greedy ends it.
    Never,
    /// Whenever Greedy's own move spends stars.
    Spend,
    /// Only when every move Greedy has left spends stars.
    Tail,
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
    pub stop: Stop,
    /// Decisions made / decisions where the judge overrode Greedy.
    pub decisions: u64,
    pub overrides: u64,
    /// Overrides that ended the turn, in total and by the move Greedy wanted.
    pub stops: u64,
    pub stops_by: [u64; MOVE_TYPES],
    /// Turns ended / stars still in hand when they ended.
    pub turns: u64,
    pub banked: i64,
    /// Which arena side's knobs this agent read (0 = the shared ones); printed with the stats.
    pub side: u8,
    /// Candidates judged, summed over decisions: shows how often `candidates` is the limit.
    pub weighed: u64,
}

enum Leaf {
    Terminal(f32),
    Position(RawFeatures),
    Score(f32),
}

/// `<key>_<side>` when `side` is 1 or 2 and that variable is set, else `<key>`.
fn knob_from<T: std::str::FromStr>(
    get: impl Fn(&str) -> Option<String>,
    key: &str,
    side: u8,
    default: T,
) -> T {
    let own = (side > 0).then(|| get(&format!("{key}_{side}"))).flatten();
    own.or_else(|| get(key))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn knob<T: std::str::FromStr>(key: &str, side: u8, default: T) -> T {
    knob_from(|k| std::env::var(k).ok(), key, side, default)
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

fn stars(state: &GameState, pid: PlayerId) -> i32 {
    state.tribes.get(&pid).map_or(0, |t| t.stars)
}

/// Whether playing `m` costs `me` stars, measured by simulating it.
fn spends_stars(game: &mut Game, m: &dyn Move, me: PlayerId) -> bool {
    let before = stars(&game.state, me);
    let Some(undo) = game.simulate_move(m) else {
        return false;
    };
    let after = stars(&game.state, me);
    undo(&mut game.state);
    after < before
}

fn alive(state: &GameState, pid: PlayerId) -> bool {
    state
        .tribes
        .get(&pid)
        .is_some_and(|t| t.killed_turn <= 0 && t.resigned_turn <= 0)
}

impl<'a> GreedyJudgeAgent<'a> {
    /// Knobs default to 4 candidates, 1 turn, margin 0, the value head, and are
    /// overridable through `GREEDY_JUDGE_K` / `_HORIZON` / `_MARGIN` / `_EVAL=score|none`
    /// / `_ENDTURN=spend|tail` / `_HOLD=1` (the inner Greedy holds, see `Hold::from_env`).
    /// `GREEDY_JUDGE_STATS=1` prints each agent's override counts when it is dropped.
    pub fn new(evaluator: &'a Evaluator) -> Self {
        Self::for_side(evaluator, 0)
    }

    /// `new` for one side of an arena match: `GREEDY_JUDGE_<KNOB>_<side>` (side 1 or 2)
    /// takes precedence over `GREEDY_JUDGE_<KNOB>`, so two settings can meet.
    pub fn for_side(evaluator: &'a Evaluator, side: u8) -> Self {
        Self {
            evaluator,
            greedy: GreedyHeuristicAgent::new().with_hold(
                if knob("GREEDY_JUDGE_HOLD", side, 0u8) != 0 {
                    Hold::from_env()
                } else {
                    Hold::NONE
                },
            ),
            candidates: knob("GREEDY_JUDGE_K", side, 4usize).max(1),
            horizon: knob("GREEDY_JUDGE_HORIZON", side, 1i32).max(1),
            margin: knob("GREEDY_JUDGE_MARGIN", side, 0.0f32),
            judge: match knob("GREEDY_JUDGE_EVAL", side, String::new()).as_str() {
                "score" => Judge::Score,
                "none" => Judge::None,
                _ => Judge::Value,
            },
            stop: match knob("GREEDY_JUDGE_ENDTURN", side, String::new()).as_str() {
                "spend" => Stop::Spend,
                "tail" => Stop::Tail,
                _ => Stop::Never,
            },
            side,
            weighed: 0,
            decisions: 0,
            overrides: 0,
            stops: 0,
            stops_by: [0; MOVE_TYPES],
            turns: 0,
            banked: 0,
        }
    }

    /// Greedy's move first, then its best-scored alternatives, then ending the
    /// turn where `self.stop` offers it.
    fn candidate_moves(&self, game: &mut Game, me: PlayerId) -> Vec<Box<dyn Move>> {
        let Some(own) = self.greedy.select_move(game) else {
            return Vec::new();
        };
        if own.move_type() == MoveType::EndTurn {
            return vec![own];
        }
        let mut offer_stop = self.stop != Stop::Never && spends_stars(game, own.as_ref(), me);
        let mut end_turn = None;
        let mut scored: Vec<(f32, Box<dyn Move>)> = Vec::new();
        for m in game.legal_moves() {
            if m.move_type() == MoveType::EndTurn {
                end_turn = Some(m);
                continue;
            }
            let score = crate::ai::scoring::score_move(game, m.as_ref());
            if score > f32::NEG_INFINITY {
                if offer_stop && self.stop == Stop::Tail && !spends_stars(game, m.as_ref(), me) {
                    offer_stop = false;
                }
                if !same_move(m.as_ref(), own.as_ref()) {
                    scored.push((score, m));
                }
            }
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut out = vec![own];
        out.extend(
            scored
                .into_iter()
                .take(self.candidates.saturating_sub(1))
                .map(|(_, m)| m),
        );
        if offer_stop {
            out.extend(end_turn);
        }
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
                #[cfg(test)]
                Judge::Bank => Leaf::Score(stars(&game.state, me) as f32),
            }
        };
        while let Some(undo) = undos.pop() {
            undo(&mut game.state);
        }
        Some(leaf)
    }

    pub fn select_move(&mut self, game: &mut Game) -> Option<Box<dyn Move>> {
        let me = game.state.settings.current_player_turn_id;
        let chosen = self.choose(game, me);
        if chosen
            .as_ref()
            .is_some_and(|m| m.move_type() == MoveType::EndTurn)
        {
            self.turns += 1;
            self.banked += stars(&game.state, me) as i64;
        }
        chosen
    }

    fn choose(&mut self, game: &mut Game, me: PlayerId) -> Option<Box<dyn Move>> {
        let mut candidates = self.candidate_moves(game, me);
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
        self.weighed += candidates.len() as u64;
        self.overrides += (best != 0) as u64;
        if best != 0 && candidates[best].move_type() == MoveType::EndTurn {
            self.stops += 1;
            self.stops_by[candidates[0].move_type() as usize] += 1;
        }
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
            let stops_by: Vec<String> = self
                .stops_by
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(i, n)| format!("{:?}:{n}", MoveType::from(i as i32)))
                .collect();
            eprintln!(
                "GREEDY_JUDGE side={} k={} horizon={} margin={} decisions={} overrides={} weighed={} stops={} stops_by={} turns={} banked={}",
                self.side,
                self.candidates,
                self.horizon,
                self.margin,
                self.decisions,
                self.overrides,
                self.weighed,
                self.stops,
                stops_by.join(","),
                self.turns,
                self.banked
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
            stop: Stop::Never,
            decisions: 0,
            overrides: 0,
            stops: 0,
            stops_by: [0; MOVE_TYPES],
            turns: 0,
            banked: 0,
            side: 0,
            weighed: 0,
        }
    }

    /// A side's own variable wins, the shared one is the fallback, and side 0 reads only the shared one.
    #[test]
    fn a_sides_knob_overrides_the_shared_one() {
        let vars = |k: &str| match k {
            "GREEDY_JUDGE_HORIZON" => Some("1".to_string()),
            "GREEDY_JUDGE_HORIZON_2" => Some("3".to_string()),
            "GREEDY_JUDGE_K_1" => Some("8".to_string()),
            "GREEDY_JUDGE_MARGIN" => Some("not a number".to_string()),
            _ => None,
        };
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_HORIZON", 0, 9), 1);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_HORIZON", 1, 9), 1);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_HORIZON", 2, 9), 3);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_K", 0, 4usize), 4);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_K", 1, 4usize), 8);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_K", 2, 4usize), 4);
        assert_eq!(knob_from(vars, "GREEDY_JUDGE_MARGIN", 1, 0.5f32), 0.5);
    }

    /// A judge that scores every board the same must leave plain Greedy,
    /// whether or not ending the turn is on offer.
    #[test]
    fn a_blind_judge_plays_greedys_game() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let greedy = GreedyHeuristicAgent::new();
        for stop in [Stop::Never, Stop::Spend, Stop::Tail] {
            let mut judged = agent(&evaluator, 0.0, Judge::Value);
            judged.stop = stop;
            let (mut a, mut b) = (fresh_game(41), fresh_game(41));
            let mut moves = 0;
            while !crate::functions::is_game_over(&a.state) && moves < 400 {
                let ma = judged.select_move(&mut a).unwrap();
                let mb = greedy.select_move(&mut b).unwrap();
                assert!(
                    same_move(ma.as_ref(), mb.as_ref()),
                    "{stop:?} diverged at move {moves}"
                );
                let _ = a.play_move(ma.as_ref()).unwrap();
                let _ = b.play_move(mb.as_ref()).unwrap();
                moves += 1;
            }
            assert!(moves > 40, "game ended after {moves} moves");
            assert_eq!(judged.overrides, 0);
            assert!(judged.decisions > 0);
        }
    }

    /// Purchases cost stars and steps do not; measuring must not move the game.
    #[test]
    fn spends_stars_tells_purchases_from_steps() {
        let _switches = crate::game::hold_switches();
        let greedy = GreedyHeuristicAgent::new();
        let mut game = fresh_game(46);
        let (mut bought, mut free) = (0, 0);
        for _ in 0..80 {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let me = game.state.settings.current_player_turn_id;
            let before = fingerprint(&game);
            for m in game.legal_moves() {
                let spends = spends_stars(&mut game, m.as_ref(), me);
                match m.move_type() {
                    MoveType::Research | MoveType::Summon => {
                        assert!(spends, "{:?} cost nothing", m.move_type());
                        bought += 1;
                    }
                    MoveType::Step | MoveType::EndTurn => {
                        assert!(!spends, "{:?} cost stars", m.move_type());
                        free += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(before, fingerprint(&game));
            let m = greedy.select_move(&mut game).unwrap();
            let _ = game.play_move(m.as_ref()).unwrap();
        }
        assert!(bought > 0 && free > 0, "bought {bought}, free {free}");
    }

    /// `Spend` offers the stop exactly where Greedy's move costs stars; `Tail`
    /// only once nothing Greedy still values is free.
    #[test]
    fn the_stop_is_offered_where_the_mode_says() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let greedy = GreedyHeuristicAgent::new();
        let mut spend = agent(&evaluator, 0.0, Judge::None);
        let mut tail = agent(&evaluator, 0.0, Judge::None);
        spend.stop = Stop::Spend;
        tail.stop = Stop::Tail;
        let offered = |agent: &GreedyJudgeAgent, game: &mut Game, me| {
            let c = agent.candidate_moves(game, me);
            c.len() > 1 && c.last().unwrap().move_type() == MoveType::EndTurn
        };
        let mut game = fresh_game(47);
        let (mut at_tail, mut mid_turn) = (0, 0);
        for _ in 0..300 {
            if crate::functions::is_game_over(&game.state) {
                break;
            }
            let me = game.state.settings.current_player_turn_id;
            let before = fingerprint(&game);
            let own = greedy.select_move(&mut game).unwrap();
            let buying =
                own.move_type() != MoveType::EndTurn && spends_stars(&mut game, own.as_ref(), me);
            let free_left = game.legal_moves().iter().any(|m| {
                matches!(
                    m.move_type(),
                    MoveType::Step | MoveType::Attack | MoveType::Capture
                ) && crate::ai::scoring::score_move(&game, m.as_ref()) > f32::NEG_INFINITY
            });
            let on_spend = offered(&spend, &mut game, me);
            let on_tail = offered(&tail, &mut game, me);
            assert_eq!(before, fingerprint(&game));
            assert_eq!(on_spend, buying);
            assert!(!on_tail || (on_spend && !free_left));
            at_tail += on_tail as u32;
            mid_turn += (on_spend && !on_tail) as u32;
            let _ = game.play_move(own.as_ref()).unwrap();
        }
        assert!(
            at_tail > 0 && mid_turn > 0,
            "tail {at_tail}, mid-turn {mid_turn}"
        );
    }

    /// A judge that wants stars in hand can end a turn early only when the stop is on offer.
    #[test]
    fn a_banking_judge_stops_only_when_offered() {
        let _switches = crate::game::hold_switches();
        let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
        let play = |stop: Stop| {
            let mut judged = agent(&evaluator, 0.0, Judge::Bank);
            judged.stop = stop;
            let mut game = fresh_game(48);
            let (mut moves, mut ended, mut held) = (0, 0u64, 0i64);
            while !crate::functions::is_game_over(&game.state) && moves < 600 {
                let me = game.state.settings.current_player_turn_id;
                let m = judged.select_move(&mut game).unwrap();
                if m.move_type() == MoveType::EndTurn {
                    ended += 1;
                    held += stars(&game.state, me) as i64;
                }
                let _ = game.play_move(m.as_ref()).unwrap();
                if m.move_type() == MoveType::EndTurn
                    && !crate::functions::is_game_over(&game.state)
                {
                    assert_ne!(game.state.settings.current_player_turn_id, me);
                }
                moves += 1;
            }
            assert!(ended > 4, "{stop:?}: {ended} turns");
            assert_eq!((judged.turns, judged.banked), (ended, held));
            assert_eq!(judged.stops, judged.stops_by.iter().sum::<u64>());
            assert_eq!(judged.stops_by[MoveType::EndTurn as usize], 0);
            (judged.stops, held as f64 / ended as f64)
        };
        let (never_stops, never_banked) = play(Stop::Never);
        let (tail_stops, tail_banked) = play(Stop::Tail);
        let (spend_stops, spend_banked) = play(Stop::Spend);
        assert_eq!(never_stops, 0);
        assert!(tail_stops > 0 && spend_stops > 0);
        assert!(
            tail_banked > never_banked && spend_banked > never_banked,
            "banked per turn: never {never_banked}, tail {tail_banked}, spend {spend_banked}"
        );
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
        judged.stop = Stop::Spend;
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
