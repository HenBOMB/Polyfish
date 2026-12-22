use super::*;
use rand::{Rng, SeedableRng, rngs::StdRng};

#[derive(Serialize)]
struct RankedMove {
    turn: i32,
    choices: usize,
    actor_kind: usize,
    teacher_kind: usize,
    actor_move: [usize; 4],
    teacher_move: [usize; 4],
    same_action: bool,
    teacher_actor_rank: usize,
    teacher_value_rank: usize,
    actor_value_rank: usize,
    actor_gap: f32,
    value_teacher_gap: f32,
    outstanding: usize,
    actor_serves_order: bool,
    teacher_serves_order: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    available_ordered_captures: Vec<usize>,
}

struct Fork {
    game: Game,
    events: TerminalEvents,
    bots: [Strategist; 2],
    actor: Box<dyn Move>,
    teacher: Box<dyn Move>,
    decision: usize,
}

pub(super) struct Audit {
    bound: bool,
    shadow: Strategist,
    rng: StdRng,
    decisions: Vec<RankedMove>,
    disagreements: usize,
    fork: Option<Fork>,
    continuation: Option<Value>,
}

fn rank(scores: &[f32], index: usize) -> usize {
    let target = scores[index];
    1 + scores
        .iter()
        .enumerate()
        .filter(|&(i, &score)| score > target || (score == target && i < index))
        .count()
}

pub(super) fn continuation(
    game: &Game,
    events: &TerminalEvents,
    bots: &[Strategist; 2],
    first: &dyn Move,
) -> Result<(f32, i32, bool), String> {
    let pov = game.current_player_id();
    let mut game = game.clone();
    let mut events = events.clone();
    let mut bots = bots.each_ref().map(Strategist::fork);
    events.apply(&mut game, first)?;
    while !is_game_over(&game.state) {
        fork_panel::fixed_turn(&mut game, &mut events, FixedPolicy::Strategist, &mut bots)?;
    }
    let (result, _, elimination) = result_of(&game, pov);
    let margin = game.state.tribes[&pov].score - game.state.tribes[&(3 - pov)].score;
    Ok((result, margin, elimination))
}

impl Audit {
    pub(super) fn new(seed: i64, seat: i32, bound: bool) -> Self {
        Self {
            bound,
            shadow: Strategist::new(),
            rng: StdRng::seed_from_u64((seed as u64).rotate_left(1) ^ seat as u64),
            decisions: Vec::new(),
            disagreements: 0,
            fork: None,
            continuation: None,
        }
    }

    pub(super) fn summary(&self) -> Value {
        json!({"bound": self.bound, "decisions": self.decisions, "continuation": self.continuation})
    }

    pub(super) fn observe(
        &mut self,
        game: &Game,
        events: &TerminalEvents,
        bots: &[Strategist; 2],
        legal: &[Box<dyn Move>],
        portfolio: &Portfolio,
        chosen: usize,
        [actor, value]: &[Vec<f32>; 2],
    ) -> Result<(), String> {
        if [actor, value]
            .iter()
            .any(|scores| scores.len() != legal.len() || scores.iter().any(|x| !x.is_finite()))
        {
            return Err("actor audit scores must cover the exact legal list".into());
        }
        let pov = game.current_player_id();
        let view = observation(game, pov);
        let teacher = if self.bound {
            orders::strategist_choice(
                &mut self.shadow,
                &view,
                legal,
                &portfolio.orders,
                &portfolio.remaining,
                &portfolio.witnessed,
            )
        } else {
            self.shadow.choose(&view, legal)
        }
        .ok_or("shadow Strategist has no legal choice")?;
        let serves = |action: usize| {
            portfolio
                .orders
                .iter()
                .zip(&portfolio.remaining)
                .any(|(&order, &active)| {
                    active && orders::ready(order, &view, legal[action].as_ref())
                })
        };
        if chosen != teacher {
            self.disagreements += 1;
            // Reservoir-sample one disagreement uniformly within each game.
            if self.rng.random_range(0..self.disagreements) == 0 {
                let mut continuation_bots = bots.each_ref().map(Strategist::fork);
                continuation_bots[(pov - 1) as usize] = self.shadow.fork();
                self.fork = Some(Fork {
                    game: game.clone(),
                    events: events.clone(),
                    bots: continuation_bots,
                    actor: dyn_clone::clone_box(legal[chosen].as_ref()),
                    teacher: dyn_clone::clone_box(legal[teacher].as_ref()),
                    decision: self.decisions.len(),
                });
            }
        }
        let actor_move = move_code(legal[chosen].as_ref(), 11);
        let teacher_move = move_code(legal[teacher].as_ref(), 11);
        let available_ordered_captures = portfolio
            .orders
            .iter()
            .zip(&portfolio.remaining)
            .filter_map(|(&order, &active)| {
                (active
                    && order.0 == orders::CAPTURE
                    && legal
                        .iter()
                        .any(|mv| orders::ready(order, &view, mv.as_ref())))
                .then_some(order.2)
            })
            .collect();
        self.decisions.push(RankedMove {
            turn: game.turn(),
            choices: legal.len(),
            actor_kind: actor_move[0],
            teacher_kind: teacher_move[0],
            actor_move,
            teacher_move,
            same_action: chosen == teacher,
            teacher_actor_rank: rank(actor, teacher),
            teacher_value_rank: rank(value, teacher),
            actor_value_rank: rank(value, chosen),
            actor_gap: actor[chosen] - actor[teacher],
            value_teacher_gap: value[teacher] - value[chosen],
            outstanding: portfolio.remaining.iter().filter(|&&active| active).count(),
            actor_serves_order: serves(chosen),
            teacher_serves_order: serves(teacher),
            available_ordered_captures,
        });
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<(), String> {
        let Some(fork) = self.fork.take() else {
            return Ok(());
        };
        let play = |first: &dyn Move| continuation(&fork.game, &fork.events, &fork.bots, first);
        let (actor, actor_margin, actor_elimination) = play(fork.actor.as_ref())?;
        let (teacher, teacher_margin, teacher_elimination) = play(fork.teacher.as_ref())?;
        self.continuation = Some(json!({
            "decision": fork.decision,
            "actor": actor, "actor_margin": actor_margin, "actor_elimination": actor_elimination,
            "teacher": teacher, "teacher_margin": teacher_margin, "teacher_elimination": teacher_elimination,
        }));
        Ok(())
    }
}
