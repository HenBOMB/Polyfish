use super::*;
use polyfish::TurnRotation;
use polyfish::ai::strategist::{MacroGoal, OrderKind};

pub(super) fn preview(view: &Game, mv: &dyn Move) -> Option<Game> {
    let action = Action::from_move(mv).ok()?;
    let mut projected = view.clone();
    // Use the actor's observation for previews, including reserve checks.
    drop(projected.simulate(&action, TurnRotation::SamePlayer).ok()?);
    Some(projected)
}

pub(super) fn strategist_index(
    strategist: &mut Strategist,
    view: &Game,
    goal: &Goal,
    moves: &[Box<dyn Move>],
) -> Option<usize> {
    let order = match goal.kind {
        0 => OrderKind::Reach,
        1 => OrderKind::Defend,
        2 => {
            let pov = view.current_player_id();
            let floor = goal.reserve.min(view.state.tribes[&pov].stars);
            // Preserve the indices in the collector's recorded legal-action list.
            let indices: Vec<_> = moves
                .iter()
                .enumerate()
                .filter_map(|(index, mv)| {
                    (matches!(
                        mv.move_type(),
                        MoveType::EndTurn | MoveType::Step | MoveType::Attack | MoveType::Capture
                    ) || preview(view, mv.as_ref())
                        .is_some_and(|next| next.state.tribes[&pov].stars >= floor))
                    .then_some(index)
                })
                .collect();
            let allowed: Vec<_> = indices
                .iter()
                .map(|&i| dyn_clone::clone_box(moves[i].as_ref()))
                .collect();
            return strategist.choose(view, &allowed).map(|i| indices[i]);
        }
        _ => return None,
    };
    strategist.choose_with_goal(
        view,
        moves,
        Some(&MacroGoal {
            orders: vec![(order, goal.tile)],
            ..MacroGoal::default()
        }),
    )
}

#[cfg(all(feature = "metal-eval", target_os = "macos"))]
fn fixed_index(
    policy: FixedPolicy,
    strategist: &mut Strategist,
    view: &Game,
    moves: &[Box<dyn Move>],
) -> Option<usize> {
    match policy {
        FixedPolicy::Strategist => strategist.choose(view, moves),
        FixedPolicy::Greedy => greedy_index(view, moves),
    }
}

#[cfg(all(feature = "metal-eval", target_os = "macos"))]
pub(super) fn fixed_turn(
    game: &mut Game,
    events: &mut TerminalEvents,
    policy: FixedPolicy,
    strategists: &mut [Strategist; 2],
) -> Result<(), String> {
    let pov = game.current_player_id();
    let strategist = &mut strategists[(pov - 1) as usize];
    for ply in 0..MAX_PLIES {
        let view = polyfish::research::observation(game, pov);
        let moves = legal_in_view(game, &view);
        let idx = if ply + 1 == MAX_PLIES {
            moves
                .iter()
                .position(|mv| mv.move_type() == MoveType::EndTurn)
        } else {
            fixed_index(policy, strategist, &view, &moves)
        }
        .ok_or("fixed policy has no legal action")?;
        events.apply(game, moves[idx].as_ref())?;
        if is_game_over(&game.state) || game.current_player_id() != pov {
            return Ok(());
        }
    }
    Err("fixed policy exceeded its move guard".into())
}
