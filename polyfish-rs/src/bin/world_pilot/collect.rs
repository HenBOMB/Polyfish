pub(super) use crate::goal::{catalog, goal_reached};
pub(super) use crate::seeding::{SeedEntry, seed_game, seeds};
pub(super) use crate::terminal::{TerminalEvents, TerminalOutcome, result_of};
pub(super) use polyfish::Action;
pub(super) use polyfish::functions::is_game_over;
pub(super) use polyfish::game::Game;
pub(super) use polyfish::moves::Move;
pub(super) use polyfish::states::GameState;
pub(super) use polyfish::types::{MoveType, StructureType};
pub(super) use serde::{Deserialize, Serialize};
#[cfg(all(feature = "metal-eval", target_os = "macos"))]
pub(super) use serde_json::Value;
pub(super) use serde_json::json;

use polyfish::ai::mapper::DecomposedMapper;
use polyfish::research;

pub(super) const MAX_PLIES: usize = 128;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Goal {
    pub kind: u8,
    pub tile: i32,
    pub reserve: i32,
}

pub(super) fn legal_in_view(game: &Game, view: &Game) -> Vec<Box<dyn Move>> {
    let mut moves = research::legal_actions(game, view);
    moves.retain(|mv| mv.move_type() != MoveType::Resign);
    moves.sort_by_cached_key(|mv| mv.serialize().to_string());
    moves
}

#[cfg(all(feature = "metal-eval", target_os = "macos"))]
pub(super) fn greedy_index(view: &Game, moves: &[Box<dyn Move>]) -> Option<usize> {
    if moves.len() == 1 {
        return Some(0);
    }
    moves
        .iter()
        .enumerate()
        .filter(|(_, mv)| mv.move_type() != MoveType::EndTurn)
        .map(|(i, mv)| (i, polyfish::ai::scoring::score_move(view, mv.as_ref())))
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(i, _)| i)
}

pub(super) fn commit(
    game: &mut Game,
    mv: &dyn Move,
) -> Result<polyfish::actions::UndoCallback, String> {
    let action = Action::from_move(mv).map_err(|e| e.to_string())?;
    game.play(&action)
        .map_err(|e| format!("turn {} {action:?} ({mv:?}): {e}", game.turn()))
}

pub(super) fn move_code(mv: &dyn Move, size: usize) -> [usize; 4] {
    let target = DecomposedMapper::move_to_targets(mv, size);
    [
        target.action_type,
        target.source_spatial.unwrap_or(121),
        target.target_spatial.unwrap_or(121),
        target.target_type.unwrap_or(192),
    ]
}
