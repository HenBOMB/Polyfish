use super::actor_search_probe::{RankedFollowupFailure, choose_ranked_followup};
use super::{Client, Frame, Game, Goal, MoveType};
use crate::metal_pilot::SequencePath;
use polyfish::ai::mapper::DecomposedMapper;

const END_TURN: usize = DecomposedMapper::move_type_to_idx(MoveType::EndTurn);

#[derive(Default)]
pub(super) struct TurnSearch {
    sequence: Option<(SequencePath, usize)>,
}

impl TurnSearch {
    pub(super) fn clear(&mut self) {
        self.sequence = None;
    }

    pub(super) fn choose(
        &mut self,
        client: &Client,
        frame: &Frame,
        goal: &Goal,
        target: &[f32],
        legal: &[[usize; 4]],
        sampling: Option<(f32, u64)>,
    ) -> Result<usize, String> {
        if let Some((path, slot)) = &mut self.sequence {
            let next = if let Some(ranked) = &path.ranked {
                match ranked.get(*slot - 1).map(|row| choose_ranked_followup(legal, row)) {
                    Some(Ok(index)) => Some(index),
                    Some(Err(RankedFollowupFailure::EndTurn)) => {
                        return Err("ranked A1 follow-up included EndTurn".into());
                    }
                    _ => None,
                }
            } else {
                path.moves.get(*slot).and_then(|code| {
                    if code[0] == END_TURN
                        && std::env::var("POLYFISH_PILOT_DEFER_FOLLOWUP_ENDTURN").as_deref() == Ok("1")
                    {
                        return None;
                    }
                    legal.iter().position(|candidate| candidate == code)
                })
            };
            if let Some(index) = next {
                *slot += 1;
                return Ok(index);
            }
        }
        let path = client.sequence(frame, goal, target, legal, sampling)?;
        let index = path.root_index;
        if path.moves.is_empty() || legal.get(index) != path.moves.first() {
            return Err("A1 root code and legal index differ".into());
        }
        self.sequence = Some((path, 1));
        Ok(index)
    }
}

pub(super) fn explored_tiles(game: &Game, pov: i32) -> usize {
    game.state.tiles.values().filter(|tile| tile.explorers.contains(&pov)).count()
}
