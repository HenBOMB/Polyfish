//! Bounded, observation-only tactical completion for a Reach goal.

use polyfish::ai::scoring::score_move;
use polyfish::moves::Move;
use polyfish::types::MoveType;
use polyfish::{Action, Game, TurnRotation};

const DEPTH: usize = 4;
const ROOT_WIDTH: usize = 16;
const WIDTH: usize = 8;
const CHILD_WIDTH: usize = 6;

pub(super) struct Completion {
    pub first: usize,
    pub starts: Vec<usize>,
    pub rest: Vec<Action>,
}

struct Node {
    game: Game,
    path: Vec<Action>,
    first: usize,
    rank: f32,
}

struct Candidate {
    index: usize,
    action: Action,
    rank: f32,
    key: String,
}

fn distance(a: i32, b: i32) -> i32 {
    (a % 11 - b % 11).abs().max((a / 11 - b / 11).abs())
}

fn unit_health(game: &Game, pov: i32, tile: i32) -> Option<f32> {
    game.state
        .tribes
        .get(&pov)?
        .units
        .iter()
        .find(|unit| unit.coords.idx == tile)
        .map(|unit| unit.health)
}

fn advance(game: &Game, action: &Action, pov: i32, own: usize) -> Option<Game> {
    let mut next = game.clone();
    drop(next.simulate(action, TurnRotation::SamePlayer).ok()?);
    (next.current_player_id() == pov && next.state.tribes.get(&pov)?.units.len() == own)
        .then_some(next)
}

fn actions(game: &Game, moves: &[Box<dyn Move>], tile: i32, width: usize) -> Vec<Candidate> {
    let mut candidates: Vec<_> = moves
        .iter()
        .enumerate()
        .filter_map(|(index, mv)| {
            let kind = mv.move_type();
            if !matches!(kind, MoveType::Step | MoveType::Attack) {
                return None;
            }
            let source = mv.source_idx().ok()? as i32;
            let target = mv.target_idx().ok()? as i32;
            let remaining = distance(target, tile);
            if remaining > 2 || (kind == MoveType::Step && distance(source, tile) > 5) {
                return None;
            }
            let rank = if target == tile { 200.0 } else { 0.0 } - 28.0 * remaining as f32
                + 0.35 * score_move(game, mv.as_ref());
            Some(Candidate {
                index,
                action: Action::from_move(mv.as_ref()).ok()?,
                rank,
                key: mv.serialize().to_string(),
            })
        })
        .collect();
    candidates.sort_unstable_by(|a, b| b.rank.total_cmp(&a.rank).then(a.key.cmp(&b.key)));
    candidates.truncate(width);
    candidates
}

fn tactical_score(game: &Game, pov: i32, tile: i32) -> f32 {
    let friendly = game.state.tribes[&pov]
        .units
        .iter()
        .map(|unit| unit.health)
        .sum::<f32>();
    let hostile = game
        .state
        .tribes
        .get(&(3 - pov))
        .into_iter()
        .flat_map(|tribe| &tribe.units)
        .filter(|unit| distance(unit.coords.idx, tile) <= 2)
        .map(|unit| unit.health)
        .sum::<f32>();
    friendly - hostile
}

fn finish(nodes: Vec<Node>, pov: i32, tile: i32) -> Option<Completion> {
    let mut completed: Vec<_> = nodes
        .into_iter()
        .filter_map(|node| {
            let hp = unit_health(&node.game, pov, tile)?;
            let score = tactical_score(&node.game, pov, tile) + 0.5 * hp;
            Some((node, score))
        })
        .collect();
    let (best, score) = completed
        .iter()
        .enumerate()
        .max_by(|(i, (_, a)), (j, (_, b))| a.total_cmp(b).then_with(|| j.cmp(i)))
        .map(|(i, (_, score))| (i, *score))?;
    let mut starts: Vec<_> = completed
        .iter()
        .filter(|(_, value)| *value >= score - 1.0)
        .map(|(node, _)| node.first)
        .collect();
    starts.sort_unstable();
    starts.dedup();
    let node = completed.swap_remove(best).0;
    Some(Completion {
        first: node.first,
        starts,
        rest: node.path.into_iter().skip(1).collect(),
    })
}

/// Prove that a short legal sequence reaches the tile without losing a friendly unit.
pub(super) fn find(view: &Game, moves: &[Box<dyn Move>], tile: i32) -> Option<Completion> {
    let pov = view.current_player_id();
    let own = view.state.tribes.get(&pov)?.units.len();
    if own == 0
        || unit_health(view, pov, tile).is_some()
        || moves
            .iter()
            .any(|mv| mv.move_type() == MoveType::Step && mv.target_idx() == Ok(tile as usize))
        || !view.state.tribes.get(&(3 - pov)).is_some_and(|enemy| {
            enemy
                .units
                .iter()
                .any(|unit| distance(unit.coords.idx, tile) <= 3)
        })
    {
        return None;
    }
    let mut beam = vec![Node {
        game: view.clone(),
        path: Vec::new(),
        first: 0,
        rank: 0.0,
    }];
    for depth in 0..DEPTH {
        let mut next = Vec::new();
        for node in beam {
            let children;
            let available = if depth == 0 {
                moves
            } else {
                children = node.game.legal_moves();
                &children
            };
            let width = if depth == 0 { ROOT_WIDTH } else { CHILD_WIDTH };
            for candidate in actions(&node.game, available, tile, width) {
                let Some(game) = advance(&node.game, &candidate.action, pov, own) else {
                    continue;
                };
                let mut path = node.path.clone();
                path.push(candidate.action);
                next.push(Node {
                    rank: candidate.rank + tactical_score(&game, pov, tile),
                    game,
                    path,
                    first: if depth == 0 {
                        candidate.index
                    } else {
                        node.first
                    },
                });
            }
        }
        if next
            .iter()
            .any(|node| unit_health(&node.game, pov, tile).is_some())
        {
            return finish(next, pov, tile);
        }
        next.sort_by(|a, b| b.rank.total_cmp(&a.rank));
        next.truncate(WIDTH);
        beam = next;
        if beam.is_empty() {
            break;
        }
    }
    None
}

/// Check the remaining hint against a fresh observation before committing its first move.
pub(super) fn still_completes<'a>(
    view: &Game,
    path: impl Iterator<Item = &'a Action>,
    tile: i32,
) -> bool {
    let pov = view.current_player_id();
    let own = view.state.tribes[&pov].units.len();
    let mut state = view.clone();
    for action in path {
        let Some(next) = advance(&state, action, pov, own) else {
            return false;
        };
        state = next;
    }
    unit_health(&state, pov, tile).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SeedEntry, seed_game};
    use polyfish::coords::Coords;
    use polyfish::research::{legal_actions, observation};
    use polyfish::types::{TerrainType, UnitType};

    #[test]
    fn setup_step_and_attack_are_legal_and_reach_a_contested_goal() {
        let mut game = seed_game(
            SeedEntry {
                seed: 90461186,
                tribes: None,
            },
            30,
        );
        game.state.settings._fow = false;
        let pov = game.current_player_id();
        for tile in game.state.tiles.values_mut() {
            tile.terrain_type = TerrainType::Field;
            tile.explorers.insert(pov);
            tile.explorers.insert(3 - pov);
            tile._unit_owner_id = None;
        }
        let friendly = &mut game.state.tribes.get_mut(&pov).unwrap().units[0];
        friendly.coords = Coords::from_index(60, 11);
        friendly.unit_type = UnitType::Rider;
        friendly.health = 10.0;
        let enemy = &mut game.state.tribes.get_mut(&(3 - pov)).unwrap().units[0];
        enemy.coords = Coords::from_index(63, 11);
        enemy.unit_type = UnitType::Warrior;
        enemy.health = 2.0;
        game.post_load();

        let target = 63;
        let view = observation(&game, pov);
        let mut moves = legal_actions(&game, &view);
        let result = find(&view, &moves, target).expect("a Dash route to the contested tile");
        let first = Action::from_move(moves[result.first].as_ref()).unwrap();
        assert!(result.starts.contains(&result.first));
        assert_eq!(moves[result.first].move_type(), MoveType::Step);
        assert_eq!(result.rest.len(), 1);
        moves.reverse();
        let reversed = find(&view, &moves, target).unwrap();
        assert_eq!(
            Action::from_move(moves[reversed.first].as_ref()).unwrap(),
            first
        );
        assert_eq!(unit_health(&game, pov, target), None);
        drop(game.play(&first).unwrap());
        assert!(still_completes(
            &observation(&game, pov),
            result.rest.iter(),
            target
        ));
        drop(game.play(&result.rest[0]).unwrap());
        assert!(unit_health(&game, pov, target).is_some());
    }
}
