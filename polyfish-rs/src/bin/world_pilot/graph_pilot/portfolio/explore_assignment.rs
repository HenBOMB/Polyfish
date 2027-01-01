use super::orders::{self, EXPLORE, Order};
use polyfish::Game;
use polyfish::moves::Move;

fn schedulable(areas: &[Vec<i32>]) -> bool {
    let mut remaining: Vec<_> = (0..areas.len()).collect();
    // The last Step needs a tile private to it. Removing any such Step preserves feasibility.
    while !remaining.is_empty() {
        let Some(last) = remaining.iter().position(|&i| {
            areas[i].iter().any(|tile| {
                remaining
                    .iter()
                    .all(|&j| i == j || !areas[j].contains(tile))
            })
        }) else {
            return false;
        };
        remaining.swap_remove(last);
    }
    true
}

pub(super) fn repair(
    view: &Game,
    candidates: &[Order],
    legal: &[Box<dyn Move>],
    scores: &[f32],
    selected: &mut Vec<usize>,
) {
    if selected
        .iter()
        .filter(|&&i| candidates[i].0 == EXPLORE)
        .count()
        < 2
    {
        return;
    }
    let mut areas = Vec::new();
    let mut accepts = |Order(_, source, target)| {
        areas.push(orders::undiscovered(view, view.current_player_id(), source, target).collect());
        if schedulable(&areas) {
            return true;
        }
        areas.pop();
        false
    };
    let limit = selected.len();
    selected.retain(|&i| candidates[i].0 != EXPLORE || accepts(candidates[i]));
    if selected.len() == limit {
        return;
    }

    // Reuse the teacher's per-unit score threshold and deterministic tie break.
    let mut available: Vec<_> = (0..candidates.len())
        .filter(|&i| candidates[i].0 == EXPLORE)
        .collect();
    while selected.len() < limit {
        available.retain(|&i| {
            selected
                .iter()
                .all(|&j| candidates[i].compatible(candidates[j]))
        });
        let alternatives: Vec<_> = available.iter().map(|&i| candidates[i]).collect();
        let Some(&best) = orders::teacher_plan(&alternatives, legal, scores, None, 1, &[]).first()
        else {
            break;
        };
        let index = available.remove(best);
        if accepts(candidates[index]) {
            let slot = selected
                .iter()
                .position(|&i| candidates[i].technology().is_some())
                .unwrap_or(selected.len());
            selected.insert(slot, index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use orders::CAPTURE;
    use polyfish::moves::StepMove;
    use polyfish::states::TileState;
    use polyfish::types::TechnologyType;

    #[test]
    fn nested_and_partially_overlapping_reveals_work_in_either_priority_order() {
        assert!(schedulable(&[vec![1, 2, 3], vec![1, 2], vec![1]]));
        assert!(schedulable(&[vec![1], vec![1, 2], vec![1, 2, 3]]));
        assert!(schedulable(&[vec![1, 2], vec![2, 3], vec![3, 4]]));
    }

    #[test]
    fn distinct_areas_with_no_possible_last_reveal_conflict() {
        assert!(!schedulable(&[vec![1, 2], vec![2, 3], vec![1, 3], vec![4]]));
        assert!(!schedulable(&[vec![1], vec![2], vec![1, 2]]));
    }

    fn fixture() -> Game {
        let mut game = Game::new();
        game.state.settings.size = 7;
        game.state.settings.current_player_turn_id = 1;
        game.state.settings._fow = true;
        game.state.tribes.clear();
        game.state.tiles = Default::default();
        for tile in 0..49 {
            game.state.tiles.insert(
                tile,
                TileState {
                    explorers: (![24, 48].contains(&tile))
                        .then_some(1)
                        .into_iter()
                        .collect(),
                    ..TileState::default()
                },
            );
        }
        game
    }

    #[test]
    fn duplicate_reveal_is_replaced_without_spending_protected_units_or_funding() {
        let candidates = [
            Order(EXPLORE, 9, 16),
            Order(EXPLORE, 10, 17),
            Order(CAPTURE, 39, 39),
            Order::for_technology(TechnologyType::Organization),
            Order(EXPLORE, 39, 47),
            Order(EXPLORE, 10, 18),
            Order(EXPLORE, 46, 47),
        ];
        let legal: Vec<Box<dyn Move>> = [(39, 47), (10, 18), (46, 47)]
            .into_iter()
            .map(|(s, t)| Box::new(StepMove::new(s, t)) as Box<dyn Move>)
            .collect();
        let mut selected = vec![0, 1, 2, 3];
        repair(
            &fixture(),
            &candidates,
            &legal,
            &[9., 8., 7.],
            &mut selected,
        );
        assert_eq!(selected, [0, 2, 6, 3]);
    }

    #[test]
    fn no_eligible_replacement_shortens_only_the_conflicting_plan() {
        let candidates = [
            Order(EXPLORE, 9, 16),
            Order(EXPLORE, 10, 17),
            Order(EXPLORE, 46, 47),
        ];
        let legal: Vec<Box<dyn Move>> = vec![Box::new(StepMove::new(46, 47))];
        let mut selected = vec![1, 0];
        repair(&fixture(), &candidates, &legal, &[0.], &mut selected);
        assert_eq!(selected, [1]);
        let mut compatible = vec![1, 2];
        repair(&fixture(), &candidates, &legal, &[0.], &mut compatible);
        assert_eq!(compatible, [1, 2]);
    }
}
