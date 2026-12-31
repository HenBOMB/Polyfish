use super::*;
use polyfish::functions::is_tile_explored;

#[derive(Default)]
pub(super) struct Tracking {
    pub deconflict: bool,
    pub measure: bool,
    pub stop_after_turn: bool,
    previous: Option<Vec<Order>>,
}

fn footprints(before: &Game, seat: i32, orders: &[Order]) -> Vec<Vec<i32>> {
    orders
        .iter()
        .map(|&Order(kind, source, target)| {
            if kind != 2 {
                return vec![];
            }
            let mut area: Vec<_> = orders::undiscovered(before, seat, source, target).collect();
            area.sort_unstable();
            area
        })
        .collect()
}

impl Tracking {
    pub(super) fn repair(
        &mut self,
        view: &Game,
        d: &Decision,
        scores: &[f32],
        selected: &mut Vec<usize>,
    ) {
        let old = self.measure.then(|| selected.clone());
        explore_assignment::repair(view, &d.candidates, &d.legal, scores, selected);
        self.previous = old
            .filter(|prior| prior != selected)
            .map(|prior| prior.into_iter().map(|i| d.candidates[i]).collect());
    }

    pub(super) fn grade(&mut self, p: &Portfolio, after: &Game) -> Value {
        let pov = p.trace.seat;
        let old = self.previous.take();
        let original = old.as_deref().unwrap_or(&p.orders);
        let targets = footprints(&p.before, pov, &p.orders);
        let original_targets = if old.is_some() {
            footprints(&p.before, pov, original)
        } else {
            targets.clone()
        };
        let mut revealed: Vec<_> = after
            .state
            .tiles
            .keys()
            .copied()
            .filter(|&i| {
                is_tile_explored(&after.state, i, pov) && !is_tile_explored(&p.before.state, i, pov)
            })
            .collect();
        revealed.sort_unstable();
        let victory = is_game_over(&after.state) && result_of(after, pov).0 == 1.;
        json!({"targets":targets,"original_targets":original_targets,
            "original_orders":old,"revealed":revealed,"victory":victory})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn measurement_cannot_change_play_or_opponent() {
        let run = |measure, deconflict| {
            let mut b = Board::new(
                SeedEntry {
                    seed: 99100000,
                    tribes: None,
                },
                30,
                Some(2),
                MapSize::Tiny,
                ModeType::Might,
                FixedPolicy::Strategist,
                false,
                true,
            );
            b.exploration.measure = measure;
            b.exploration.deconflict = deconflict;
            b.turn_details = Some(vec![]);
            b.advance_opponent().unwrap();
            let start = json!(b.game.state);
            b.prepare(false).unwrap();
            let chosen = b.teacher_selection().unwrap();
            b.execute_turn(chosen).unwrap();
            (
                start,
                json!(b.game.state),
                b.turn_details.unwrap().remove(0),
            )
        };
        let (initial, plain, grade) = run(false, false);
        let (opponent, measured, mut audited) = run(true, false);
        assert_eq!(initial, opponent);
        assert_eq!(plain, measured);
        let fog = audited.as_object_mut().unwrap().remove("fog").unwrap();
        assert_eq!(grade, audited);
        assert_eq!(fog["original_targets"], fog["targets"]);
        assert_eq!(fog["victory"], false);
        assert_eq!(initial, run(true, true).0);
    }
}
