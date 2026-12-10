pub(super) fn collect(tile_count: i32, keep: impl Fn(i32) -> bool) -> Vec<i32> {
    let mut candidates = Vec::new();
    let mut index = 0;
    while index < tile_count {
        if keep(index) {
            candidates.push(index);
        }
        index += 1;
    }
    candidates
}

#[cfg(test)]
pub(super) fn place(
    mut candidates: Vec<i32>,
    draw: &mut impl FnMut(usize) -> usize,
    mark: &mut impl FnMut(i32),
    prune: impl Fn(Vec<i32>, i32) -> Vec<i32>,
    finish: &mut impl FnMut(i32),
) {
    while !candidates.is_empty() {
        let selected = candidates[draw(candidates.len())];
        mark(selected);
        candidates = prune(candidates, selected);
        finish(selected);
    }
}

#[cfg(test)]
mod tests {
    use super::{collect, place};
    use std::cell::RefCell;

    #[test]
    fn row_major_candidates_match_standard_filter() {
        for tile_count in [-1, 0, 1, 11, 900] {
            let accepted = |index: i32| index % 5 == 0 || index % 3 == 2;
            let expected = (0..tile_count).filter(|&index| accepted(index)).collect::<Vec<_>>();
            assert_eq!(collect(tile_count, accepted), expected);
        }
    }

    #[test]
    fn placement_preserves_effect_order_and_draw_bounds() {
        for candidates in [vec![], vec![2], vec![0, 1, 3, 5, 8]] {
            let events = RefCell::new(Vec::new());
            let mut original = candidates.clone();
            let mut expected = Vec::new();
            while !original.is_empty() {
                expected.push(("draw", original.len() as i32));
                let selected = original[original.len() / 2];
                expected.push(("mark", selected));
                original.retain(|candidate| (candidate - selected).abs() >= 2);
                expected.push(("prune", selected));
                expected.push(("finish", selected));
            }
            place(
                candidates,
                &mut |len| {
                    events.borrow_mut().push(("draw", len as i32));
                    len / 2
                },
                &mut |selected| events.borrow_mut().push(("mark", selected)),
                |mut candidates, selected| {
                    candidates.retain(|candidate| (candidate - selected).abs() >= 2);
                    events.borrow_mut().push(("prune", selected));
                    candidates
                },
                &mut |selected| events.borrow_mut().push(("finish", selected)),
            );
            assert_eq!(events.into_inner(), expected);
        }
    }
}
