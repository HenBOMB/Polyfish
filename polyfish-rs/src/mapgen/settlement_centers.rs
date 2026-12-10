use super::village_placement;

pub(super) fn collect(tile_count: i32, settlements: &[i32]) -> Vec<i32> {
    village_placement::collect(tile_count, |index| settlements[index as usize] > 0)
}

#[cfg(test)]
mod tests {
    use super::collect;

    #[test]
    fn matches_generator_filter_in_order() {
        let statuses = [i32::MIN, -1, 0, 2, 1, 0, 3, 0, i32::MAX];
        let board: Vec<_> = (0..900).map(|pos| statuses[pos % statuses.len()]).collect();
        for tile_count in [-1, 0, 1, 3, 4, 5, 6, 8, 9, 121, 900] {
            let original: Vec<_> = (0..tile_count)
                .filter(|&index| board[index as usize] > 0)
                .collect();
            assert_eq!(collect(tile_count, &board), original);
        }
    }
}
