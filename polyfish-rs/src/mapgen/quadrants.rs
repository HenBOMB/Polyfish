pub(crate) fn quadrants_per_side(player_count: usize) -> i32 {
    if player_count < 5 {
        2
    } else if player_count < 10 {
        3
    } else {
        4
    }
}
