pub(crate) fn rotated_tile_index(index: i32, tile_count: i32) -> i32 {
    tile_count - 1 - index
}

#[cfg(test)]
mod tests {
    use super::rotated_tile_index;

    #[test]
    fn rotation_reverses_both_axes_and_is_its_own_inverse() {
        for width in 1..=30 {
            let tile_count = width * width;
            for index in 0..tile_count {
                let opposite = rotated_tile_index(index, tile_count);
                assert!((0..tile_count).contains(&opposite));
                assert_eq!(opposite % width, width - 1 - index % width);
                assert_eq!(opposite / width, width - 1 - index / width);
                assert_eq!(rotated_tile_index(opposite, tile_count), index);
                assert_eq!(opposite == index, 2 * index + 1 == tile_count);
            }
        }
    }
}
