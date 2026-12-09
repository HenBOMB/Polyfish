pub(super) fn corners(size: i32) -> [i32; 4] {
    [0, size - 1, size * (size - 1), size * size - 1]
}
