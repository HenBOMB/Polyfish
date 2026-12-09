/// Check if a coordinate is inside a square map.
pub fn is_in_bounds(x: i32, y: i32, size: i32) -> bool {
    x >= 0 && x < size && y >= 0 && y < size
}
