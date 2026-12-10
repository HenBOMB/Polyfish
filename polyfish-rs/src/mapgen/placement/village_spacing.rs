pub fn required_spacing(relaxed: bool, capital: bool) -> i32 {
    if relaxed && !capital { 2 } else { 3 }
}

pub fn blocks_village_at_distance(distance: i32, relaxed: bool, capital: bool) -> bool {
    distance < required_spacing(relaxed, capital)
}
