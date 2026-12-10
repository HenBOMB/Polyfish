const MARGIN: i32 = 2;

pub(crate) fn capital_axis_start(quadrant: i32, quad_size: i32, size: i32) -> i32 {
    let inset_start = quadrant * quad_size + MARGIN;
    let latest_start = size - 3;
    if inset_start < latest_start {
        inset_start
    } else {
        latest_start
    }
}

pub(crate) fn capital_axis_end(quadrant: i32, quad_size: i32, size: i32, start: i32) -> i32 {
    let inset_end = (quadrant + 1) * quad_size - MARGIN;
    let earliest_end = start + 1;
    let end = if inset_end > earliest_end {
        inset_end
    } else {
        earliest_end
    };
    let latest_end = size - 2;
    if end < latest_end { end } else { latest_end }
}
