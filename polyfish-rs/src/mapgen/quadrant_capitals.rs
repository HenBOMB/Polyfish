use crate::functions::get_squared_euclidean_distance;

use super::{capital_axis_range, quadrants_per_side};

pub(super) fn select(
    size: i32,
    player_count: usize,
    draw: &mut impl FnMut(i32, i32) -> i32,
) -> Vec<i32> {
    let quads_per_side = quadrants_per_side(player_count);
    let quad_count = quads_per_side * quads_per_side;
    let quad_size = size / quads_per_side;
    let mut used = [false; 16];
    let mut capital_cells = Vec::new();
    while capital_cells.len() < player_count && capital_cells.len() < quad_count as usize {
        let quad = if capital_cells.is_empty() {
            draw(0, quad_count)
        } else {
            let candidates = candidates(size, quads_per_side, quad_size, &used, &capital_cells);
            candidates[draw(0, candidates.len() as i32) as usize]
        };
        used[quad as usize] = true;

        let qx = quad % quads_per_side;
        let qy = quad / quads_per_side;
        let x_range = capital_axis_range(qx, quad_size, size);
        let y_range = capital_axis_range(qy, quad_size, size);
        let cx = draw(x_range.start, x_range.end);
        let cy = draw(y_range.start, y_range.end);
        let chosen = cy * size + cx;
        capital_cells.push(chosen);
    }
    capital_cells
}

fn candidates(
    size: i32,
    quads_per_side: i32,
    quad_size: i32,
    used: &[bool; 16],
    capital_cells: &[i32],
) -> Vec<i32> {
    let quad_count = quads_per_side * quads_per_side;
    let mut scores = Vec::new();
    let mut max_min_dist = -1;
    let mut quad = 0;
    while quad < quad_count {
        if !used[quad as usize] {
            let qx = quad % quads_per_side;
            let qy = quad / quads_per_side;
            let center_x = qx * quad_size + (quad_size / 2);
            let center_y = qy * quad_size + (quad_size / 2);
            let center_idx = center_y * size + center_x;
            let mut min_dist = i32::MAX;
            let mut i = 0;
            while i < capital_cells.len() {
                min_dist = min_dist.min(get_squared_euclidean_distance(
                    center_idx,
                    capital_cells[i],
                    size,
                ));
                i += 1;
            }
            max_min_dist = max_min_dist.max(min_dist);
            scores.push((quad, min_dist));
        }
        quad += 1;
    }

    // Board distances are small enough that halving before truncation is exact.
    filter_candidates(scores, max_min_dist / 2)
}

fn filter_candidates(scores: Vec<(i32, i32)>, threshold: i32) -> Vec<i32> {
    let mut eligible = Vec::new();
    let mut i = 0;
    while i < scores.len() {
        let (quad, dist) = scores[i];
        if dist >= threshold {
            eligible.push(quad);
        }
        i += 1;
    }
    eligible
}

#[cfg(test)]
#[path = "quadrant_capitals_tests.rs"]
mod tests;
