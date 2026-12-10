use super::{capital_axis_range, get_squared_euclidean_distance, quadrants_per_side, select};
use crate::dotnet_rng::DotNetRandom;

type Draw = (i32, i32, i32);

fn next_index(rng: &mut DotNetRandom, calls: &mut Vec<Draw>, len: usize) -> usize {
    let result = rng.next_index(len);
    calls.push((0, len as i32, result as i32));
    result
}

fn next_range(rng: &mut DotNetRandom, calls: &mut Vec<Draw>, low: i32, high: i32) -> i32 {
    let result = rng.next_range(low, high);
    calls.push((low, high, result));
    result
}

fn original_select(
    size: i32,
    player_count: usize,
    rng: &mut DotNetRandom,
    calls: &mut Vec<Draw>,
) -> Vec<i32> {
    let mut capital_cells = Vec::new();
    let quads_per_side = quadrants_per_side(player_count);
    let quad_count = quads_per_side * quads_per_side;
    let quad_size = size / quads_per_side;

    let mut available_quads: Vec<i32> = (0..quad_count).collect();

    for _ in 0..player_count {
        if available_quads.is_empty() {
            break;
        }

        let q_idx = if capital_cells.is_empty() {
            next_index(rng, calls, available_quads.len())
        } else {
            let mut quads_with_dist = Vec::new();
            let mut max_min_dist = -1;

            for (idx, &quad) in available_quads.iter().enumerate() {
                let qx = quad % quads_per_side;
                let qy = quad / quads_per_side;
                let center_x = qx * quad_size + (quad_size / 2);
                let center_y = qy * quad_size + (quad_size / 2);
                let center_idx = center_y * size + center_x;

                let mut min_dist_to_capitals = i32::MAX;
                for &cap in &capital_cells {
                    min_dist_to_capitals = min_dist_to_capitals
                        .min(get_squared_euclidean_distance(center_idx, cap, size));
                }
                if min_dist_to_capitals > max_min_dist {
                    max_min_dist = min_dist_to_capitals;
                }
                quads_with_dist.push((idx, min_dist_to_capitals));
            }

            let threshold = (max_min_dist as f32 * 0.5) as i32;
            let candidates: Vec<usize> = quads_with_dist
                .into_iter()
                .filter(|&(_, dist)| dist >= threshold)
                .map(|(idx, _)| idx)
                .collect();

            candidates[next_index(rng, calls, candidates.len())]
        };

        let quad = available_quads.remove(q_idx);

        let qx = quad % quads_per_side;
        let qy = quad / quads_per_side;

        let x_range = capital_axis_range(qx, quad_size, size);
        let y_range = capital_axis_range(qy, quad_size, size);
        let cx = next_range(rng, calls, x_range.start, x_range.end);
        let cy = next_range(rng, calls, y_range.start, y_range.end);
        let chosen = cy * size + cx;

        capital_cells.push(chosen);
    }

    capital_cells
}

#[test]
fn preserves_original_capitals_and_rng_trace() {
    let seeds = (-256..256).chain([i32::MIN, i32::MAX]);
    for seed in seeds {
        for map_size in [
            crate::MapSize::Tiny,
            crate::MapSize::Small,
            crate::MapSize::Normal,
            crate::MapSize::Large,
            crate::MapSize::Huge,
            crate::MapSize::Massive,
        ] {
            let size = map_size.get_size();
            for players in 0..=20 {
                let mut original_rng = DotNetRandom::new(seed);
                let mut rng = original_rng.clone();
                let mut original_calls = Vec::new();
                let mut calls = Vec::new();
                let expected =
                    original_select(size, players, &mut original_rng, &mut original_calls);
                let actual = select(size, players, &mut |low, high| {
                    next_range(&mut rng, &mut calls, low, high)
                });
                assert_eq!(actual, expected, "{map_size:?} {players} {seed}");
                assert_eq!(calls, original_calls, "{map_size:?} {players} {seed}");
                assert_eq!(rng, original_rng, "{map_size:?} {players} {seed}");
            }
        }
    }
}

#[test]
fn integer_threshold_matches_original_float_for_all_bounded_scores() {
    let edge = crate::MapSize::Massive.get_size() - 1;
    for score in -1..=2 * edge * edge {
        assert_eq!(score / 2, (score as f32 * 0.5) as i32);
    }
}
