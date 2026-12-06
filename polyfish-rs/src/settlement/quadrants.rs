/// Exact support of capital placement per quadrant, replicating the mapgen
/// quadrant path (Drylands/Lakes/Archipelago/WaterWorld). Indexed by quad.
/// Verified against the generator by `capital_support_matches_generator_*`.
pub fn capital_support_by_quad(size: i32, player_count: usize) -> Vec<Vec<i32>> {
    let quad_count: i32 = if player_count <= 4 {
        4
    } else if player_count <= 9 {
        9
    } else {
        16
    };
    let quads_per_side = (quad_count as f32).sqrt() as i32;
    let quad_size = size / quads_per_side;
    let margin = 2;
    let mut quads = Vec::with_capacity(quad_count as usize);
    for quad in 0..quad_count {
        let qx = quad % quads_per_side;
        let qy = quad / quads_per_side;
        let start_x = (qx * quad_size + margin).min(size - 3);
        let end_x = ((qx + 1) * quad_size - margin)
            .max(start_x + 1)
            .min(size - 2);
        let start_y = (qy * quad_size + margin).min(size - 3);
        let end_y = ((qy + 1) * quad_size - margin)
            .max(start_y + 1)
            .min(size - 2);
        let mut cells = Vec::new();
        for y in start_y..end_y {
            for x in start_x..end_x {
                cells.push(y * size + x);
            }
        }
        quads.push(cells);
    }
    quads
}

/// Which quadrant's support box contains `idx`, if any.
pub fn quad_of(idx: i32, support: &[Vec<i32>]) -> Option<usize> {
    support.iter().position(|cells| cells.contains(&idx))
}
