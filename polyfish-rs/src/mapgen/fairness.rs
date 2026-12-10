use super::GenTile;
use crate::{TerrainType, functions::get_square_indices};

fn shuffle<S>(candidates: &mut [i32], mut state: S, draw: &impl Fn(S, usize) -> (S, usize)) -> S {
    let mut slot = 0;
    while slot < candidates.len() {
        let (next, a) = draw(state, candidates.len());
        let (next, b) = draw(next, candidates.len());
        state = next;
        candidates.swap(a, b);
        slot += 1;
    }
    state
}

pub(super) fn inject<S>(
    map: &mut [GenTile],
    center: i32,
    width: i32,
    mut score: i32,
    max_score: i32,
    terrain: TerrainType,
    state: S,
    draw: &impl Fn(S, usize) -> (S, usize),
    make_tag: &impl Fn() -> String,
) -> S {
    let mut candidates = get_square_indices(center, 2, width);
    let state = shuffle(&mut candidates, state, draw);
    let mut slot = 0;
    while slot < candidates.len() {
        if score + 4 >= max_score {
            break;
        }
        let tile = &mut map[candidates[slot] as usize];
        if tile.above.is_none() && tile.terrain_type == terrain {
            tile.above = Some(make_tag());
            score += 2;
        }
        slot += 1;
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn shuffles_before_writing_and_stops_at_the_score_threshold() {
        let mut map: Vec<_> = (0..81).map(GenTile::new).collect();
        for tile in &mut map {
            tile.terrain_type = TerrainType::Field;
        }
        map[0].above = Some("village".to_string());
        map[1].terrain_type = TerrainType::Forest;
        let draws = Cell::new(0);
        let tags = Cell::new(0);
        let final_draws = inject(
            &mut map,
            20,
            9,
            0,
            7,
            TerrainType::Field,
            0,
            &|draw_count, len| {
                assert_eq!(len, 25);
                assert_eq!(tags.get(), 0);
                assert_eq!(draw_count, draws.get());
                draws.set(draw_count + 1);
                (draw_count + 1, 0)
            },
            &|| {
                assert_eq!(draws.get(), 50);
                tags.set(tags.get() + 1);
                "fruit".to_string()
            },
        );
        assert_eq!(final_draws, 50);
        assert_eq!(tags.get(), 2);
        assert_eq!(map[0].above.as_deref(), Some("village"));
        assert_eq!(map[1].above, None);
        assert_eq!(map[2].above.as_deref(), Some("fruit"));
        assert_eq!(map[3].above.as_deref(), Some("fruit"));
        assert!(map[4..].iter().all(|tile| tile.above.is_none()));
    }
}
