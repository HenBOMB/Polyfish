use super::MapBelief;
use crate::{GameState, functions::get_chebyshev_distance};

const BELIEF_POOL: usize = 8;

impl MapBelief {
    /// Keep the belief-ranked shortlist, then rank by current scout distance.
    pub fn top_neutral_sites(&self, state: &GameState, max_sites: usize) -> Vec<i32> {
        let size = self.size;
        let Some(tribe) = state.tribes.get(&self.observer) else {
            return Vec::new();
        };
        let anchors: Vec<i32> = if tribe.units.is_empty() {
            tribe.cities.iter().map(|c| c.idx).collect()
        } else {
            tribe.units.iter().map(|u| u.coords.idx).collect()
        };
        if !state.settings._fow || anchors.is_empty() || size <= 0 {
            return Vec::new();
        }

        let dist = |idx: i32| {
            anchors
                .iter()
                .map(|&a| get_chebyshev_distance(a, idx, size))
                .min()
                .unwrap_or(i32::MAX)
        };

        // Stage 1 — belief PRUNES: keep only the sites the generator's own
        // constraints most support.
        let mut pool: Vec<i32> = (0..size * size)
            .filter(|&idx| {
                state
                    .tiles
                    .get(&idx)
                    .is_some_and(|tile| !tile.explorers.contains(&self.observer))
                    && self.p_village(idx) > 0.0
            })
            .collect();
        pool.sort_by(|&a, &b| {
            self.p_village(b)
                .total_cmp(&self.p_village(a))
                .then(a.cmp(&b))
        });
        pool.truncate(BELIEF_POOL.max(max_sites));

        // Stage 2 — distance DECIDES: nearest first, exactly as the legacy
        // picker ordered, because the scout has to walk there.
        pool.sort_by_key(|&idx| (dist(idx), idx));

        let (mut cx, mut cy) = (0i32, 0i32);
        for &a in &anchors {
            cx += a % size;
            cy += a / size;
        }
        cx /= anchors.len() as i32;
        cy /= anchors.len() as i32;
        let quadrant = |idx: i32| ((idx % size > cx) as u8) * 2 + ((idx / size > cy) as u8);

        let mut picks: Vec<i32> = Vec::new();
        let mut used_quads = std::collections::HashSet::new();
        for pass in 0..2 {
            for &idx in &pool {
                if picks.len() >= max_sites {
                    break;
                }
                if picks.contains(&idx)
                    || picks.iter().any(|&p| {
                        get_chebyshev_distance(p, idx, size)
                            < state.settings.mapgen_profile.settlement_spacing(false)
                    })
                {
                    continue;
                }
                if pass == 0 && used_quads.contains(&quadrant(idx)) {
                    continue;
                }
                used_quads.insert(quadrant(idx));
                picks.push(idx);
            }
        }

        picks
    }
}
