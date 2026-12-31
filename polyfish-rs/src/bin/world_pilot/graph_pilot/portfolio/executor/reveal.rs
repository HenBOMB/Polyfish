use super::*;
use catalog::{Opportunities, Row};

#[derive(Default)]
pub(super) struct Stats {
    boards: usize,
    terminal: usize,
    archived: usize,
    projected: usize,
    top_tier: usize,
    first: usize,
    promoted: usize,
}

impl Stats {
    pub fn report(&self) -> Value {
        json!({
            "boards": self.boards,
            "terminal_boards": self.terminal,
            "archived_boards": self.archived,
            "projected_boards": self.projected,
            "top_tier_boards": self.top_tier,
            "first_boards": self.first,
            "promoted_boards": self.promoted,
        })
    }

    pub fn merge(
        &mut self,
        input: &Input,
        lines: &mut Vec<Line>,
        saved: Vec<(Line, u32)>,
        budget: usize,
        width: usize,
    ) {
        self.boards += 1;
        let Some(open) = &input.reveal else { return };
        if let Some(win) = open.win {
            self.terminal += 1;
            *lines = vec![Line {
                ids: vec![win],
                key: 0,
                total: 0.,
                prefix: 1,
                partial: 0.,
            }];
            return;
        }
        if saved.is_empty() {
            return;
        }
        self.archived += 1;
        let baseline = lines[0].key;
        let mut candidates = Vec::new();
        for (mut line, done) in saved {
            if let Some(key) = estimate(input, open, &line, done) {
                line.key = key;
                candidates.push(line);
            }
        }
        if candidates.is_empty() {
            return;
        }
        self.projected += 1;
        candidates.sort_by(|l, r| r.key.cmp(&l.key).then_with(|| r.total.total_cmp(&l.total)));
        let mut accepted = Vec::new();
        for line in candidates {
            let end = line.ids.last();
            if accepted.iter().any(|other: &Line| other.ids.last() == end) {
                continue;
            }
            accepted.push(line);
            if accepted.len() == budget {
                break;
            }
        }
        let best = accepted[0].key;
        self.promoted += usize::from(best > baseline);
        lines.retain(|l| !accepted.iter().any(|p| p.ids == l.ids));
        for line in accepted.into_iter().rev() {
            // Preserve a regular leader on ties and make room for the readout in a full tier.
            let mut at = lines.partition_point(|p| p.key > line.key);
            if line.key == baseline && lines.first().is_some_and(|p| p.key == baseline) {
                at = 1;
            }
            lines.insert(at, line);
        }
        lines.truncate(width);
        self.top_tier += usize::from(best >= baseline);
        self.first += usize::from(ends_in_exploration(input, open, &lines[0]));
    }
}

fn ends_in_exploration(input: &Input, open: &Opportunities, line: &Line) -> bool {
    let r = &input.rows[*line.ids.last().unwrap()];
    r[48] == 2. && r[62] > 0. && r[52] as u32 & open.explore != 0
}

#[derive(Clone, Copy, Default)]
struct Remaining {
    occupied: u128,
    revealed: u128,
    stars: i32,
    reserve: i32,
    route: u32,
    researched: bool,
    setup: u32,
    done: u32,
    captured: bool,
    combat: bool,
}

fn tile(index: usize) -> u128 {
    if index < 121 { 1u128 << index } else { 0 }
}

impl Remaining {
    fn apply(mut self, r: &Row, open: &Opportunities, held: u32) -> Option<Self> {
        let kind = r[48] as usize;
        let src = tile(r[49] as usize);
        let dst = tile(r[50] as usize);
        let cost = (10. * r[23]).round() as i32;
        let gain = r[52] as u32;
        // Reserve both ends of a move, including a possible combat advance.
        let cells = match kind {
            1 | 2 if src != 0 && dst != 0 => src | dst,
            3 | 5 if src != 0 => src,
            6 | 7 if dst != 0 && r[24] <= 0. => dst,
            8 if !self.researched && !self.captured => 0,
            _ => return None,
        };
        if self.occupied & cells != 0 || r[53] as u32 & held != 0 || cost > self.stars {
            return None;
        }
        if kind == 2 && r[62] > 0. {
            let mask = gain & open.explore;
            if mask.count_ones() != 1 {
                return None;
            }
            let fog = open.fog[mask.trailing_zeros() as usize];
            if fog & !self.revealed == 0 {
                return None;
            }
            self.revealed |= fog;
        }
        if kind == 1 {
            // Splash and retaliation make additional combat uncertain.
            if self.combat {
                return None;
            }
            self.combat = true;
        }
        if kind == 8 {
            self.researched = true;
            if r[63] > 0. {
                self.route += 1;
                self.reserve -= cost;
            }
        }
        self.captured |= kind == 3;
        self.occupied |= cells;
        self.stars -= cost.max(0);
        self.setup |= r[55] as u32;
        self.done = (self.done & !(r[53] as u32)) | gain;
        Some(self)
    }

    fn key(&self, held: u32) -> u32 {
        exact::priority(
            self.done,
            held,
            self.setup,
            self.stars,
            self.reserve,
            self.route,
        )
    }
}

// This is a joint opportunity estimate. Only the closed prefix can reach the executor.
fn estimate(input: &Input, open: &Opportunities, line: &Line, done: u32) -> Option<u32> {
    let [initial, held, budget, stars] = input.goals;
    let mut state = Remaining {
        stars: stars as i32,
        reserve: budget as i32,
        done: initial,
        ..Default::default()
    };
    for &id in &line.ids {
        if id >= input.real {
            return None;
        }
        state = state.apply(&input.rows[id], open, held)?;
    }
    if done != state.done || done & held != held || done & open.explore == 0 {
        return None;
    }
    let overlap = (input.rows[*line.ids.last()?][61] as u32) << 21;
    let mut key = line.key;
    loop {
        let mut best = None;
        for &idx in &open.actions {
            let row = &input.rows[idx];
            if row[52] as u32 & !state.done == 0 || row[53] as u32 & state.done != 0 {
                continue;
            }
            let Some(after) = state.apply(row, open, held) else {
                continue;
            };
            let score = after.key(held).saturating_sub(overlap);
            if score > key {
                key = score;
                best = Some(after);
            }
        }
        let Some(next) = best else { break };
        state = next;
    }
    (state.done != done).then_some(key)
}

#[cfg(test)]
#[path = "reveal_tests.rs"]
mod tests;
