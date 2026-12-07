use super::analysis::Analysis;
use crate::settings::get_unit_setting;
use crate::types::{SkillType, UnitType};

#[derive(Clone, Default)]
struct Composition {
    counts: Vec<(UnitType, u16)>,
    totals: [u32; 3],
}

impl Composition {
    fn clear(&mut self) {
        self.counts.clear();
        self.totals = [0; 3];
    }

    fn add(&mut self, kind: UnitType) {
        let unit = get_unit_setting(kind);
        self.totals[0] += 1;
        if unit.attack > 0.0 && !unit.skills.contains(&SkillType::Water) {
            self.totals[1] += u32::from(unit.range == 1 && unit.movement > 1);
            self.totals[2] += u32::from(unit.range > 1);
        }
        if let Some((_, count)) = self.counts.iter_mut().find(|(old, _)| *old == kind) {
            *count += 1;
        } else {
            self.counts.push((kind, 1));
        }
    }

    fn merge_peak(&mut self, other: &Self) {
        for i in 0..3 {
            self.totals[i] = self.totals[i].max(other.totals[i]);
        }
        for &(kind, count) in &other.counts {
            if let Some((_, old)) = self.counts.iter_mut().find(|(old, _)| *old == kind) {
                *old = (*old).max(count);
            } else {
                self.counts.push((kind, count));
            }
        }
    }

    fn totals(&self) -> [u32; 3] {
        self.totals
    }
}

#[derive(Clone, Default)]
struct Turn {
    turn: i32,
    global: Composition,
    local: Vec<(usize, Composition)>,
}

#[derive(Clone, Default)]
struct Opponent {
    id: i32,
    turns: Vec<Turn>,
    totals: [u32; 3],
}

#[derive(Clone, Default)]
pub(super) struct Pressure {
    opponents: Vec<Opponent>,
    player: i32,
    turn: Option<i32>,
    scratch: Vec<(i32, Composition)>,
}

impl Pressure {
    pub fn observe(&mut self, analysis: &Analysis, turn: i32) {
        if self.player != analysis.player || self.turn.is_some_and(|old| turn < old) {
            self.opponents.clear();
        }
        self.player = analysis.player;
        self.turn = Some(turn);
        for opponent in &mut self.opponents {
            opponent.turns.retain(|sample| turn - sample.turn < 8);
        }
        self.opponents.retain(|opponent| !opponent.turns.is_empty());
        for (_, composition) in &mut self.scratch {
            composition.clear();
        }
        for &idx in &analysis.enemies {
            let Some(unit) = analysis.cells[idx].unit else {
                continue;
            };
            self.scratch_add(unit.owner, unit.kind);
        }
        for index in 0..self.scratch.len() {
            let id = self.scratch[index].0;
            if self.scratch[index].1.totals[0] == 0 {
                continue;
            }
            self.sample(id, turn);
            let opponent = self
                .opponents
                .iter_mut()
                .find(|opponent| opponent.id == id)
                .unwrap();
            opponent
                .turns
                .last_mut()
                .unwrap()
                .global
                .merge_peak(&self.scratch[index].1);
        }
        for opponent in &mut self.opponents {
            opponent.totals = [0; 3];
            for sample in &opponent.turns {
                for i in 0..3 {
                    opponent.totals[i] +=
                        sample.global.totals[i] * (8 - (turn - sample.turn)) as u32;
                }
            }
        }
    }

    fn scratch_add(&mut self, id: i32, kind: UnitType) {
        let index = self
            .scratch
            .iter()
            .position(|(old, _)| *old == id)
            .unwrap_or_else(|| {
                self.scratch.push((id, Composition::default()));
                self.scratch.len() - 1
            });
        self.scratch[index].1.add(kind);
    }

    fn sample(&mut self, id: i32, turn: i32) -> &mut Turn {
        let position = self.opponents.iter().position(|opponent| opponent.id == id);
        let position = position.unwrap_or_else(|| {
            self.opponents.push(Opponent {
                id,
                ..Default::default()
            });
            self.opponents.len() - 1
        });
        let opponent = &mut self.opponents[position];
        if opponent
            .turns
            .last()
            .is_none_or(|sample| sample.turn != turn)
        {
            opponent.turns.push(Turn {
                turn,
                ..Default::default()
            });
        }
        opponent.turns.last_mut().unwrap()
    }

    pub fn record_city(&mut self, analysis: &Analysis, source: usize, nearby: &[usize]) {
        let Some(turn) = self.turn else { return };
        for (_, composition) in &mut self.scratch {
            composition.clear();
        }
        for &idx in nearby {
            let unit = analysis.cells[idx].unit.unwrap();
            self.scratch_add(unit.owner, unit.kind);
        }
        for index in 0..self.scratch.len() {
            let id = self.scratch[index].0;
            if self.scratch[index].1.totals[0] == 0 {
                continue;
            }
            let opponent = self
                .opponents
                .iter_mut()
                .find(|opponent| opponent.id == id)
                .unwrap();
            let sample = opponent
                .turns
                .last_mut()
                .filter(|sample| sample.turn == turn)
                .unwrap();
            if let Some((_, old)) = sample.local.iter_mut().find(|(city, _)| *city == source) {
                old.merge_peak(&self.scratch[index].1);
            } else {
                sample.local.push((source, self.scratch[index].1.clone()));
            }
        }
    }

    pub fn confidence(&self, source: usize) -> (u8, u8) {
        let Some(turn) = self.turn else { return (0, 0) };
        let mut result = [0u8; 2];
        for opponent in &self.opponents {
            let mut local = [0u32; 3];
            let global = opponent.totals;
            let mut distinct = [0u8; 2];
            let mut freshest = [i32::MAX; 2];
            let mut peak = [0u32; 2];
            for sample in &opponent.turns {
                let age = turn - sample.turn;
                if age >= 4 {
                    continue;
                }
                let Some((_, composition)) = sample.local.iter().find(|(city, _)| *city == source)
                else {
                    continue;
                };
                let totals = composition.totals();
                for i in 0..3 {
                    local[i] += totals[i] * (4 - age) as u32;
                }
                for i in 0..2 {
                    distinct[i] += u8::from(totals[i + 1] > 0);
                    if totals[i + 1] > 0 {
                        freshest[i] = freshest[i].min(age);
                    }
                    peak[i] = peak[i].max(totals[i + 1]);
                }
            }
            if local[0] == 0 {
                continue;
            }
            for i in 0..2 {
                if local[i + 1] * 2 < local[0] || freshest[i] == i32::MAX {
                    continue;
                }
                if freshest[i] > 0 && peak[i] < 2 && distinct[i] < 2 {
                    continue;
                }
                let corroborated = global[i + 1] * 2 >= global[0];
                let strength =
                    1 + u8::from(local[i + 1] >= 8) + u8::from(distinct[i] >= 2 && corroborated);
                result[i] = result[i].max(strength.saturating_sub((freshest[i] / 2) as u8));
            }
        }
        (result[0].min(3), result[1].min(3))
    }

    #[cfg(feature = "strategist-study")]
    pub fn diagnostics(&self) -> serde_json::Value {
        serde_json::json!({
            "turn": self.turn,
            "opponents": self.opponents.iter().map(|opponent| serde_json::json!({
                "id": opponent.id,
                "history": opponent.turns.iter().map(|sample| serde_json::json!({
                    "turn": sample.turn,
                    "simultaneous_peak": sample.global.totals,
                    "composition": sample.global.counts.iter().map(|(kind, count)| serde_json::json!({"kind": format!("{kind:?}"), "count": count})).collect::<Vec<_>>(),
                    "cities": sample.local.iter().map(|(city, composition)| serde_json::json!({
                        "city": city, "confidence": self.confidence(*city),
                        "simultaneous_peak": composition.totals,
                        "composition": composition.counts.iter().map(|(kind, count)| serde_json::json!({"kind": format!("{kind:?}"), "count": count})).collect::<Vec<_>>()
                    })).collect::<Vec<_>>()
                })).collect::<Vec<_>>()
            })).collect::<Vec<_>>()
        })
    }
}

#[cfg(test)]
#[path = "pressure_tests.rs"]
mod tests;
