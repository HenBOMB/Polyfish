use super::analysis::{Analysis, MISSING};
use crate::moves::Move;
use crate::settings::get_unit_setting;
use crate::types::{SkillType, UnitType};

#[derive(Clone, Copy)]
struct Job {
    enemies: [usize; 4],
    nearest: i32,
    ranged_support: bool,
    mobile_threat: bool,
    repeated_pressure: bool,
    pressure: (u8, u8),
    coverage: (u8, u8),
    knight_chain: u8,
}

#[derive(Clone, Copy, Default)]
struct KnightReply {
    attack: f32,
    health: f32,
    max_health: f32,
    certainty: f32,
}

fn lethal_knight_replies(
    replies: &[KnightReply],
    health: f32,
    defense: f32,
    fortification: f32,
) -> bool {
    let mut remaining = [health; 16];
    for used in 0..(1 << replies.len()) {
        for (index, reply) in replies.iter().enumerate() {
            let bit = 1 << index;
            if used & bit != 0 {
                continue;
            }
            let damage = crate::actions::units::calculate_combat(
                reply.attack,
                reply.health,
                reply.max_health,
                defense,
                remaining[used],
                health,
                fortification,
            )
            .attack_damage
                * reply.certainty;
            let after = remaining[used] - damage;
            if after <= 0.0 {
                return true;
            }
            // With the same attackers left, lower health cannot improve survival.
            remaining[used | bit] = remaining[used | bit].min(after);
        }
    }
    false
}

#[derive(Clone, Default)]
pub(super) struct Recruitment {
    jobs: Vec<Job>,
    memory: super::pressure::Pressure,
    stage: u8,
    nearby: Vec<usize>,
}

impl Recruitment {
    #[cfg(test)]
    pub fn prepare(&mut self, analysis: &Analysis) {
        self.stage = 0;
        self.prepare_jobs(analysis);
    }

    pub fn prepare_turn(&mut self, analysis: &Analysis, turn: i32, stage: u8) {
        self.stage = stage;
        self.memory.observe(analysis, turn);
        self.prepare_jobs(analysis);
    }

    fn prepare_jobs(&mut self, analysis: &Analysis) {
        self.jobs.clear();
        for city in &analysis.cities {
            let mut enemies = [MISSING; 4];
            let mut nearest = i32::MAX;
            let mut ranged_target = false;
            let mut mobile = 0;
            let mut nearby = 0;
            self.nearby.clear();
            for &enemy in &analysis.enemies {
                let distance = analysis.distance(city.idx, enemy);
                if distance > 4 {
                    continue;
                }
                nearest = nearest.min(distance);
                self.nearby.push(enemy);
                let setting = get_unit_setting(analysis.cells[enemy].unit.unwrap().kind);
                nearby += 1;
                if setting.range == 1 {
                    mobile += usize::from(setting.movement > 1 && setting.attack > 0.0);
                    ranged_target |= setting.movement == 1
                        && setting.defense >= 2.0
                        && analysis.cells[enemy].unit.unwrap().health >= 5.0
                        && (2..=3).contains(&distance)
                        && !setting.skills.contains(&SkillType::Water);
                }
                let priority = (distance - setting.movement - setting.range, distance, enemy);
                if let Some(position) = enemies.iter().position(|&old| {
                    if old == MISSING {
                        return true;
                    }
                    let old_setting = get_unit_setting(analysis.cells[old].unit.unwrap().kind);
                    let old_distance = analysis.distance(city.idx, old);
                    priority
                        < (
                            old_distance - old_setting.movement - old_setting.range,
                            old_distance,
                            old,
                        )
                }) {
                    for slot in (position + 1..4).rev() {
                        enemies[slot] = enemies[slot - 1];
                    }
                    enemies[position] = enemy;
                }
            }
            if self.stage > 0 {
                self.memory.record_city(analysis, city.idx, &self.nearby);
            }
            let pressure = if self.stage >= 2 {
                self.memory.confidence(city.idx)
            } else {
                (0, 0)
            };
            let mobile_threat = mobile > 0;
            let mut screens = 0;
            let mut ranged = 0;
            if ranged_target && !mobile_threat {
                for neighbor in analysis.neighbors[city.idx] {
                    if neighbor == MISSING {
                        continue;
                    }
                    let Some(unit) = analysis.cells[neighbor].unit else {
                        continue;
                    };
                    if unit.owner != analysis.player {
                        continue;
                    }
                    let setting = get_unit_setting(unit.kind);
                    if unit.health < setting.health * 0.5 {
                        continue;
                    }
                    screens += usize::from(setting.range == 1 && setting.defense >= 2.0);
                    ranged += usize::from(setting.range > 1);
                }
            }
            let mut coverage = (0u8, 0u8);
            if pressure != (0, 0) {
                for &idx in &analysis.own_units {
                    let friendly = analysis.cells[idx].unit.unwrap();
                    let setting = get_unit_setting(friendly.kind);
                    if analysis.distance(city.idx, idx) > 3
                        || friendly.health < setting.health * 0.5
                    {
                        continue;
                    }
                    coverage.0 = coverage
                        .0
                        .saturating_add(u8::from(setting.defense >= 2.0 && setting.range == 1));
                    coverage.1 = coverage
                        .1
                        .saturating_add(u8::from(setting.movement > 1 && setting.attack >= 2.0));
                }
            }
            let knight_chain = if self.stage >= 4
                && self.nearby.len() >= 2
                && analysis.cells[city.idx].unit.is_none()
                && (pressure.1 >= 2 || self.nearby.len() >= 3)
            {
                super::knight::opportunity(analysis, city.idx)
            } else {
                0
            };
            self.jobs.push(Job {
                enemies,
                nearest,
                ranged_support: ranged_target && !mobile_threat && screens > ranged,
                mobile_threat,
                repeated_pressure: mobile >= 2 && mobile * 2 >= nearby,
                pressure,
                coverage,
                knight_chain,
            });
        }
    }

    pub fn in_range(&self, analysis: &Analysis, source: usize) -> bool {
        self.jobs
            .get(analysis.cells[source].city)
            .is_some_and(|job| job.nearest <= 4)
    }

    pub fn ranged_support(&self, analysis: &Analysis, source: usize) -> bool {
        analysis
            .cells
            .get(source)
            .and_then(|cell| self.jobs.get(cell.city))
            .is_some_and(|job| job.ranged_support)
    }

    pub fn pressure(&self, analysis: &Analysis, source: usize) -> (u8, u8) {
        analysis
            .cells
            .get(source)
            .and_then(|cell| self.jobs.get(cell.city))
            .map_or((0, 0), |job| job.pressure)
    }

    pub fn knight_chain(&self, analysis: &Analysis, source: usize) -> u8 {
        analysis
            .cells
            .get(source)
            .and_then(|cell| self.jobs.get(cell.city))
            .map_or(0, |job| job.knight_chain)
    }

    #[cfg(feature = "strategist-study")]
    pub fn diagnostics(&self) -> serde_json::Value {
        self.memory.diagnostics()
    }

    fn preference(&self, job: &Job, kind: UnitType) -> f32 {
        let mobile = job.pressure.0.saturating_sub(job.coverage.0) as f32;
        let ranged = job.pressure.1.saturating_sub(job.coverage.1) as f32;
        match kind {
            UnitType::Defender => mobile * 1.5,
            UnitType::Swordsman if self.stage >= 3 => mobile * 3.5,
            UnitType::Rider => ranged * 2.0,
            UnitType::Knight if self.stage >= 4 && job.knight_chain >= 2 => {
                ranged * 1.5 + job.knight_chain.min(3) as f32 * 4.0
            }
            UnitType::Archer | UnitType::Catapult => -mobile * 1.5,
            _ => 0.0,
        }
    }

    pub fn score(&self, analysis: &Analysis, action: &dyn Move) -> f32 {
        let (Ok(source), Ok(kind)) = (action.source_idx(), action.unit_type()) else {
            return -1.0;
        };
        let Some(cell) = analysis.cells.get(source) else {
            return -1.0;
        };
        let Some(job) = self.jobs.get(cell.city) else {
            return -1.0;
        };
        let unit = get_unit_setting(kind);
        let cost = unit.cost.max(1) as f32;
        if job.enemies[0] == MISSING {
            let desired = 2 * analysis.cities.len() + analysis.goals.len().clamp(1, 3);
            if analysis.own_units.len() >= desired {
                return -1.0;
            }
            return 22.0
                + ((unit.attack + unit.defense * 0.5) * unit.movement as f32 / cost * 6.0)
                    .min(20.0)
                + self.preference(job, kind);
        }
        let fortification = if unit.skills.contains(&SkillType::Fortify) {
            if self.stage >= 4 && kind == UnitType::Knight && cell.walls {
                4.0
            } else {
                1.5
            }
        } else {
            1.0
        };
        let mut replies = [KnightReply::default(); 4];
        let mut replies_len = 0;
        let mut contribution = 0.0;
        let mut count = 0;
        for &enemy_idx in &job.enemies {
            if enemy_idx == MISSING {
                continue;
            }
            let enemy = analysis.cells[enemy_idx].unit.unwrap();
            let settings = get_unit_setting(enemy.kind);
            let maximum = settings.health + if enemy.veteran { 5.0 } else { 0.0 };
            let attack = crate::actions::units::calculate_combat(
                unit.attack,
                unit.health,
                unit.health,
                settings.defense,
                enemy.health,
                maximum,
                1.0,
            );
            let defense = crate::actions::units::calculate_combat(
                settings.attack,
                enemy.health,
                maximum,
                unit.defense,
                unit.health,
                unit.health,
                fortification,
            );
            let survival = (unit.health - defense.attack_damage).max(0.0) / unit.health.max(1.0);
            let reach = analysis.distance(source, enemy_idx);
            if kind == UnitType::Knight && self.stage >= 4 {
                let certainty = if reach <= settings.range {
                    1.0
                } else if reach <= settings.range + settings.movement
                    && settings.skills.contains(&SkillType::Dash)
                {
                    // A Dash approach may be obstructed.
                    0.5
                } else {
                    0.0
                };
                if certainty > 0.0 {
                    replies[replies_len] = KnightReply {
                        attack: settings.attack,
                        health: enemy.health,
                        max_health: maximum,
                        certainty,
                    };
                    replies_len += 1;
                }
            }
            let arrival = if unit.movement + unit.range >= reach {
                1.0
            } else {
                0.5
            };
            let range = if unit.range > settings.range {
                3.0
            } else if settings.range > 1 && unit.movement > 1 && unit.movement + unit.range >= reach
            {
                2.0
            } else {
                0.0
            };
            let exchange = (attack.attack_damage + survival * 5.0 + range) * arrival;
            let value = if job.repeated_pressure {
                // A new recruit must survive the opponent's turn before it can act.
                let remaining = (unit.health - 2.0 * defense.attack_damage).max(0.0);
                let hold = defense.defense_damage.min(enemy.health) + remaining * 0.5;
                0.25 * exchange + 0.75 * hold
            } else {
                exchange
            };
            contribution += value / (cost + 2.0);
            count += 1;
        }
        if replies_len > 0
            && lethal_knight_replies(
                &replies[..replies_len],
                unit.health,
                unit.defense,
                fortification,
            )
        {
            return -1.0;
        }
        let urgent = job.nearest <= 2 && cell.support <= 1;
        let support = if kind == UnitType::Archer {
            if job.ranged_support {
                6.0
            } else if job.mobile_threat {
                -6.0
            } else {
                0.0
            }
        } else {
            0.0
        };
        (if urgent { 68.0 } else { 32.0 })
            + (contribution / count.max(1) as f32 * 5.0).min(22.0)
            + support
            + self.preference(job, kind)
    }
}

#[cfg(test)]
#[path = "recruitment_tests.rs"]
mod tests;
