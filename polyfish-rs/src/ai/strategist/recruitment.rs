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

const REPLY_BATCH: usize = 8;

fn remaining_after_replies(
    replies: &[KnightReply],
    initial: f32,
    health: f32,
    defense: f32,
    fortification: f32,
) -> f32 {
    let mut remaining = [initial; 1 << REPLY_BATCH];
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
                return 0.0;
            }
            // With the same attackers left, lower health cannot improve survival.
            remaining[used | bit] = remaining[used | bit].min(after);
        }
    }
    remaining[(1 << replies.len()) - 1]
}

fn lethal_knight_replies(analysis: &Analysis, source: usize, fortification: f32) -> bool {
    let knight = get_unit_setting(UnitType::Knight);
    let mut health = knight.health;
    let mut replies = [KnightReply::default(); REPLY_BATCH];
    let mut count = 0;
    let mut slots = [0u64; 64];
    for &idx in &analysis.enemies {
        let enemy = analysis.cells[idx].unit.unwrap();
        let settings = get_unit_setting(enemy.kind);
        let steps = analysis.distance(source, idx) - settings.range;
        if settings.attack <= 0.0 || steps > settings.movement {
            continue;
        }
        let certainty = if steps <= 0 {
            1.0
        } else if !settings.skills.contains(&SkillType::Dash) {
            continue;
        } else if steps == 1 {
            let flying = settings.skills.contains(&SkillType::Fly);
            let mut options = 0;
            for tile in analysis.neighbors[idx] {
                if tile != MISSING
                    && analysis.distance(source, tile) <= settings.range
                    && analysis.cells[tile].unit.is_none()
                    && analysis.cells[tile].known
                    && (flying || super::knight::land(analysis, tile))
                {
                    options |= firing_slot(analysis, tile);
                }
            }
            if !assign_slot(&mut slots, options, &mut 0) {
                continue;
            }
            1.0
        } else {
            // Longer Dash routes remain uncertain without the opponent's movement permissions.
            0.5
        };
        replies[count] = KnightReply {
            attack: settings.attack,
            health: enemy.health,
            max_health: settings.health + if enemy.veteran { 5.0 } else { 0.0 },
            certainty,
        };
        count += 1;
        // Bound attack-order search even in crowds, carrying damage into later groups.
        if count == replies.len() {
            health = remaining_after_replies(
                &replies,
                health,
                knight.health,
                knight.defense,
                fortification,
            );
            if health <= 0.0 {
                return true;
            }
            count = 0;
        }
    }
    count > 0
        && remaining_after_replies(
            &replies[..count],
            health,
            knight.health,
            knight.defense,
            fortification,
        ) <= 0.0
}

// Reassign an earlier attacker if its chosen tile is the only approach for this one.
fn assign_slot(slots: &mut [u64; 64], options: u64, seen: &mut u64) -> bool {
    while options & !*seen != 0 {
        let slot = (options & !*seen).trailing_zeros() as usize;
        *seen |= 1 << slot;
        let previous = slots[slot];
        if previous == 0 || assign_slot(slots, previous, seen) {
            slots[slot] = options;
            return true;
        }
    }
    false
}

fn firing_slot(analysis: &Analysis, tile: usize) -> u64 {
    // All firing tiles fit in a 7×7 window around the same city (maximum range three).
    1 << (((tile / analysis.size) % 8) * 8 + (tile % analysis.size) % 8)
}

#[derive(Clone, Default)]
pub(super) struct Recruitment {
    jobs: Vec<Job>,
    memory: super::pressure::Pressure,
    nearby: Vec<usize>,
}

impl Recruitment {
    pub fn prepare_turn(&mut self, analysis: &Analysis, turn: i32) {
        self.memory.observe(analysis, turn);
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
            self.memory.record_city(analysis, city.idx, &self.nearby);
            let pressure = self.memory.confidence(city.idx);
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
            let knight_chain = if self.nearby.len() >= 2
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

    fn preference(job: &Job, kind: UnitType) -> f32 {
        let mobile = job.pressure.0.saturating_sub(job.coverage.0) as f32;
        let ranged = job.pressure.1.saturating_sub(job.coverage.1) as f32;
        match kind {
            UnitType::Defender => mobile * 1.5,
            UnitType::Swordsman => mobile * 3.5,
            UnitType::Rider => ranged * 2.0,
            UnitType::Knight if job.knight_chain >= 2 => {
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
                + Self::preference(job, kind);
        }
        let fortification = if unit.skills.contains(&SkillType::Fortify) {
            if kind == UnitType::Knight && cell.walls {
                4.0
            } else {
                1.5
            }
        } else {
            1.0
        };
        if kind == UnitType::Knight && lethal_knight_replies(analysis, source, fortification) {
            return -1.0;
        }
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
            + Self::preference(job, kind)
    }
}

#[cfg(test)]
#[path = "recruitment_tests.rs"]
mod tests;
