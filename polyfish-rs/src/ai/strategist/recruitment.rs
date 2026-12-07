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
}

#[derive(Default)]
pub(super) struct Recruitment {
    jobs: Vec<Job>,
}

impl Recruitment {
    pub fn prepare(&mut self, analysis: &Analysis) {
        self.jobs.clear();
        for city in &analysis.cities {
            let mut enemies = [MISSING; 4];
            let mut nearest = i32::MAX;
            let mut ranged_target = false;
            let mut mobile = 0;
            let mut nearby = 0;
            for &enemy in &analysis.enemies {
                let distance = analysis.distance(city.idx, enemy);
                if distance > 4 {
                    continue;
                }
                nearest = nearest.min(distance);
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
            self.jobs.push(Job {
                enemies,
                nearest,
                ranged_support: ranged_target && !mobile_threat && screens > ranged,
                mobile_threat,
                repeated_pressure: mobile >= 2 && mobile * 2 >= nearby,
            });
        }
    }

    pub fn ranged_support(&self, analysis: &Analysis, source: usize) -> bool {
        analysis
            .cells
            .get(source)
            .and_then(|cell| self.jobs.get(cell.city))
            .is_some_and(|job| job.ranged_support)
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
                    .min(20.0);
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
            let fortification = if unit.skills.contains(&SkillType::Fortify) {
                1.5
            } else {
                1.0
            };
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
    }
}
