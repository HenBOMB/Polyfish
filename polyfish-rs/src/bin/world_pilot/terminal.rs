use super::commit;
use polyfish::functions::get_tribe_spt;
use polyfish::game::Game;
use polyfish::moves::Move;
use polyfish::settings::units::get_unit_setting;
use polyfish::states::UnitState;
use polyfish::types::{MoveType, StructureType};
use serde::{Deserialize, Serialize};

#[derive(Clone, Default, Deserialize, Serialize)]
pub(super) struct SideEvents {
    pub villages_captured: i32,
    pub enemy_cities_captured: i32,
    pub cities_lost: i32,
    pub army_stars_lost: i32,
    pub promotions: i32,
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub(super) struct TerminalEvents {
    sides: [SideEvents; 2],
}

#[derive(Clone, Serialize)]
pub(super) struct TerminalSide {
    pub player: i32,
    pub score: i32,
    pub stars: i32,
    pub stars_per_turn: i32,
    pub cities: usize,
    pub units: usize,
    pub army_stars: i32,
    pub kills: i32,
    pub casualties: i32,
    pub living_veterans: usize,
    pub owned_tiles: usize,
    pub explored_tiles: usize,
    pub events: SideEvents,
}

#[derive(Clone, Serialize)]
pub(super) struct TerminalOutcome {
    pub ending: &'static str,
    pub turn: i32,
    pub sides: [TerminalSide; 2],
}

pub(super) fn result_of(game: &Game, pov: i32) -> (f32, f32, bool) {
    let own = game.state.tribes.get(&pov).map_or(0, |t| t.score);
    let opp = game.state.tribes.get(&(3 - pov)).map_or(0, |t| t.score);
    let score = if own > opp {
        1.0
    } else if own < opp {
        -1.0
    } else {
        0.0
    };
    let alive: Vec<_> = game
        .state
        .tribes
        .iter()
        .filter(|(_, t)| t.killed_turn <= 0 && t.resigned_turn <= 0)
        .map(|(&id, _)| id)
        .collect();
    let elimination = alive.len() < 2;
    let result = match alive.as_slice() {
        [] => 0.0,
        [winner] => {
            if *winner == pov {
                1.0
            } else {
                -1.0
            }
        }
        _ => score,
    };
    (result, score, elimination)
}

impl TerminalEvents {
    pub fn apply(&mut self, game: &mut Game, mv: &dyn Move) -> Result<(), String> {
        let capture = if mv.move_type() == MoveType::Capture {
            mv.source_idx().ok().and_then(|idx| {
                let idx = idx as i32;
                let village = game
                    .state
                    .structures
                    .get(&idx)
                    .and_then(|s| s.as_ref())
                    .is_some_and(|s| s.structure_type == StructureType::Village);
                let city = polyfish::functions::get_city_at(&game.state, idx).is_some();
                game.state
                    .tiles
                    .get(&idx)
                    .map(|tile| (village || city, tile.owner))
            })
        } else {
            None
        };
        let before = [1, 2].map(|id| {
            game.state.tribes.get(&id).map_or((0, 0, 0), |tribe| {
                (
                    tribe.units.iter().map(unit_worth).sum::<i32>(),
                    tribe.units.iter().filter(|unit| unit.veteran).count() as i32,
                    tribe.killed_turn,
                )
            })
        });
        let player = game.state.settings.current_player_turn_id;
        let _undo = commit(game, mv)?;
        for (i, id) in [1, 2].into_iter().enumerate() {
            let after = game.state.tribes.get(&id).map_or((0, 0, 0), |tribe| {
                (
                    tribe.units.iter().map(unit_worth).sum::<i32>(),
                    tribe.units.iter().filter(|unit| unit.veteran).count() as i32,
                    tribe.killed_turn,
                )
            });
            // Elimination clears surviving units without killing them in combat.
            if !(before[i].2 <= 0 && after.2 > 0) {
                self.sides[i].army_stars_lost += (before[i].0 - after.0).max(0);
            }
            self.sides[i].promotions += (after.1 - before[i].1).max(0);
        }
        if let (Some((true, old_owner)), 1..=2) = (capture, player) {
            let side = &mut self.sides[(player - 1) as usize];
            if old_owner == 0 {
                side.villages_captured += 1;
            } else if old_owner != player && (1..=2).contains(&old_owner) {
                side.enemy_cities_captured += 1;
                self.sides[(old_owner - 1) as usize].cities_lost += 1;
            }
        }
        Ok(())
    }

    pub fn outcome(&self, game: &Game, elimination: bool) -> TerminalOutcome {
        let sides = [1, 2].map(|id| {
            let tribe = game.state.tribes.get(&id);
            TerminalSide {
                player: id,
                score: tribe.map_or(0, |t| t.score),
                stars: tribe.map_or(0, |t| t.stars),
                stars_per_turn: tribe.map_or(0, |t| get_tribe_spt(&game.state, t)),
                cities: tribe.map_or(0, |t| t.cities.len()),
                units: tribe.map_or(0, |t| t.units.len()),
                army_stars: tribe.map_or(0, |t| t.units.iter().map(unit_worth).sum()),
                kills: tribe.map_or(0, |t| t.kills),
                casualties: tribe.map_or(0, |t| t.casualties),
                living_veterans: tribe.map_or(0, |t| t.units.iter().filter(|u| u.veteran).count()),
                owned_tiles: game
                    .state
                    .tiles
                    .values()
                    .filter(|tile| tile.owner == id)
                    .count(),
                explored_tiles: game
                    .state
                    .tiles
                    .values()
                    .filter(|tile| tile.explorers.contains(&id))
                    .count(),
                events: self.sides[(id - 1) as usize].clone(),
            }
        });
        TerminalOutcome {
            ending: if elimination {
                "elimination"
            } else {
                "turn_cap"
            },
            turn: game.state.settings.turn,
            sides,
        }
    }
}

fn unit_worth(unit: &UnitState) -> i32 {
    if unit.converted {
        return 0;
    }
    get_unit_setting(unit.unit_type).cost
        + unit.passenger_type.map_or(0, |p| get_unit_setting(p).cost)
}
