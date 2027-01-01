use super::commit;
use polyfish::functions::get_tribe_spt;
use polyfish::game::Game;
use polyfish::moves::Move;
use polyfish::settings::units::get_unit_setting;
use polyfish::states::UnitState;
use polyfish::types::{CityRewardType, ModeType, MoveType, StructureType, UnitType};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Default, Deserialize, Serialize)]
pub(super) struct SideEvents {
    pub villages_captured: i32,
    pub enemy_cities_captured: i32,
    pub cities_lost: i32,
    pub army_stars_lost: i32,
    pub promotions: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub play_style: Option<PlayStyle>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub(super) struct PlayStyle {
    first_village_turn: Option<i32>,
    army_stars_produced: i32,
    unit_types_produced: BTreeSet<i8>,
    first_giant_turn: Option<i32>,
    giants_produced: usize,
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
    let result = match (game.state.settings.might_winner, alive.as_slice()) {
        (Some(winner), _) | (None, &[winner]) => {
            if winner == pov {
                1.0
            } else {
                -1.0
            }
        }
        (None, []) => 0.0,
        (None, _) if game.state.settings.mode == ModeType::Might => 0.0,
        _ => score,
    };
    (result, score, elimination)
}

pub(super) fn replay_ending(game: &Game, elimination: bool) -> &'static str {
    if game.state.settings.might_winner.is_some() {
        "capitalCapture"
    } else if elimination {
        "elimination"
    } else {
        "turnLimit"
    }
}

impl TerminalEvents {
    #[cfg(all(feature = "metal-eval", target_os = "macos"))]
    pub fn track_play_style(&mut self) {
        for side in &mut self.sides {
            side.play_style = Some(PlayStyle::default());
        }
    }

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
        let turn = game.turn();
        let production = self.sides.get((player - 1) as usize).and_then(|side| {
            side.play_style.as_ref()?;
            let tribe = game.state.tribes.get(&player)?;
            let produces_unit = match mv.move_type() {
                MoveType::Summon => true,
                MoveType::Reward => mv.reward_type() == Ok(CityRewardType::SuperUnit),
                MoveType::Capture => mv.source_idx().ok().is_some_and(|tile| {
                    polyfish::functions::get_structure_at(&game.state, tile as i32)
                        .is_some_and(|s| s.structure_type == StructureType::Ruin)
                }),
                _ => false,
            };
            produces_unit.then_some((tribe.units.len(), tribe.casualties))
        });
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
        if let Some((units, casualties)) = production
            && let Some(tribe) = game.state.tribes.get(&player)
        {
            // Rewards can fail to spawn or displace a unit before the new unit is appended.
            let new_count =
                (tribe.units.len() as i32 + tribe.casualties - casualties - units as i32).max(0)
                    as usize;
            let style = self.sides[(player - 1) as usize]
                .play_style
                .as_mut()
                .unwrap();
            for unit in tribe.units.iter().rev().take(new_count) {
                style.army_stars_produced += unit_worth(unit);
                style.unit_types_produced.insert(unit.unit_type as i8);
                if unit.unit_type == UnitType::Giant {
                    style.first_giant_turn.get_or_insert(turn);
                    style.giants_produced += 1;
                }
            }
        }
        if let (Some((true, old_owner)), 1..=2) = (capture, player) {
            let side = &mut self.sides[(player - 1) as usize];
            if old_owner == 0 {
                side.villages_captured += 1;
                if let Some(style) = &mut side.play_style {
                    style.first_village_turn.get_or_insert(turn);
                }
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
            ending: if game.state.settings.might_winner.is_some() {
                "capital_capture"
            } else if elimination {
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

#[cfg(all(test, feature = "world-pilot"))]
mod tests {
    use super::*;
    use crate::seeding::{SeedEntry, seed_game_with_rules};

    #[test]
    fn might_labels_capital_capture_even_when_the_enemy_survives_and_leads_on_points() {
        use polyfish::actions::city::capture_city;
        use polyfish::types::MapSize;

        let entry = SeedEntry {
            seed: 96584000,
            tribes: None,
        };
        let mut game = seed_game_with_rules(entry, 30, MapSize::Tiny, ModeType::Might);
        let capital = game.state.tribes[&2].starting_tile_coords.idx;
        let village = game
            .state
            .structures
            .iter()
            .find_map(|(&idx, structure)| {
                structure
                    .as_ref()
                    .filter(|s| s.structure_type == StructureType::Village)
                    .filter(|_| game.state.tiles[&idx].owner == 0)
                    .map(|_| idx)
            })
            .unwrap();
        game.state.settings.current_player_turn_id = 2;
        drop(capture_city(&mut game.state, village).unwrap());
        game.state.tribes.get_mut(&2).unwrap().score += 10_000;
        game.state.settings.current_player_turn_id = 1;

        let mut domination = game.clone();
        domination.state.settings.mode = ModeType::Domination;
        drop(capture_city(&mut domination.state, capital).unwrap());
        assert!(!domination.is_game_over());

        let mut timeout = game.clone();
        timeout.state.settings.turn = 31;
        assert_eq!(result_of(&timeout, 1), (0.0, -1.0, false));

        let undo = capture_city(&mut game.state, capital).unwrap();
        assert!(game.is_game_over());
        assert_eq!(game.state.tribes[&2].cities.len(), 1);
        assert!(game.legal_moves().is_empty());
        assert_eq!(result_of(&game, 1), (1.0, -1.0, false));
        assert_eq!(result_of(&game, 2), (-1.0, 1.0, false));
        assert_eq!(
            TerminalEvents::default().outcome(&game, false).ending,
            "capital_capture"
        );
        undo(&mut game.state);
        assert!(!game.is_game_over());
    }
}
