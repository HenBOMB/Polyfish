use polyfish::functions::{get_capital_city, get_structure_type_at, get_unit_at, has_skill};
use polyfish::moves::Move;
use polyfish::settings::technology::{has_technology, resolve_tech_for_tribe};
use polyfish::states::TechnologyState;
use polyfish::types::{
    AbilityType, ModeType, MoveType, SkillType, StructureType, TechnologyType, TerrainType,
};
use polyfish::{Action, Game, TurnRotation};
use serde::Serialize;
use std::borrow::Cow;

use super::fork_panel;

#[derive(Serialize)]
pub(super) struct CapitalRecovery {
    exposed_attacks: Vec<usize>,
    recover: usize,
}

/// Prefer recovery when attacking enables a single enemy reply to occupy a safe capital.
pub(super) fn capital_recovery(view: &Game, legal: &[Box<dyn Move>]) -> Option<CapitalRecovery> {
    let pov = view.current_player_id();
    if view.state.settings.mode != ModeType::Might || view.state.tribes.len() != 2 {
        return None;
    }
    let capital = get_capital_city(&view.state, pov)?.idx;
    let garrison = get_unit_at(&view.state, capital).filter(|unit| unit.owner == pov)?;
    let recover = legal.iter().position(|mv| {
        mv.source_idx().ok() == Some(capital as usize)
            && mv.ability_type().ok() == Some(AbilityType::Recover)
    })?;
    let attacks = legal.iter().enumerate().filter(|(_, action)| {
        action.move_type() == MoveType::Attack && action.source_idx().ok() == Some(capital as usize)
    });
    let mut attacks = attacks.peekable();
    attacks.peek()?;
    let view = with_observed_climbing(view, 3 - pov);
    let mut exposed = Vec::new();
    for (index, action) in attacks {
        let Some(after) = fork_panel::preview(&view, action.as_ref()) else {
            continue;
        };
        if get_unit_at(&after.state, capital)
            .is_some_and(|unit| unit.owner == pov && unit.health < garrison.health)
            && reply_seizes_capital(&after, capital, pov) == Some(true)
        {
            exposed.push(index);
        }
    }
    if exposed.is_empty() || reply_seizes_capital(&view, capital, pov)? {
        return None;
    }
    let recovered = fork_panel::preview(&view, legal[recover].as_ref())?;
    if reply_seizes_capital(&recovered, capital, pov)? {
        return None;
    }
    Some(CapitalRecovery {
        exposed_attacks: exposed,
        recover,
    })
}

fn with_observed_climbing(view: &Game, enemy: i32) -> Cow<'_, Game> {
    let Some(tribe) = view.state.tribes.get(&enemy) else {
        return Cow::Borrowed(view);
    };
    let climbing = resolve_tech_for_tribe(TechnologyType::Climbing, tribe.tribe_type);
    // The observation strips enemy technology. A land unit on a mountain can reveal Climbing.
    let on_mountain = tribe.units.iter().any(|unit| {
        !has_skill(unit, SkillType::Fly)
            && !has_skill(unit, SkillType::Navigate)
            && !has_skill(unit, SkillType::Water)
            && view.state.tiles.get(&unit.coords.idx).is_some_and(|tile| {
                tile.terrain_type == TerrainType::Mountain
                    && !tile.is_frozen()
                    && !tile.is_algae()
                    && get_structure_type_at(&view.state, unit.coords.idx)
                        != Some(StructureType::Bridge)
            })
    });
    if !on_mountain || has_technology(&tribe.tech_vanilla, climbing) {
        return Cow::Borrowed(view);
    }
    let mut combat = view.clone();
    combat
        .state
        .tribes
        .get_mut(&enemy)
        .unwrap()
        .tech_vanilla
        .push(TechnologyState {
            tech_type: climbing,
            discovered: true,
            ..Default::default()
        });
    Cow::Owned(combat)
}

fn reply_seizes_capital(view: &Game, capital: i32, pov: i32) -> Option<bool> {
    let mut reply = view.clone();
    drop(
        reply
            .simulate(&Action::EndTurn, TurnRotation::NextPlayer)
            .ok()?,
    );
    if reply.state.settings._game_over || reply.current_player_id() == pov {
        return Some(false);
    }
    // At range on the observed board, the enemy can target the visible garrison.
    for attack in reply.legal_moves() {
        if attack.move_type() == MoveType::Attack
            && attack.target_idx().ok() == Some(capital as usize)
        {
            let after = fork_panel::preview(&reply, attack.as_ref())?;
            if get_unit_at(&after.state, capital).is_some_and(|unit| unit.owner != pov) {
                return Some(true);
            }
        }
    }
    Some(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyfish::Coords;
    use polyfish::functions::get_adjacent_indices;
    use polyfish::research::{legal_actions, observation};
    use polyfish::types::{MapSize, UnitType};

    fn setup(enemy_health: f32) -> (Game, usize, usize) {
        let mut game = crate::seeding::seed_game_with_rules(
            crate::SeedEntry {
                seed: 96572500,
                tribes: None,
            },
            30,
            MapSize::Tiny,
            ModeType::Might,
        );
        let pov = game.current_player_id();
        let capital = get_capital_city(&game.state, pov).unwrap().idx;
        let adjacent = *get_adjacent_indices(&game.state, capital, 1)
            .iter()
            .find(|&&tile| tile != capital && game.state.tiles[&tile].capital_of == 0)
            .unwrap();
        let size = game.map_size();
        for (seat, location, health) in [(pov, capital, 6.0), (3 - pov, adjacent, enemy_health)] {
            let unit = &mut game.state.tribes.get_mut(&seat).unwrap().units[0];
            unit.unit_type = UnitType::Warrior;
            unit.health = health;
            unit.coords = Coords::from_index(location, size);
            unit.prev_coords = unit.coords;
            unit.moved = false;
            unit.attacked = false;
        }
        for tile in game.state.tiles.values_mut() {
            tile._unit_owner_id = None;
        }
        let tile = game.state.tiles.get_mut(&adjacent).unwrap();
        tile.terrain_type = TerrainType::Mountain;
        tile.explorers.insert(pov);
        game.post_load();
        (game, capital as usize, adjacent as usize)
    }

    #[test]
    fn catches_an_attack_that_gives_the_enemy_a_siege() {
        let (game, capital, adjacent) = setup(5.0);
        let view = observation(&game, game.current_player_id());
        let legal = legal_actions(&game, &view);
        let attack = legal
            .iter()
            .position(|mv| {
                mv.move_type() == MoveType::Attack
                    && mv.source_idx() == Ok(capital)
                    && mv.target_idx() == Ok(adjacent)
            })
            .unwrap();
        let pair = capital_recovery(&view, &legal).unwrap();
        assert_eq!(pair.exposed_attacks, vec![attack]);
        assert_eq!(legal[pair.recover].ability_type(), Ok(AbilityType::Recover));
    }

    #[test]
    fn preserves_a_lethal_attack_that_removes_the_threat() {
        let (game, capital, adjacent) = setup(1.0);
        let view = observation(&game, game.current_player_id());
        let legal = legal_actions(&game, &view);
        assert!(legal.iter().any(|mv| {
            mv.move_type() == MoveType::Attack
                && mv.source_idx() == Ok(capital)
                && mv.target_idx() == Ok(adjacent)
        }));
        assert!(capital_recovery(&view, &legal).is_none());
    }
}
