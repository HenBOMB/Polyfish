//! Destroy must become legal with the technology the settings table names for
//! it (Chivalry), not one tier earlier with FreeSpirit, which unlocks Disband.

use polyfish::ai::heuristic_mcts::GreedyHeuristicAgent;
use polyfish::game::Game;
use polyfish::mapgen::{MapGenSettings, generate};
use polyfish::settings::technology::get_tech_unlocking_ability;
use polyfish::states::TechnologyState;
use polyfish::types::{
    AbilityType, MapSize, MapType, ModeType, MoveType, StructureType, TechnologyType, TribeType,
};

fn make_game(seed: i64) -> Game {
    let mut game = Game::new();
    game.state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes: vec![TribeType::Imperius, TribeType::Bardur],
        seed,
        symmetric: true,
        ..Default::default()
    });
    game.state.settings.mode = ModeType::Domination;
    game.post_load();
    game
}

/// Whether the player to move owns a structure Destroy could target, and is not
/// blocked by a pending city level-up reward (which suppresses all other moves).
fn mover_has_a_structure(game: &Game) -> bool {
    if game
        .legal_moves()
        .iter()
        .any(|m| m.move_type() == MoveType::Reward)
    {
        return false;
    }
    let pid = game.state.settings.current_player_turn_id;
    game.state.tribes.get(&pid).is_some_and(|tribe| {
        tribe.cities.iter().any(|city| {
            city._territory.iter().any(|&idx| {
                polyfish::functions::get_structure_type_at(&game.state, idx)
                    .is_some_and(|s| s != StructureType::Village && s != StructureType::Ruin)
                    && polyfish::functions::get_enemy_at(&game.state, idx, pid).is_none()
            })
        })
    })
}

fn set_tech(game: &mut Game, tech: TechnologyType, discovered: bool) {
    let pid = game.state.settings.current_player_turn_id;
    let techs = &mut game.state.tribes.get_mut(&pid).unwrap().tech_vanilla;
    techs.retain(|t| t.tech_type != tech);
    techs.push(TechnologyState {
        tech_type: tech,
        discovered,
        discovered_turn: 0,
    });
}

fn can_destroy(game: &Game) -> bool {
    game.legal_moves()
        .iter()
        .any(|m| m.ability_type() == Ok(AbilityType::Destroy))
}

#[test]
fn the_settings_table_puts_destroy_at_chivalry() {
    assert_eq!(
        get_tech_unlocking_ability(AbilityType::Destroy),
        Some(TechnologyType::Chivalry)
    );
    assert_eq!(
        get_tech_unlocking_ability(AbilityType::Disband),
        Some(TechnologyType::FreeSpirit)
    );
}

#[test]
fn destroy_is_legal_with_chivalry_and_not_with_free_spirit_alone() {
    let greedy = GreedyHeuristicAgent::new();
    let mut game = make_game(60);
    for _ in 0..600 {
        if mover_has_a_structure(&game) {
            break;
        }
        let m = greedy.select_move(&mut game).expect("no move");
        let action = polyfish::Action::from_move(m.as_ref()).expect("move identity");
        let _ = game.play(&action).expect("move failed");
    }
    assert!(
        mover_has_a_structure(&game),
        "no structure built in 600 moves"
    );

    set_tech(&mut game, TechnologyType::FreeSpirit, false);
    set_tech(&mut game, TechnologyType::Chivalry, false);
    assert!(!can_destroy(&game), "Destroy legal with neither technology");

    set_tech(&mut game, TechnologyType::FreeSpirit, true);
    assert!(!can_destroy(&game), "Destroy legal with FreeSpirit alone");

    set_tech(&mut game, TechnologyType::Chivalry, true);
    assert!(can_destroy(&game), "Destroy not legal with Chivalry");
}
