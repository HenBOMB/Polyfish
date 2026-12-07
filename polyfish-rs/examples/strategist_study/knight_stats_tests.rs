use super::*;
use polyfish::{
    ModeType, StructureType, TechnologyType, TerrainType, TribeType,
    coords::Coords,
    mapgen::MapGenSettings,
    states::{CityState, StructureState, TechnologyState, TileState, TribeState, UnitState},
};

const SIZE: i32 = 7;
const START_TURN: i32 = 2;
const HOME: i32 = 21;
const DECOY: i32 = 14;
const VILLAGE: i32 = 23;
const VICTIM: i32 = 24;
const REPLY: i32 = 25;
const ENEMY_HOME: i32 = 27;

fn unit(owner: i32, unit_type: UnitType, tile: i32, health: f32) -> UnitState {
    UnitState {
        owner,
        unit_type,
        health,
        coords: Coords::from_index(tile, SIZE),
        home_coords: Some(Coords::from_index(
            if owner == 1 { HOME } else { ENEMY_HOME },
            SIZE,
        )),
        created_turn: START_TURN,
        ..Default::default()
    }
}

fn board(friends: Vec<UnitState>, enemies: Vec<UnitState>) -> Game {
    let mut game = Game::new();
    let state = &mut game.state;
    state.settings.size = SIZE;
    state.settings.version = MapGenSettings::default().version;
    state.settings.turn = START_TURN;
    state.settings.current_player_turn_id = 1;
    state.settings._max_tribe_count = 2;
    state.settings._fow = false;
    state.settings.mode = ModeType::Domination;
    for tile in 0..SIZE * SIZE {
        let owner = match tile {
            HOME => 1,
            ENEMY_HOME => 2,
            _ => 0,
        };
        state.tiles.insert(
            tile,
            TileState {
                coords: Coords::from_index(tile, SIZE),
                owner,
                capital_of: owner,
                terrain_type: TerrainType::Field,
                ..Default::default()
            },
        );
    }
    for tile in [HOME, VILLAGE, ENEMY_HOME] {
        state.structures.insert(
            tile,
            Some(StructureState {
                structure_type: StructureType::Village,
                ..Default::default()
            }),
        );
    }
    for (id, tribe_type, capital, units) in [
        (1, TribeType::Imperius, HOME, friends),
        (2, TribeType::Bardur, ENEMY_HOME, enemies),
    ] {
        state.tribes.insert(
            id,
            TribeState {
                id,
                tribe_type,
                stars: 10,
                starting_tile_coords: Coords::from_index(capital, SIZE),
                cities: vec![CityState {
                    idx: capital,
                    owner: id,
                    ..Default::default()
                }],
                tech_vanilla: vec![TechnologyState {
                    tech_type: TechnologyType::Chivalry,
                    discovered: true,
                    ..Default::default()
                }],
                units,
                ..Default::default()
            },
        );
    }
    game.post_load();
    game
}

fn play(game: &mut Game, stats: &mut KnightStats, action: Action, prediction: Option<u8>) {
    let pending = stats.before(game, &action, prediction);
    let _undo = game
        .play(&action)
        .unwrap_or_else(|error| panic!("{action:?}: {error}"));
    stats.after(pending, game);
}

#[test]
fn village_capture_keeps_recruited_knights_later_kill_and_loss() {
    let mut game = board(
        vec![unit(1, UnitType::Knight, DECOY, 10.0)],
        vec![
            unit(2, UnitType::Warrior, VICTIM, 5.0),
            unit(2, UnitType::Giant, REPLY, 40.0),
        ],
    );
    let mut stats = KnightStats::new(&game);
    play(
        &mut game,
        &mut stats,
        Action::Summon {
            target: HOME,
            unit: UnitType::Knight,
        },
        None,
    );
    for _ in 0..2 {
        play(&mut game, &mut stats, Action::EndTurn, None);
    }
    play(
        &mut game,
        &mut stats,
        Action::Step {
            source: HOME,
            target: VILLAGE,
        },
        None,
    );
    for _ in 0..2 {
        play(&mut game, &mut stats, Action::EndTurn, None);
    }
    let capture_turn = game.turn();
    play(
        &mut game,
        &mut stats,
        Action::Capture {
            source: VILLAGE,
            reward: None,
            revealed_tiles: None,
            technology: None,
        },
        None,
    );
    let capturer = polyfish::functions::get_unit_at(&game.state, VILLAGE).unwrap();
    assert_eq!(capturer.home_coords.map(|coords| coords.idx), Some(VILLAGE));
    assert_eq!(stats.lives.len(), 2);
    assert!(stats.lives[1].live.is_some());
    for _ in 0..2 {
        play(&mut game, &mut stats, Action::EndTurn, None);
    }
    play(
        &mut game,
        &mut stats,
        Action::Attack {
            source: VILLAGE,
            target: VICTIM,
        },
        Some(1),
    );
    play(&mut game, &mut stats, Action::EndTurn, None);
    let lost_turn = game.turn();
    play(
        &mut game,
        &mut stats,
        Action::Attack {
            source: REPLY,
            target: VICTIM,
        },
        None,
    );

    let report = stats.finish();
    let lives = report["lifetimes"].as_array().unwrap();
    assert_eq!(lives.len(), 2);
    let recruit = &lives[1];
    assert_eq!(recruit["recruited"], true);
    assert_eq!(recruit["identity_censored"], false);
    assert_eq!(recruit["first_useful_turn"], capture_turn);
    assert_eq!(recruit["first_useful_kind"], "capture");
    assert_eq!(recruit["captures"], 1);
    assert_eq!(recruit["kills"], 1);
    assert_eq!(recruit["enemy_value_killed"], 2.0);
    assert_eq!(recruit["lost_turn"], lost_turn);
    assert_eq!(recruit["loss_reason"], "combat");
    assert_eq!(lives[0]["recruited"], false);
    assert_eq!(lives[0]["kills"], 0);
    assert_eq!(lives[0]["lost_turn"], Value::Null);
}

#[test]
fn terminal_action_completes_the_knight_chain_and_forecasts() {
    let mut game = board(
        vec![unit(1, UnitType::Knight, VILLAGE, 10.0)],
        vec![
            unit(2, UnitType::Warrior, VICTIM, 5.0),
            unit(2, UnitType::Warrior, REPLY, 5.0),
        ],
    );
    let mut stats = KnightStats::new(&game);
    play(
        &mut game,
        &mut stats,
        Action::Attack {
            source: VILLAGE,
            target: VICTIM,
        },
        Some(2),
    );
    play(
        &mut game,
        &mut stats,
        Action::Attack {
            source: VICTIM,
            target: REPLY,
        },
        Some(1),
    );
    assert!(!game.is_game_over());
    assert!(!stats.chains.values().next().unwrap().complete_turn);

    play(&mut game, &mut stats, Action::Resign, None);
    assert!(game.is_game_over());
    let report = stats.finish();
    let chains = report["chains"].as_array().unwrap();
    assert_eq!(chains.len(), 1);
    assert_eq!(chains[0]["kills"], 2);
    assert_eq!(chains[0]["complete_turn"], true);
    let forecasts = report["forecasts"].as_array().unwrap();
    assert_eq!(forecasts.len(), 2);
    assert_eq!(forecasts[0]["complete_turn"], true);
    assert_eq!(forecasts[0]["realized_remaining"], 2);
    assert_eq!(forecasts[1]["complete_turn"], true);
    assert_eq!(forecasts[1]["realized_remaining"], 1);
}
