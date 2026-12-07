use super::*;
use crate::ai::strategist::{Strategist, Variant};
use crate::coords::Coords;
use crate::moves::{AttackMove, MoveExecution, StepMove, generate_legal_moves};
use crate::states::{TileState, TribeState};

fn unit(owner: i32, kind: UnitType, idx: i32, health: f32) -> UnitState {
    UnitState {
        owner,
        unit_type: kind,
        health,
        coords: Coords::from_index(idx, 7),
        ..Default::default()
    }
}

fn board() -> Game {
    let mut game = Game::new();
    game.state.settings.size = 7;
    game.state.settings.version = crate::mapgen::MapGenSettings::default().version;
    game.state.settings.current_player_turn_id = 1;
    game.state.settings._fow = false;
    game.state.tiles = Default::default();
    game.state.structures.clear();
    game.state.resources.clear();
    game.state.tribes.clear();
    for idx in 0..49 {
        game.state.tiles.insert(
            idx,
            TileState {
                coords: Coords::from_index(idx, 7),
                terrain_type: TerrainType::Field,
                explorers: [1, 2].into_iter().collect(),
                ..Default::default()
            },
        );
    }
    game.state.tribes.insert(
        1,
        TribeState {
            id: 1,
            units: vec![unit(1, UnitType::Knight, 22, 10.0)],
            ..Default::default()
        },
    );
    game.state.tribes.insert(
        2,
        TribeState {
            id: 2,
            units: [15, 24, 25, 26]
                .map(|idx| unit(2, UnitType::Warrior, idx, 5.0))
                .to_vec(),
            ..Default::default()
        },
    );
    game.post_load();
    game
}

fn turn(game: &mut Game) -> Vec<(MoveType, usize, usize)> {
    let mut policy = Strategist::new(Variant::Full);
    let mut trace = Vec::new();
    for _ in 0..32 {
        let moves = generate_legal_moves(&game.state);
        let index = policy.choose(game, &moves).expect("must reach EndTurn");
        let action = &moves[index];
        let kind = action.move_type();
        trace.push((
            kind,
            action.source_idx().unwrap_or(MISSING),
            action.target_idx().unwrap_or(MISSING),
        ));
        if kind == MoveType::EndTurn {
            return trace;
        }
        action
            .execute(&mut game.state, MoveExecution::INTERNAL)
            .unwrap();
    }
    panic!("turn did not end: {trace:?}");
}

#[test]
fn full_turn_moves_into_executable_chain_then_rechecks_each_kill() {
    let mut game = board();
    let trace = turn(&mut game);
    assert_eq!(trace[0].0, MoveType::Step, "{trace:?}");
    let attacks: Vec<_> = trace
        .iter()
        .filter(|entry| entry.0 == MoveType::Attack)
        .collect();
    assert_eq!(attacks.len(), 3, "{trace:?}");
    assert_eq!(
        attacks.iter().map(|entry| entry.2).collect::<Vec<_>>(),
        vec![24, 25, 26]
    );
    assert_eq!(game.state.tribes[&2].units.len(), 1);
    assert_eq!(trace.last().unwrap().0, MoveType::EndTurn);
}

#[test]
fn opportunity_requires_accessible_killable_clusters() {
    let mut game = board();
    game.state.tribes.get_mut(&1).unwrap().units.clear();
    let mut analysis = Analysis::default();
    analysis.prepare(&game, &[]);
    assert_eq!(opportunity(&analysis, 22), 3);
    for row in 0..7 {
        game.state
            .tiles
            .get_mut(&(row * 7 + 2))
            .unwrap()
            .terrain_type = TerrainType::Water;
    }
    analysis.prepare(&game, &[]);
    assert_eq!(opportunity(&analysis, 22), 0);
    for enemy in &mut game.state.tribes.get_mut(&2).unwrap().units {
        enemy.unit_type = UnitType::Defender;
        enemy.health = 15.0;
    }
    analysis.prepare(&game, &[]);
    assert_eq!(opportunity(&analysis, 22), 0);
}

#[test]
fn full_turn_cannot_chain_through_an_impassable_barrier() {
    let mut game = board();
    for row in 0..7 {
        game.state
            .tiles
            .get_mut(&(row * 7 + 2))
            .unwrap()
            .terrain_type = TerrainType::Water;
    }
    let trace = turn(&mut game);
    assert!(
        trace
            .iter()
            .filter(|entry| entry.0 == MoveType::Attack)
            .all(|entry| entry.2 == 15),
        "{trace:?}"
    );
    assert!(
        game.state.tribes[&2]
            .units
            .iter()
            .any(|u| u.coords.idx == 24)
    );
    assert_eq!(trace.last().unwrap().0, MoveType::EndTurn);
}

#[test]
fn current_health_defense_and_capture_priority_are_respected() {
    let mut game = board();
    let mut analysis = Analysis::default();
    analysis.prepare(&game, &[]);
    assert_eq!(score(&game, &analysis, &StepMove::new(22, 23), 99.0), 99.0);
    game.state.tribes.get_mut(&1).unwrap().units[0].health = 1.0;
    analysis.prepare(&game, &[]);
    assert_eq!(score(&game, &analysis, &StepMove::new(22, 23), 20.0), 20.0);
    assert_eq!(
        score(&game, &analysis, &AttackMove::new(22, 15), 30.0),
        30.0
    );
    let trace = turn(&mut game);
    assert!(
        trace
            .iter()
            .filter(|entry| entry.0 == MoveType::Attack)
            .count()
            <= 1,
        "{trace:?}"
    );
    assert_eq!(trace.last().unwrap().0, MoveType::EndTurn);
}

#[test]
fn kill_advance_uses_bridges_and_stops_persist_on_embark() {
    let mut game = board();
    game.state.tribes.get_mut(&2).unwrap().units = vec![
        unit(2, UnitType::Warrior, 23, 5.0),
        unit(2, UnitType::Warrior, 21, 5.0),
    ];
    game.state.tiles.get_mut(&23).unwrap().terrain_type = TerrainType::Water;
    let mut analysis = Analysis::default();
    analysis.prepare(&game, &[]);
    assert_eq!(projected(&game, &analysis, &AttackMove::new(22, 23)), 2);
    game.state.structures.insert(
        23,
        Some(crate::states::StructureState {
            structure_type: StructureType::Bridge,
            ..Default::default()
        }),
    );
    analysis.prepare(&game, &[]);
    assert_eq!(projected(&game, &analysis, &AttackMove::new(22, 23)), 1);
    game.state
        .structures
        .get_mut(&23)
        .unwrap()
        .as_mut()
        .unwrap()
        .structure_type = StructureType::Port;
    game.state.tiles.get_mut(&23).unwrap().owner = 1;
    analysis.prepare(&game, &[]);
    assert_eq!(projected(&game, &analysis, &AttackMove::new(22, 23)), 1);
}
#[cfg(frozen_strategist)]
#[test]
fn compare_clustered_archers_with_the_frozen_policy() {
    use crate::ai::incumbent;
    let mut chains = [0; 2];
    for orientation in 0..8 {
        for revision in 0..2 {
            let mut game = board();
            for tribe in game.state.tribes.values_mut() {
                for u in &mut tribe.units {
                    if u.owner == 2 {
                        u.unit_type = UnitType::Archer;
                    }
                    let i = u.coords.idx;
                    let (mut x, mut y) = (i % 7, i / 7);
                    if orientation & 1 != 0 {
                        x = 6 - x;
                    }
                    if orientation & 2 != 0 {
                        y = 6 - y;
                    }
                    if orientation & 4 != 0 {
                        std::mem::swap(&mut x, &mut y);
                    }
                    u.coords = Coords::from_index(7 * y + x, 7);
                }
            }
            for (_, tile) in &mut game.state.tiles {
                tile._unit_owner_id = None;
            }
            game.post_load();
            let mut old = incumbent::Strategist::new(incumbent::Variant::Full);
            let mut new = Strategist::new(Variant::Full);
            let mut completed = false;
            for _ in 0..32 {
                let moves = generate_legal_moves(&game.state);
                let index = if revision == 0 {
                    old.choose(&game, &moves)
                } else {
                    new.choose(&game, &moves)
                }
                .unwrap();
                let action = &moves[index];
                if action.move_type() == MoveType::EndTurn {
                    completed = true;
                    break;
                }
                let _undo = action
                    .execute(&mut game.state, MoveExecution::INTERNAL)
                    .unwrap();
            }
            assert!(completed);
            if game.state.tribes[&2].units.len() <= 1 {
                chains[revision] += 1;
            }
        }
    }
    eprintln!("Three-kill turns on eight orientations: {chains:?}");
    assert_eq!(chains[1], 8);
    assert!(chains[1] > chains[0]);
}
