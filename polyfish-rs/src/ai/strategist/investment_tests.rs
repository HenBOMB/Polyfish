use super::*;
use crate::states::{CityState, TechnologyState};

fn fixture() -> (Growth, Analysis, TribeState, Game) {
    let mut analysis = Analysis::default();
    analysis.size = 5;
    analysis.player = 1;
    analysis.stars = 30;
    analysis
        .cells
        .resize(25, super::super::super::analysis::Cell::default());
    analysis.neighbors.resize(25, [MISSING; 8]);
    analysis.neighbors[6][0] = 5;
    analysis.neighbors[6][1] = 7;
    analysis
        .cities
        .push(super::super::super::analysis::CityInfo { idx: 12, need: 6 });
    for idx in [5, 6, 7, 12] {
        analysis.cells[idx].owner = 1;
        analysis.cells[idx].city = 0;
        analysis.cells[idx].terrain = if idx == 5 || idx == 7 {
            TerrainType::Mountain
        } else {
            TerrainType::Field
        };
    }
    analysis.cells[12].structure = Some(StructureType::Village);
    let mut growth = Growth::default();
    for target in [5, 7] {
        growth.inputs.push(Input {
            city: 0,
            target,
            structure: Some(StructureType::Mine),
            cost: 5,
            population: 2,
            technology: TechnologyType::Mining,
            action: Some(target),
        });
    }
    let tribe = TribeState {
        tribe_type: crate::TribeType::Imperius,
        cities: vec![CityState {
            idx: 12,
            level: 4,
            _territory: vec![5, 6, 7, 12],
            ..Default::default()
        }],
        tech_vanilla: [
            TechnologyType::Climbing,
            TechnologyType::Mining,
            TechnologyType::Smithery,
        ]
        .into_iter()
        .map(|tech_type| TechnologyState {
            tech_type,
            discovered: true,
            ..Default::default()
        })
        .collect(),
        ..Default::default()
    };
    (growth, analysis, tribe, Game::new())
}

#[test]
fn mine_forge_bundle_counts_each_cost_and_population_once() {
    let (mut growth, analysis, tribe, game) = fixture();
    growth.adjacency_investments(&game, &analysis, &tribe, 30);
    let candidate = growth
        .investments
        .iter()
        .find(|candidate| candidate.key.technology == TechnologyType::Smithery)
        .unwrap();
    assert_eq!(candidate.cost, 15);
    assert_eq!(candidate.population, 8);
    assert!(candidate.key.giant);
}

#[test]
fn forge_bundle_requires_legal_site_and_affordable_supports() {
    let (mut growth, mut analysis, tribe, game) = fixture();
    growth.adjacency_investments(&game, &analysis, &tribe, 14);
    assert!(growth.investments.is_empty());
    analysis.cells[6].terrain = TerrainType::Mountain;
    growth.adjacency_investments(&game, &analysis, &tribe, 30);
    assert!(growth.investments.is_empty());
}

fn military_board(enemies: UnitType) -> Game {
    use crate::states::{TileState, UnitState};
    let mut game = Game::new();
    game.state.settings.size = 7;
    game.state.settings.current_player_turn_id = 1;
    game.state.settings._fow = false;
    game.state.tiles = Default::default();
    game.state.tribes.clear();
    game.state.structures.clear();
    for idx in 0..49 {
        game.state.tiles.insert(
            idx,
            TileState {
                owner: 1,
                terrain_type: TerrainType::Field,
                coords: crate::coords::Coords::from_index(idx, 7),
                ..Default::default()
            },
        );
    }
    let make_unit = |owner, kind, idx| UnitState {
        owner,
        unit_type: kind,
        health: get_unit_setting(kind).health,
        coords: crate::coords::Coords::from_index(idx, 7),
        ..Default::default()
    };
    game.state.tribes.insert(
        1,
        TribeState {
            id: 1,
            tribe_type: crate::TribeType::Imperius,
            stars: 60,
            cities: vec![CityState {
                idx: 24,
                owner: 1,
                level: 4,
                production: 4,
                ..Default::default()
            }],
            units: [0, 1, 25]
                .into_iter()
                .map(|idx| {
                    make_unit(
                        1,
                        if idx == 25 {
                            UnitType::Warrior
                        } else {
                            UnitType::Archer
                        },
                        idx,
                    )
                })
                .collect(),
            tech_vanilla: [
                TechnologyType::Climbing,
                TechnologyType::Mining,
                TechnologyType::Riding,
                TechnologyType::FreeSpirit,
            ]
            .into_iter()
            .map(|tech_type| TechnologyState {
                tech_type,
                discovered: true,
                ..Default::default()
            })
            .collect(),
            ..Default::default()
        },
    );
    game.state.tribes.insert(
        2,
        TribeState {
            id: 2,
            units: [26, 27, 20]
                .into_iter()
                .map(|idx| make_unit(2, enemies, idx))
                .collect(),
            ..Default::default()
        },
    );
    game
}

fn research_score(game: &Game, technology: TechnologyType, stage: u8) -> (f32, Growth) {
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(crate::moves::EndTurnMove),
        Box::new(crate::moves::ResearchMove::new(technology)),
        Box::new(SummonMove::new(24, UnitType::Warrior)),
    ];
    let mut analysis = Analysis::default();
    analysis.prepare(game, &moves);
    let mut economy = Economy::default();
    economy.prepare(&analysis, &moves);
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&analysis, 0, stage);
    recruitment.prepare_turn(&analysis, 1, stage);
    let mut growth = Growth::default();
    growth.prepare(game, &analysis, &moves, &economy, &recruitment, stage);
    (
        growth.score(game, &analysis, moves[1].as_ref(), 1, -1.0),
        growth,
    )
}

#[test]
fn knight_research_needs_clustered_ranged_targets_and_stage_four() {
    let mut game = military_board(UnitType::Archer);
    assert!(
        research_score(&game, TechnologyType::Chivalry, 4).0 <= 0.0,
        "city exposed to lethal fire"
    );
    for u in &mut game.state.tribes.get_mut(&2).unwrap().units {
        u.health = 5.0;
    }
    let (score, growth) = research_score(&game, TechnologyType::Chivalry, 4);
    assert!(score > 0.0, "candidates={}", growth.investments.len());
    assert!(
        growth
            .investments
            .iter()
            .any(|candidate| candidate.unit == Some(UnitType::Knight))
    );
    assert!(research_score(&game, TechnologyType::Chivalry, 3).0 <= 0.0);
    assert!(
        research_score(
            &military_board(UnitType::Defender),
            TechnologyType::Chivalry,
            4
        )
        .0 <= 0.0
    );
}

#[test]
fn sword_research_requires_repeated_mobile_pressure() {
    let (positive, growth) = research_score(
        &military_board(UnitType::Rider),
        TechnologyType::Smithery,
        3,
    );
    assert!(positive > 0.0, "candidates={}", growth.investments.len());
    assert!(
        growth
            .investments
            .iter()
            .any(|candidate| candidate.unit == Some(UnitType::Swordsman))
    );
    assert!(
        research_score(
            &military_board(UnitType::Defender),
            TechnologyType::Smithery,
            3
        )
        .0 <= 0.0
    );
}
