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

#[test]
fn autonomous_savings_protect_stars_from_paid_abilities() {
    use crate::moves::abilities::{
        BurnForestMove, EnchantAnimalMove, GrowForestMove, diplomacy::EstablishEmbassyMove,
    };
    use crate::version_sync::GameVersion;

    let mut game = Game::new();
    let mut analysis = Analysis::default();
    let mut growth = Growth::default();
    growth.stage = 3;
    growth.savings.floor = 12;
    for (version, burn_cost, enchant_cost) in [
        (GameVersion::AquarionRework, 4, 2),
        (GameVersion::CymantiRework, 3, 1),
    ] {
        game.state.settings.version = version as i32;
        let actions: [(Box<dyn Move>, i32); 4] = [
            (Box::new(EstablishEmbassyMove::new(0, 2)), 5),
            (Box::new(GrowForestMove::new(0)), 5),
            (Box::new(BurnForestMove::new(0)), burn_cost),
            (Box::new(EnchantAnimalMove::new(0)), enchant_cost),
        ];
        for (action, cost) in actions {
            analysis.stars = growth.savings.floor + cost - 1;
            assert_eq!(
                growth.score(&game, &analysis, action.as_ref(), 0, 10.0),
                -1.0
            );
            analysis.stars += 1;
            assert_eq!(
                growth.score(&game, &analysis, action.as_ref(), 0, 10.0),
                10.0
            );
        }
    }
}

#[test]
fn only_full_rejects_voluntary_embassy_destruction() {
    use crate::ai::strategist::{Strategist, Variant};
    use crate::moves::{EndTurnMove, abilities::diplomacy::DestroyEmbassyMove};

    let game = military_board(UnitType::Defender);
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(DestroyEmbassyMove::new(26, 2)),
    ];
    assert_eq!(
        Strategist::new(Variant::Full).choose(&game, &moves),
        Some(0)
    );
    assert_eq!(
        Strategist::new(Variant::Economy).choose(&game, &moves),
        Some(1)
    );
    assert_eq!(
        Strategist::new(Variant::Control).choose(&game, &moves),
        Some(1)
    );
    #[cfg(feature = "strategist-study")]
    for stage in 1..=6 {
        let mut policy = Strategist::new(Variant::Full).with_study_stage(stage);
        let mut fork = policy.fork();
        let expected = Some(usize::from(stage < 3));
        assert_eq!(policy.choose(&game, &moves), expected);
        assert_eq!(fork.choose(&game, &moves), expected);
    }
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
#[test]
fn distant_smithery_cannot_displace_an_affordable_response() {
    let mut game = military_board(UnitType::Rider);
    let tribe = game.state.tribes.get_mut(&1).unwrap();
    tribe.tech_vanilla.clear();
    tribe.tech_vanilla.push(TechnologyState {
        tech_type: TechnologyType::Organization,
        discovered: true,
        ..Default::default()
    });
    let cheap = Route::new(tribe, TechnologyType::Strategy).unwrap();
    let expensive = Route::new(tribe, TechnologyType::Smithery).unwrap();
    assert_eq!((cheap.len, expensive.len), (1, 3));
    tribe.stars = cheap.cost + get_unit_setting(UnitType::Defender).cost;
    assert!(tribe.stars < expensive.cost);
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(crate::moves::EndTurnMove),
        Box::new(crate::moves::ResearchMove::new(TechnologyType::Strategy)),
        Box::new(crate::moves::ResearchMove::new(TechnologyType::Climbing)),
    ];
    let mut agent = crate::ai::strategist::Strategist::new(crate::ai::strategist::Variant::Full);
    assert_eq!(agent.choose(&game, &moves), Some(1));
}

#[test]
fn smithery_forge_and_sword_share_a_single_research_bill() {
    let mut game = military_board(UnitType::Rider);
    let mut analysis = Analysis::default();
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(crate::moves::EndTurnMove),
        Box::new(crate::moves::ResearchMove::new(TechnologyType::Smithery)),
    ];
    let price = Route::new(&game.state.tribes[&1], TechnologyType::Smithery)
        .unwrap()
        .cost;
    let forge = get_structure_setting(StructureType::Forge).cost.unwrap();
    let sword = get_unit_setting(UnitType::Swordsman).cost;
    for spare in [-1, 0] {
        game.state.tribes.get_mut(&1).unwrap().stars = price + forge + sword + spare;
        analysis.prepare(&game, &moves);
        analysis.income = 0;
        let mut recruitment = Recruitment::default();
        recruitment.prepare_turn(&analysis, 1, 4);
        recruitment.prepare_turn(&analysis, 2, 4);
        let mut growth = Growth::default();
        growth.stage = 4;
        growth.investments.push(Investment {
            key: Key {
                technology: TechnologyType::Smithery,
                city: 24,
                unit: None,
                giant: true,
            },
            cost: price + forge,
            benefit: 28.,
            action: None,
            technology: Some(TechnologyType::Smithery),
            source: 24,
            unit: None,
            population: 6,
        });
        growth.prepare_investments(&game, &analysis, &moves, &recruitment, false);
        let military = growth
            .investments
            .iter()
            .find(|p| p.unit == Some(UnitType::Swordsman) && p.population == 0)
            .unwrap();
        let combined = growth
            .investments
            .iter()
            .find(|p| p.unit == Some(UnitType::Swordsman) && p.population == 6);
        assert_eq!(combined.is_some(), spare == 0);
        if let Some(combined) = combined {
            assert_eq!(combined.cost, price + forge + sword);
            assert_eq!(combined.benefit, military.benefit + 28.);
        }
    }
}
