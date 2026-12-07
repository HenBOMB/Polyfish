use super::*;
use crate::moves::{BuildMove, HarvestMove, RewardMove, SummonMove};
use crate::moves::{EndTurnMove, StepMove};
use crate::states::{CityState, ResourceState};
use crate::states::{StructureState, TileState, TribeState, UnitState};
use crate::types::{CityRewardType, ResourceType};
use crate::types::{TerrainType, UnitType};

fn board() -> Game {
    board_of_size(5)
}

fn board_of_size(size: i32) -> Game {
    let mut game = Game::new();
    game.state.settings.size = size;
    game.state.settings.current_player_turn_id = 1;
    game.state.settings._fow = false;
    game.state.tiles = Default::default();
    game.state.structures.clear();
    game.state.tribes.clear();
    for idx in 0..size * size {
        game.state.tiles.insert(
            idx,
            TileState {
                coords: crate::coords::Coords::from_index(idx, size),
                terrain_type: TerrainType::Field,
                ..Default::default()
            },
        );
    }
    game.state.tribes.insert(
        1,
        TribeState {
            id: 1,
            ..Default::default()
        },
    );
    game
}

#[test]
fn control_keeps_first_tie_and_suppresses_end_turn() {
    let game = board();
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(StepMove::new(12, 11)),
        Box::new(StepMove::new(12, 13)),
    ];
    assert_eq!(
        Strategist::new(Variant::Control).choose(&game, &moves),
        Some(1)
    );
    assert_eq!(Strategist::new(Variant::Control).choose(&game, &[]), None);
}

#[test]
fn movement_removes_only_friendly_village_bonus() {
    let mut game = board();
    game.state.tiles.get_mut(&11).unwrap().owner = 1;
    game.state.structures.insert(
        11,
        Some(StructureState {
            structure_type: StructureType::Village,
            ..Default::default()
        }),
    );
    game.state
        .tribes
        .get_mut(&1)
        .unwrap()
        .units
        .push(UnitState {
            owner: 1,
            unit_type: UnitType::Warrior,
            coords: crate::coords::Coords::from_index(12, 5),
            ..Default::default()
        });
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(StepMove::new(12, 13)),
        Box::new(StepMove::new(12, 11)),
    ];
    assert_eq!(
        Strategist::new(Variant::Control).choose(&game, &moves),
        Some(1)
    );
    assert_eq!(
        Strategist::new(Variant::Movement).choose(&game, &moves),
        Some(0)
    );
    game.state.tiles.get_mut(&11).unwrap().owner = 0;
    assert_eq!(
        Strategist::new(Variant::Movement).choose(&game, &moves),
        Some(1)
    );
}

fn city(game: &mut Game, idx: i32, progress: i32, population: i32, level: i32) {
    let territory: Vec<_> = (0..game.map_size() * game.map_size())
        .filter(|&tile| tile != idx)
        .collect();
    for tile in game.state.tiles.values_mut() {
        tile.owner = 1;
    }
    game.state.structures.insert(
        idx,
        Some(StructureState {
            structure_type: StructureType::Village,
            level,
            ..Default::default()
        }),
    );
    game.state
        .tribes
        .get_mut(&1)
        .unwrap()
        .cities
        .push(CityState {
            idx,
            owner: 1,
            progress,
            population,
            level,
            production: level,
            _territory: territory,
            ..Default::default()
        });
}

#[test]
fn economy_stops_instead_of_buying_a_useless_road() {
    let mut game = board();
    city(&mut game, 12, 0, 2, 2);
    game.state.tribes.get_mut(&1).unwrap().stars = 5;
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(BuildMove::new(11, StructureType::Road)),
        Box::new(EndTurnMove),
    ];
    assert_eq!(
        Strategist::new(Variant::Movement).choose(&game, &moves),
        Some(0)
    );
    assert_eq!(
        Strategist::new(Variant::Economy).choose(&game, &moves),
        Some(1)
    );
}

#[test]
fn growth_completion_uses_progress_instead_of_lifetime_population() {
    let mut game = board();
    city(&mut game, 12, 0, 9, 3);
    game.state.tribes.get_mut(&1).unwrap().stars = 5;
    game.state.resources.insert(
        11,
        Some(ResourceState {
            resource_type: ResourceType::Fruit,
        }),
    );
    let moves: Vec<Box<dyn Move>> = vec![Box::new(HarvestMove::new(11)), Box::new(EndTurnMove)];
    let mut analysis = analysis::Analysis::default();
    analysis.prepare(&game, &moves);
    let mut economy = economy::Economy::default();
    economy.prepare(&analysis, &moves);
    let partial = economy
        .score(&game, &analysis, moves[0].as_ref(), 0)
        .unwrap();
    game.state.tribes.get_mut(&1).unwrap().cities[0].progress = 3;
    analysis.prepare(&game, &moves);
    economy.prepare(&analysis, &moves);
    let completes = economy
        .score(&game, &analysis, moves[0].as_ref(), 0)
        .unwrap();
    assert!(partial < 40.0, "partial growth scored {partial}");
    assert!(completes > 55.0, "completion scored {completes}");
}

#[test]
fn expansion_assigns_distinct_objectives() {
    let mut game = board();
    for idx in [6, 8] {
        game.state
            .tribes
            .get_mut(&1)
            .unwrap()
            .units
            .push(UnitState {
                owner: 1,
                unit_type: UnitType::Warrior,
                coords: crate::coords::Coords::from_index(idx, 5),
                ..Default::default()
            });
    }
    for idx in [16, 18] {
        game.state.structures.insert(
            idx,
            Some(StructureState {
                structure_type: StructureType::Village,
                ..Default::default()
            }),
        );
    }
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(StepMove::new(6, 11)),
        Box::new(StepMove::new(8, 13)),
        Box::new(EndTurnMove),
    ];
    let mut analysis = analysis::Analysis::default();
    analysis.prepare(&game, &moves);
    assert_ne!(analysis.claims[6], analysis::MISSING);
    assert_ne!(analysis.claims[8], analysis::MISSING);
    assert_ne!(analysis.claims[6], analysis.claims[8]);
}

#[test]
fn economy_advances_on_visible_enemy_city_after_exploration() {
    let mut game = board();
    let enemy = game.state.tiles.get_mut(&14).unwrap();
    enemy.owner = 2;
    enemy.capital_of = 2;
    game.state.structures.insert(
        14,
        Some(StructureState {
            structure_type: StructureType::Village,
            ..Default::default()
        }),
    );
    game.state
        .tribes
        .get_mut(&1)
        .unwrap()
        .units
        .push(UnitState {
            owner: 1,
            unit_type: UnitType::Warrior,
            coords: crate::coords::Coords::from_index(12, 5),
            ..Default::default()
        });
    let moves: Vec<Box<dyn Move>> = vec![Box::new(EndTurnMove), Box::new(StepMove::new(12, 13))];
    assert_eq!(
        Strategist::new(Variant::Economy).choose(&game, &moves),
        Some(1)
    );
}

#[test]
fn saving_preserves_money_for_a_two_input_upgrade() {
    let mut game = board();
    city(&mut game, 12, 1, 3, 2);
    game.state.tribes.get_mut(&1).unwrap().stars = 3;
    for idx in [11, 13] {
        game.state.resources.insert(
            idx,
            Some(ResourceState {
                resource_type: ResourceType::Fruit,
            }),
        );
    }
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(HarvestMove::new(11)),
        Box::new(HarvestMove::new(13)),
        Box::new(EndTurnMove),
    ];
    let mut analysis = analysis::Analysis::default();
    analysis.prepare(&game, &moves);
    let mut economy = economy::Economy::default();
    economy.prepare(&analysis, &moves);
    assert!(economy.reserve > 0);
    assert_eq!(
        Strategist::new(Variant::Economy).choose(&game, &moves),
        Some(2)
    );
}

#[test]
fn full_recruitment_responds_to_local_enemy_but_not_remote_enemy() {
    let mut game = board_of_size(11);
    city(&mut game, 12, 0, 0, 1);
    game.state.tribes.get_mut(&1).unwrap().stars = 10;
    game.state.tribes.insert(
        2,
        TribeState {
            id: 2,
            units: vec![UnitState {
                owner: 2,
                unit_type: UnitType::Warrior,
                coords: crate::coords::Coords::from_index(13, 11),
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(SummonMove::new(12, UnitType::Warrior)),
        Box::new(SummonMove::new(12, UnitType::Defender)),
        Box::new(EndTurnMove),
    ];
    let mut analysis = analysis::Analysis::default();
    analysis.prepare(&game, &moves);
    let mut recruitment = recruitment::Recruitment::default();
    recruitment.prepare(&analysis);
    let threatened = recruitment.score(&analysis, moves[1].as_ref());
    game.state.tribes.get_mut(&2).unwrap().units[0].coords =
        crate::coords::Coords::from_index(120, 11);
    analysis.prepare(&game, &moves);
    recruitment.prepare(&analysis);
    let safe = recruitment.score(&analysis, moves[1].as_ref());
    assert!(threatened > safe + 20.0);
}

#[test]
fn full_recruits_when_city_center_is_not_in_territory_vector() {
    let mut game = board();
    city(&mut game, 12, 0, 0, 1);
    game.state.tribes.get_mut(&1).unwrap().stars = 5;
    assert!(!game.state.tribes[&1].cities[0]._territory.contains(&12));
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(SummonMove::new(12, UnitType::Warrior)),
    ];
    let mut analysis = analysis::Analysis::default();
    analysis.prepare(&game, &moves);
    assert_eq!(analysis.cells[12].city, 0);
    assert_eq!(
        Strategist::new(Variant::Full).choose(&game, &moves),
        Some(1)
    );
}

#[test]
fn full_frees_safe_city_center_for_recruitment_after_fog_clears() {
    let mut game = board();
    city(&mut game, 12, 0, 0, 1);
    game.state
        .tribes
        .get_mut(&1)
        .unwrap()
        .units
        .push(UnitState {
            owner: 1,
            unit_type: UnitType::Warrior,
            coords: crate::coords::Coords::from_index(12, 5),
            ..Default::default()
        });
    let moves: Vec<Box<dyn Move>> = vec![Box::new(EndTurnMove), Box::new(StepMove::new(12, 13))];
    assert_eq!(
        Strategist::new(Variant::Full).choose(&game, &moves),
        Some(1)
    );
}

#[test]
fn all_variants_resolve_rewards_without_ending_the_turn() {
    let mut game = board();
    city(&mut game, 12, 0, 2, 2);
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(RewardMove::new(12, CityRewardType::Workshop)),
        Box::new(RewardMove::new(12, CityRewardType::Explorer)),
    ];
    for variant in [
        Variant::Control,
        Variant::Movement,
        Variant::Expansion,
        Variant::Economy,
        Variant::Full,
    ] {
        assert_eq!(
            Strategist::new(variant).choose(&game, &moves),
            Some(0),
            "{variant:?}"
        );
    }
}

#[test]
fn repeated_selection_preserves_the_observation() {
    let mut game = board();
    city(&mut game, 12, 0, 2, 2);
    game.state.tribes.get_mut(&1).unwrap().stars = 5;
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(SummonMove::new(12, UnitType::Warrior)),
        Box::new(EndTurnMove),
    ];
    let before = serde_json::to_value(&game.state).unwrap();
    for variant in [
        Variant::Control,
        Variant::Movement,
        Variant::Expansion,
        Variant::Economy,
        Variant::Full,
    ] {
        let mut policy = Strategist::new(variant);
        let chosen = policy.choose(&game, &moves);
        for _ in 0..8 {
            assert_eq!(policy.choose(&game, &moves), chosen);
        }
    }
    assert_eq!(serde_json::to_value(&game.state).unwrap(), before);
}

#[test]
fn economy_releases_reserve_after_treasury_changes() {
    let mut game = board();
    city(&mut game, 12, 1, 3, 2);
    game.state.tribes.get_mut(&1).unwrap().stars = 3;
    for idx in [11, 13] {
        game.state.resources.insert(
            idx,
            Some(ResourceState {
                resource_type: ResourceType::Fruit,
            }),
        );
    }
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(HarvestMove::new(11)),
        Box::new(HarvestMove::new(13)),
        Box::new(EndTurnMove),
    ];
    let mut policy = Strategist::new(Variant::Economy);
    assert_eq!(policy.choose(&game, &moves), Some(2));
    game.state.tribes.get_mut(&1).unwrap().stars = 5;
    assert_eq!(policy.choose(&game, &moves), Some(0));
}

#[test]
fn expansion_does_not_claim_a_village_across_a_water_barrier() {
    let mut game = board();
    for idx in [2, 7, 12, 17, 22] {
        game.state.tiles.get_mut(&idx).unwrap().terrain_type = TerrainType::Water;
    }
    game.state.structures.insert(
        8,
        Some(StructureState {
            structure_type: StructureType::Village,
            ..Default::default()
        }),
    );
    game.state
        .tribes
        .get_mut(&1)
        .unwrap()
        .units
        .push(UnitState {
            owner: 1,
            unit_type: UnitType::Warrior,
            coords: crate::coords::Coords::from_index(6, 5),
            ..Default::default()
        });
    let moves: Vec<Box<dyn Move>> = vec![Box::new(StepMove::new(6, 11)), Box::new(EndTurnMove)];
    let mut analysis = analysis::Analysis::default();
    analysis.prepare(&game, &moves);
    assert_eq!(analysis.claims[6], analysis::MISSING);
    assert_eq!(
        Strategist::new(Variant::Economy).choose(&game, &moves),
        Some(1)
    );
}

#[test]
fn reused_policy_reassigns_when_an_objective_disappears() {
    let mut game = board();
    game.state
        .tribes
        .get_mut(&1)
        .unwrap()
        .units
        .push(UnitState {
            owner: 1,
            unit_type: UnitType::Warrior,
            coords: crate::coords::Coords::from_index(12, 5),
            ..Default::default()
        });
    game.state.structures.insert(
        10,
        Some(StructureState {
            structure_type: StructureType::Village,
            ..Default::default()
        }),
    );
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(StepMove::new(12, 11)),
        Box::new(StepMove::new(12, 13)),
        Box::new(EndTurnMove),
    ];
    let mut policy = Strategist::new(Variant::Economy);
    assert_eq!(policy.choose(&game, &moves), Some(0));
    game.state.structures.insert(10, None);
    game.state.structures.insert(
        14,
        Some(StructureState {
            structure_type: StructureType::Village,
            ..Default::default()
        }),
    );
    assert_eq!(policy.choose(&game, &moves), Some(1));
}

#[test]
fn changing_only_the_visible_enemy_changes_the_recruit() {
    let mut game = board();
    city(&mut game, 10, 0, 0, 1);
    game.state.tribes.get_mut(&1).unwrap().stars = 3;
    game.state.tribes.insert(
        2,
        TribeState {
            id: 2,
            units: vec![UnitState {
                owner: 2,
                health: 10.0,
                unit_type: UnitType::Archer,
                coords: crate::coords::Coords::from_index(13, 5),
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let options: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(SummonMove::new(10, UnitType::Warrior)),
        Box::new(SummonMove::new(10, UnitType::Archer)),
        Box::new(SummonMove::new(10, UnitType::Rider)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    assert_eq!(agent.choose(&game, &options), Some(3));
    game.state.tribes.get_mut(&2).unwrap().units[0].unit_type = UnitType::Defender;
    assert_eq!(agent.choose(&game, &options), Some(2));
}

#[test]
fn study_search_masks_unavailable_steps_before_producing_policy_targets() {
    use crate::ai::eval_server::{DummyEvalHandle, Evaluator};
    use crate::ai::gumbel_mcts::GumbelMctsAgent;
    use crate::research::{MatchConfig, Opponent, new_match};
    use crate::{MapSize, TribeType};

    let mut game = new_match(
        MapSize::Tiny,
        [TribeType::Imperius, TribeType::Bardur],
        42,
        MatchConfig::new(Opponent::Human, 2),
    );
    let mut allowed = game.legal_moves();
    allowed.retain(|m| m.move_type() == MoveType::Step);
    assert!(allowed.len() > 2);
    allowed.truncate(2);
    let evaluator = Evaluator::Dummy(DummyEvalHandle::new());
    let mut agent = GumbelMctsAgent::new(&evaluator, 4, 2).with_search_seed(42);
    let (choice, visits) = agent.select_visits_at_root(&mut game, 10, Some(&allowed));
    let chosen = choice.unwrap();
    assert!(allowed.iter().any(|m| m.serialize() == chosen.serialize()));
    assert_eq!(visits.len(), 2);
    assert!((visits.iter().map(|v| v.visits).sum::<f32>() - 1.0).abs() < 1e-5);
    for v in visits {
        assert_eq!(v.move_type, MoveType::Step);
        assert!(allowed.iter().any(|m| m.source_idx().ok() == v.source_idx && m.target_idx().ok() == v.target_idx));
    }
}

#[path = "goal_tests.rs"]
mod goals;

#[test]
fn autonomous_research_follows_an_affordable_path_to_city_growth() {
    use crate::moves::ResearchMove;
    use crate::types::TechnologyType;
    let mut g = board();
    city(&mut g, 12, 4, 12, 4);
    let tribe = g.state.tribes.get_mut(&1).unwrap();
    tribe.stars = 14;
    tribe.tribe_type = crate::TribeType::Imperius;
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(ResearchMove::new(TechnologyType::Hunting)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    assert_eq!(agent.choose(&g, &moves), Some(0));
    g.state.tiles.get_mut(&11).unwrap().terrain_type = TerrainType::Forest;
    assert_eq!(agent.choose(&g, &moves), Some(1));
    assert_eq!(
        agent.choose_with_goal(
            &g,
            &moves,
            Some(&MacroGoal {
                stance: Stance::Save,
                ..Default::default()
            })
        ),
        Some(0)
    );
    g.state.tiles.get_mut(&11).unwrap().owner = 2;
    assert_eq!(agent.choose(&g, &moves), Some(0));
}

#[test]
fn autonomous_population_bonus_and_giant_leave_greedy_and_perfection_untouched() {
    let mut g = board();
    city(&mut g, 12, 0, 9, 4);
    g.state.settings.mode = crate::ModeType::Domination;
    g.state.tribes.get_mut(&1).unwrap().cities[0]
        ._territory
        .truncate(8);
    let rewards = |a, b| -> Vec<Box<dyn Move>> {
        vec![
            Box::new(RewardMove::new(12, a)),
            Box::new(RewardMove::new(12, b)),
        ]
    };
    let population = rewards(CityRewardType::BorderGrowth, CityRewardType::PopGrowth);
    let giant = rewards(CityRewardType::Park, CityRewardType::SuperUnit);
    let mut agent = Strategist::new(Variant::Full);
    assert_eq!(agent.choose(&g, &population), Some(1));
    assert_eq!(
        Strategist::new(Variant::Control).choose(&g, &population),
        Some(0)
    );
    assert_eq!(agent.choose(&g, &giant), Some(1));
    g.state.settings.mode = crate::ModeType::Perfection;
    assert_eq!(agent.choose(&g, &giant), Some(0));
}
