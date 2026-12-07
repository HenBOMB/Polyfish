use super::*;
use crate::moves::{CaptureMove, ResearchMove};
use crate::types::TechnologyType;

fn unit(game: &mut Game, idx: i32) {
    game.state
        .tribes
        .get_mut(&1)
        .unwrap()
        .units
        .push(UnitState {
            owner: 1,
            unit_type: UnitType::Warrior,
            health: 10.0,
            coords: crate::Coords::from_index(idx, 5),
            ..Default::default()
        });
}

fn goal(kind: OrderKind, target: i32) -> MacroGoal {
    MacroGoal {
        orders: vec![(kind, target)],
        ..Default::default()
    }
}

fn village(game: &mut Game, idx: i32, owner: i32) {
    game.state.tiles.get_mut(&idx).unwrap().owner = owner;
    game.state.structures.insert(
        idx,
        Some(StructureState {
            structure_type: StructureType::Village,
            ..Default::default()
        }),
    );
}

#[test]
fn change_or_remove_the_order_without_leaking_assignments() {
    let mut g = board();
    unit(&mut g, 12);
    village(&mut g, 11, 0);
    village(&mut g, 13, 0);
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(StepMove::new(12, 11)),
        Box::new(StepMove::new(12, 13)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    let normal = agent.choose(&g, &moves);
    for (target, expected) in [(13, 2), (11, 1), (13, 2)] {
        assert_eq!(
            agent.choose_with_goal(&g, &moves, Some(&goal(OrderKind::Expand, target))),
            Some(expected)
        );
        assert_eq!(agent.choose_with_goal(&g, &moves, None), normal);
    }
    village(&mut g, 13, 1);
    let stale = goal(OrderKind::Expand, 13);
    assert_eq!(agent.choose_with_goal(&g, &moves, Some(&stale)), Some(1));
    assert_eq!(
        agent.choose_with_goal(&g, &moves, Some(&goal(OrderKind::Attack, i32::MAX))),
        Some(1)
    );
}

#[test]
fn named_capture_wins_even_when_another_is_available() {
    let mut g = board();
    unit(&mut g, 11);
    unit(&mut g, 13);
    village(&mut g, 11, 0);
    village(&mut g, 13, 2);
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(CaptureMove::new(11)),
        Box::new(CaptureMove::new(13)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    assert_eq!(
        agent.choose_with_goal(&g, &moves, Some(&goal(OrderKind::Attack, 13))),
        Some(2)
    );
    assert_eq!(
        agent.choose_with_goal(&g, &moves, Some(&goal(OrderKind::Expand, 11))),
        Some(1)
    );
}

#[test]
fn defend_occupies_and_holds_the_named_center() {
    let mut g = board();
    city(&mut g, 12, 0, 0, 1);
    unit(&mut g, 11);
    village(&mut g, 6, 0);
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(StepMove::new(11, 6)),
        Box::new(StepMove::new(11, 12)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    let defend = goal(OrderKind::Defend, 12);
    assert_eq!(agent.choose_with_goal(&g, &moves, Some(&defend)), Some(2));
    g.state.tribes.get_mut(&1).unwrap().units[0].coords = crate::Coords::from_index(12, 5);
    let moves: Vec<Box<dyn Move>> = vec![Box::new(EndTurnMove), Box::new(StepMove::new(12, 6))];
    assert_eq!(agent.choose_with_goal(&g, &moves, Some(&defend)), Some(0));
    assert_eq!(agent.choose(&g, &moves), Some(1));
}

#[test]
fn same_budget_obeys_different_spending_goals() {
    let mut g = board();
    city(&mut g, 12, 1, 1, 1);
    g.state.tribes.get_mut(&1).unwrap().stars = 5;
    g.state.resources.insert(
        11,
        Some(ResourceState {
            resource_type: ResourceType::Fruit,
        }),
    );
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(HarvestMove::new(11)),
        Box::new(SummonMove::new(12, UnitType::Warrior)),
        Box::new(ResearchMove::new(TechnologyType::Hunting)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    for (stance, expected) in [
        (Stance::Grow, 1),
        (Stance::Arm, 2),
        (Stance::Unlock, 3),
        (Stance::Save, 0),
    ] {
        let directive = MacroGoal {
            stance,
            ..Default::default()
        };
        assert_eq!(
            agent.choose_with_goal(&g, &moves, Some(&directive)),
            Some(expected),
            "{stance:?}"
        );
    }
    let save = MacroGoal {
        stance: Stance::Save,
        save_target: Some(SaveTarget {
            tech: TechnologyType::Forestry,
            structure: StructureType::LumberHut,
            cost: 14,
            tech_cost: 11,
            structure_cost: 3,
            structure_unit_cost: 3,
        }),
        ..Default::default()
    };
    assert_eq!(agent.choose_with_goal(&g, &moves, Some(&save)), Some(3));
    let roundtrip: MacroGoal = serde_json::to_string(&save).unwrap().parse().unwrap();
    assert_eq!(roundtrip, save);
    let mandatory: Vec<Box<dyn Move>> = vec![
        Box::new(RewardMove::new(12, CityRewardType::Workshop)),
        Box::new(RewardMove::new(12, CityRewardType::Explorer)),
    ];
    assert_eq!(
        agent.choose_with_goal(&g, &mandatory, Some(&save)),
        agent.choose(&g, &mandatory)
    );
}

#[test]
fn preparation_pulls_a_free_unit_and_multiple_orders_use_distinct_units() {
    let mut g = board();
    unit(&mut g, 0);
    unit(&mut g, 4);
    village(&mut g, 24, 2);
    village(&mut g, 5, 0);
    village(&mut g, 9, 0);
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(StepMove::new(0, 5)),
        Box::new(StepMove::new(0, 6)),
        Box::new(StepMove::new(4, 9)),
        Box::new(StepMove::new(4, 3)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    let prepare = MacroGoal {
        prepare: Some(PrepareTarget {
            city: 24,
            deficit: 2,
        }),
        ..Default::default()
    };
    assert_eq!(agent.choose_with_goal(&g, &moves, Some(&prepare)), Some(2));
    let mut both = MacroGoal {
        orders: vec![(OrderKind::Expand, 5), (OrderKind::Expand, 9)],
        ..Default::default()
    };
    let choice = agent.choose_with_goal(&g, &moves, Some(&both));
    assert!(matches!(choice, Some(1 | 3)));
    both.orders.reverse();
    assert_eq!(agent.choose_with_goal(&g, &moves, Some(&both)), choice);
    let mut board = analysis::Analysis::default();
    board.prepare(&g, &moves);
    agent.orders.prepare(&g, &board, &moves, &both);
    assert!(agent.orders.priority(&board, moves[1].as_ref()).unwrap() > 10);
    assert!(agent.orders.priority(&board, moves[3].as_ref()).unwrap() > 10);
    assert_eq!(agent.orders.priority(&board, moves[2].as_ref()), None);
    assert_eq!(agent.orders.priority(&board, moves[4].as_ref()), None);
}

#[test]
fn defend_can_recruit_if_nobody_can_reach_the_city() {
    let mut g = board();
    city(&mut g, 12, 0, 0, 1);
    g.state.tribes.get_mut(&1).unwrap().stars = 2;
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(SummonMove::new(12, UnitType::Warrior)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    let mut defend = goal(OrderKind::Defend, 12);
    defend.stance = Stance::Save;
    assert_eq!(agent.choose_with_goal(&g, &moves, Some(&defend)), Some(1));
    defend.orders.clear();
    assert_eq!(agent.choose_with_goal(&g, &moves, Some(&defend)), Some(0));
}

#[test]
fn goal_input_rejects_bad_stances_and_negative_indices() {
    for text in [
        r#"{"stance":"build"}"#,
        r#"{"orders":[["attack",-1]]}"#,
        r#"{"prepare":{"city":1,"deficit":-1}}"#,
        r#"{"order":[["expand",1]]}"#,
    ] {
        assert!(text.parse::<MacroGoal>().is_err());
    }
}

#[test]
fn a_named_attack_can_override_expansion_but_cannot_vacate_a_defended_city() {
    use crate::moves::AttackMove;
    let mut g = board();
    city(&mut g, 12, 0, 0, 1);
    unit(&mut g, 12);
    village(&mut g, 11, 0);
    village(&mut g, 13, 2);
    g.state.tribes.insert(
        2,
        TribeState {
            id: 2,
            units: vec![UnitState {
                owner: 2,
                unit_type: UnitType::Warrior,
                health: 1.0,
                coords: crate::Coords::from_index(13, 5),
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(StepMove::new(12, 11)),
        Box::new(AttackMove::new(12, 13)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    assert_eq!(
        agent.choose_with_goal(&g, &moves, Some(&goal(OrderKind::Attack, 13))),
        Some(2)
    );
    assert_eq!(
        agent.choose_with_goal(&g, &moves, Some(&goal(OrderKind::Defend, 12))),
        Some(0)
    );
    let mut control = Strategist::new(Variant::Control);
    assert_eq!(
        control.choose_with_goal(&g, &moves, Some(&goal(OrderKind::Defend, 12))),
        control.choose(&g, &moves)
    );
}

#[test]
fn two_orders_leave_the_only_available_unit_for_the_second_village() {
    let mut g = board();
    unit(&mut g, 12);
    unit(&mut g, 16);
    village(&mut g, 11, 0);
    village(&mut g, 13, 0);
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(StepMove::new(12, 11)),
        Box::new(StepMove::new(12, 13)),
        Box::new(StepMove::new(16, 11)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    let both = MacroGoal {
        orders: vec![(OrderKind::Expand, 11), (OrderKind::Expand, 13)],
        ..Default::default()
    };
    assert!(matches!(
        agent.choose_with_goal(&g, &moves, Some(&both)),
        Some(2 | 3)
    ));
}

#[test]
fn affordable_target_precedes_a_capture_that_would_raise_the_price() {
    use crate::states::TechnologyState;
    let mut g = board();
    city(&mut g, 12, 0, 0, 1);
    let tribe = g.state.tribes.get_mut(&1).unwrap();
    tribe.stars = 5;
    tribe.tech_vanilla.push(TechnologyState {
        tech_type: TechnologyType::Basic,
        discovered: true,
        discovered_turn: 0,
    });
    unit(&mut g, 11);
    village(&mut g, 11, 0);
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(CaptureMove::new(11)),
        Box::new(ResearchMove::new(TechnologyType::Riding)),
    ];
    let mut agent = Strategist::new(Variant::Full);
    let goal: MacroGoal =
        r#"{"stance":"save","save_target":{"tech":"Riding"},"orders":[["expand",11]]}"#
            .parse()
            .unwrap();
    assert_eq!(agent.choose_with_goal(&g, &moves, Some(&goal)), Some(2));
}

#[test]
fn eight_stars_per_turn_protects_prior_savings_across_decisions() {
    let mut g = board();
    for i in 0..6 {
        city(&mut g, i, 0, 0, 1);
    }
    let tribe = g.state.tribes.get_mut(&1).unwrap();
    for tech_type in [
        TechnologyType::Basic,
        TechnologyType::Hunting,
        TechnologyType::Forestry,
    ] {
        tribe.tech_vanilla.push(crate::states::TechnologyState {
            tech_type,
            discovered: true,
            discovered_turn: 0,
        });
    }
    let price = crate::functions::get_tech_cost(tribe, TechnologyType::Mathematics);
    assert_eq!(price, 22);
    let mut agent = Strategist::new(Variant::Full);
    let mut budget = TechnologyBudget::new(8).unwrap();
    let goal = MacroGoal::save_for_technology(TechnologyType::Mathematics);
    let mut moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(SummonMove::new(0, UnitType::Warrior)),
    ];
    for (turn, stars, floor) in [(0, 10, 8), (1, 18, 16), (2, 26, 24)] {
        g.state.settings.turn = turn;
        g.state.tribes.get_mut(&1).unwrap().stars = stars;
        let directive = budget.goal_for_decision(&g, &goal);
        assert_eq!(directive.reserve_stars, Some(floor));
        if stars >= price {
            moves.push(Box::new(ResearchMove::new(TechnologyType::Mathematics)));
            assert_eq!(
                agent.choose_with_goal(&g, &moves, Some(&directive)),
                Some(2)
            );
        } else {
            assert_eq!(
                agent.choose_with_goal(&g, &moves, Some(&directive)),
                Some(1)
            );
            g.state.tribes.get_mut(&1).unwrap().stars -= 2;
            let again = budget.goal_for_decision(&g, &goal);
            assert_eq!(again.reserve_stars, Some(floor));
            assert_eq!(agent.choose_with_goal(&g, &moves, Some(&again)), Some(0));
        }
    }
    budget.record_research(price);
    assert_eq!(budget.goal_for_decision(&g, &goal).reserve_stars, Some(2));
    assert_eq!(
        budget
            .goal_for_decision(&g, &MacroGoal::save_for_technology(TechnologyType::Trade))
            .reserve_stars,
        Some(8)
    );
}
