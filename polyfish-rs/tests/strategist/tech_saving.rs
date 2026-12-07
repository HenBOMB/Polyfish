use super::*;
use polyfish::settings::technology::has_technology;
use polyfish::types::TechnologyType::{self, *};

fn save_for(tech: TechnologyType) -> MacroGoal {
    format!(r#"{{"stance":"save","save_target":{{"tech":"{tech:?}"}}}}"#)
        .parse()
        .unwrap()
}

fn learned(g: &Game, tech: TechnologyType) -> bool {
    has_technology(&g.state.tribes[&1].tech_vanilla, tech)
}

#[test]
fn buys_prerequisites_across_turns_and_releases_the_reserve() {
    let mut g = game(42);
    let mut agent = FixedOpponent::Strategist.agent();
    let goal = save_for(Mathematics);
    g.state.tribes.get_mut(&1).unwrap().stars = 1;
    let mut purchased = Vec::new();
    let mut banked = false;
    for _ in 0..16 {
        let commands = directed_turn(&mut g, &mut agent, Some(&goal));
        let mut bought = false;
        for command in commands {
            match command {
                Action::Research { technology } => {
                    purchased.push(technology);
                    bought = true;
                    if technology == Mathematics {
                        break;
                    }
                }
                Action::Harvest { .. }
                | Action::Build { .. }
                | Action::Summon { .. }
                | Action::Upgrade { .. } => panic!("spent while saving: {command:?}"),
                _ => {}
            }
        }
        if learned(&g, Mathematics) {
            break;
        }
        banked |= !bought && g.state.tribes[&1].stars > 0;
        let _undo = g.decision().play(&Action::EndTurn).unwrap();
    }
    assert!(banked);
    assert_eq!(purchased, [Hunting, Forestry, Mathematics]);
    let _undo = g.decision().play(&Action::EndTurn).unwrap();
    g.state.tribes.get_mut(&1).unwrap().stars = 18;
    let free = directed_turn(&mut g.clone(), &mut agent, None);
    assert!(free.iter().any(|a| matches!(
        a,
        Action::Build { .. }
            | Action::Research { .. }
            | Action::Summon { .. }
            | Action::Harvest { .. }
    )));
    assert_eq!(directed_turn(&mut g, &mut agent, Some(&goal)), free);
}

#[test]
fn changing_or_cancelling_an_unfinished_technology_goal_releases_the_old_plan() {
    let mut g = game(43);
    let mut agent = FixedOpponent::Strategist.agent();
    g.state.tribes.get_mut(&1).unwrap().stars = 4;
    let waiting = directed_turn(&mut g, &mut agent, Some(&save_for(Mathematics)));
    assert!(!waiting.iter().any(|a| matches!(a, Action::Research { .. })));
    let _undo = g.decision().play(&Action::EndTurn).unwrap();
    let control = directed_turn(&mut g.clone(), &mut FixedOpponent::Strategist.agent(), None);
    assert_eq!(directed_turn(&mut g.clone(), &mut agent, None), control);
    let switched = directed_turn(&mut g, &mut agent, Some(&save_for(Trade)));
    assert!(matches!(
        switched.first(),
        Some(Action::Research { technology: Riding })
    ));
}

#[test]
fn resolves_tribe_replacements_and_the_live_discount() {
    let mut g = research::new_match(
        MapSize::Tiny,
        [TribeType::Cymanti, TribeType::Bardur],
        27,
        MatchConfig::new(Opponent::Human, 2),
    );
    let mut agent = FixedOpponent::Strategist.agent();
    g.state.tribes.get_mut(&1).unwrap().stars = 18;
    let turn = directed_turn(&mut g, &mut agent, Some(&save_for(Philosophy)));
    let chain: Vec<_> = turn
        .iter()
        .filter_map(|a| {
            if let Action::Research { technology } = a {
                Some(*technology)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(chain, [Climbing, Rituals, Philosophy]);
    let _undo = g.decision().play(&Action::EndTurn).unwrap();
    let cost = polyfish::functions::get_tech_cost(&g.state.tribes[&1], Riding);
    assert_eq!(cost, 4);
    g.state.tribes.get_mut(&1).unwrap().stars = cost;
    let discounted = directed_turn(&mut g, &mut agent, Some(&save_for(Riding)));
    assert!(matches!(
        discounted.first(),
        Some(Action::Research { technology: Riding })
    ));
}

#[test]
fn accepts_legacy_ids_and_rejects_unknown_technology_names() {
    let numeric: MacroGoal = r#"{"stance":"save","save_target":{"tech":16}}"#.parse().unwrap();
    assert_eq!(numeric, save_for(Forestry));
    assert_eq!(numeric, MacroGoal::save_for_technology(Forestry));
    assert_eq!(
        serde_json::from_str::<MacroGoal>(&serde_json::to_string(&numeric).unwrap()).unwrap(),
        numeric
    );
    assert!(
        r#"{"stance":"save","save_target":{"tech":"Forestryy"}}"#
            .parse::<MacroGoal>()
            .is_err()
    );
}

#[test]
fn unreachable_target_does_not_freeze_spending_and_backward_research_works() {
    let mut agent = FixedOpponent::Strategist.agent();
    let mut g = research::new_match(
        MapSize::Tiny,
        [TribeType::Aquarion, TribeType::Bardur],
        27,
        MatchConfig::new(Opponent::Human, 2),
    );
    g.state.tribes.get_mut(&1).unwrap().stars = 10;
    assert_eq!(
        directed_turn(&mut g.clone(), &mut agent, Some(&save_for(Trade))),
        directed_turn(&mut g, &mut agent, None)
    );

    let mut g = research::new_match(
        MapSize::Tiny,
        [TribeType::Vengir, TribeType::Bardur],
        27,
        MatchConfig::new(Opponent::Human, 2),
    );
    g.state.tribes.get_mut(&1).unwrap().stars = 6;
    let commands = directed_turn(&mut g, &mut agent, Some(&save_for(Mining)));
    assert!(matches!(
        commands.first(),
        Some(Action::Research { technology: Mining })
    ));
}

#[test]
#[ignore = "paired 32-map technology purchase diagnostic"]
fn report_technology_saving() {
    let targets = [Riding, Forestry, Mathematics];
    let mut baseline = [0; 3];
    let mut bought = [0; 3];
    let mut acquired = [0; 3];
    let mut missed = [0; 3];
    let mut turns: [Vec<i32>; 3] = Default::default();
    for seed in 801..833 {
        for experiment in std::iter::once(None).chain(targets.into_iter().enumerate().map(Some)) {
            let goal = experiment.map(|(_, tech)| save_for(tech));
            let mut g = game(seed);
            let mut agent = FixedOpponent::Strategist.agent();
            let mut opponent = FixedOpponent::Strategist.agent();
            for turn in 1..=15 {
                if polyfish::functions::is_game_over(&g.state) {
                    break;
                }
                let commands = directed_turn(&mut g, &mut agent, goal.as_ref());
                if let Some((i, tech)) = experiment {
                    if commands.iter().any(
                        |m| matches!(m, Action::Research { technology } if *technology == tech),
                    ) {
                        bought[i] += 1;
                        turns[i].push(turn);
                        break;
                    }
                    if learned(&g, tech) {
                        acquired[i] += 1;
                        break;
                    }
                    if !polyfish::functions::is_game_over(&g.state) {
                        let tribe = &g.state.tribes[&1];
                        let chain: &[_] = match tech {
                            Riding => &[Riding],
                            Forestry => &[Hunting, Forestry],
                            Mathematics => &[Hunting, Forestry, Mathematics],
                            _ => unreachable!(),
                        };
                        let next = *chain.iter().find(|&&t| !learned(&g, t)).unwrap();
                        if tribe.stars >= polyfish::functions::get_tech_cost(tribe, next) {
                            missed[i] += 1;
                        }
                    }
                } else {
                    // Count actual purchases once, excluding technologies granted by a ruin.
                    for (i, tech) in targets.iter().enumerate() {
                        if commands.iter().any(
                            |m| matches!(m, Action::Research { technology } if technology == tech),
                        ) {
                            baseline[i] += 1;
                        }
                    }
                }
                if polyfish::functions::is_game_over(&g.state) {
                    break;
                }
                directed_turn(&mut g, &mut opponent, None);
            }
        }
    }
    for (i, tech) in targets.into_iter().enumerate() {
        turns[i].sort_unstable();
        println!(
            "{tech:?} autonomous={} purchased={} free={} missed_affordable_endings={} purchase_turns={:?}",
            baseline[i], bought[i], acquired[i], missed[i], turns[i]
        );
        assert_eq!(missed[i], 0);
        assert_eq!(bought[i] + acquired[i], 32);
    }
}

#[test]
fn paced_saving_recruits_with_surplus_and_buys_at_the_first_opportunity() {
    use polyfish::ai::strategist::TechnologyBudget;
    use polyfish::ai::strategist_input::{check_saving_pace, select_for_study};
    let mut g = game(42);
    let mut agent = FixedOpponent::Strategist.agent();
    let goal = save_for(Riding);
    assert!(check_saving_pace(Some(&goal), Some(2)).is_ok());
    assert!(check_saving_pace(Some(&goal), Some(0)).is_err());
    assert!(check_saving_pace(None, Some(2)).is_err());
    let mut budget = TechnologyBudget::new(2).unwrap();
    g.state.tribes.get_mut(&1).unwrap().stars = 4;
    let strict = directed_turn(&mut g.clone(), &mut agent, Some(&goal));
    assert!(!strict.iter().any(|m| matches!(m, Action::Summon { .. })));
    let mut turns = Vec::new();
    for _ in 0..5 {
        let mut commands = Vec::new();
        for _ in 0..80 {
            let d = g.decision();
            let mv = select_for_study(&mut agent, &d, Some(&goal), Some(&mut budget)).unwrap();
            let action = Action::from_move(mv.as_ref()).unwrap();
            let _undo = d.play(&action).unwrap();
            commands.push(action);
            if commands.last() == Some(&Action::EndTurn) {
                break;
            }
        }
        assert_eq!(commands.last(), Some(&Action::EndTurn));
        turns.push(commands);
        if learned(&g, Riding) {
            break;
        }
        assert!(g.state.tribes[&1].stars >= 2);
        let _undo = g.decision().play(&Action::EndTurn).unwrap();
    }
    assert!(turns[0].iter().any(|m| matches!(m, Action::Summon { .. })));
    assert!(matches!(
        turns.last().unwrap().first(),
        Some(Action::Research { technology: Riding })
    ));
    assert!(learned(&g, Riding));
}

#[test]
#[ignore = "paired 32-map recruitment and savings diagnostic"]
fn report_paced_saving() {
    use polyfish::ai::strategist::TechnologyBudget;
    use polyfish::ai::strategist_input::select_for_study;
    let goal = save_for(Mathematics);
    for pace in [None, Some(1), Some(2)] {
        let mut purchases = Vec::new();
        let mut recruited = 0;
        let mut recruits = 0;
        let mut both = 0;
        for seed in 801..833 {
            let mut g = game(seed);
            let mut agent = FixedOpponent::Strategist.agent();
            let mut opponent = FixedOpponent::Strategist.agent();
            let mut budget = pace.map(|n| TechnologyBudget::new(n).unwrap());
            let mut count = 0;
            let previous = purchases.len();
            for turn in 1..=15 {
                if polyfish::functions::is_game_over(&g.state) {
                    break;
                }
                let mut purchased = false;
                for _ in 0..200 {
                    if polyfish::functions::is_game_over(&g.state) {
                        break;
                    }
                    let d = g.decision();
                    let mv =
                        select_for_study(&mut agent, &d, Some(&goal), budget.as_mut()).unwrap();
                    let action = Action::from_move(mv.as_ref()).unwrap();
                    let _undo = d.play(&action).unwrap();
                    if matches!(action, Action::Summon { .. }) && !learned(&g, Mathematics) {
                        count += 1;
                    }
                    if matches!(
                        action,
                        Action::Research {
                            technology: Mathematics
                        }
                    ) {
                        purchased = true;
                    }
                    if action == Action::EndTurn {
                        break;
                    }
                }
                if purchased {
                    purchases.push(turn);
                }
                if learned(&g, Mathematics) || polyfish::functions::is_game_over(&g.state) {
                    break;
                }
                assert_eq!(g.current_player_id(), 2);
                directed_turn(&mut g, &mut opponent, None);
            }
            if purchases.len() == previous {
                println!(
                    "no purchase seed={seed} learned={} game_over={}",
                    learned(&g, Mathematics),
                    polyfish::functions::is_game_over(&g.state)
                );
            } else if count > 0 {
                both += 1;
            }
            recruited += usize::from(count > 0);
            recruits += count;
        }
        purchases.sort_unstable();
        println!(
            "pace={pace:?} games_recruited_before_target={recruited} recruited_and_purchased={both} total_recruits={recruits} purchase_turns={purchases:?}"
        );
        if pace.is_none() {
            assert_eq!(recruits, 0);
        } else {
            assert!(recruits > 0);
        }
    }
}
