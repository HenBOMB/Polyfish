use polyfish::ai::strategist::{MacroGoal, OrderKind, Stance, Strategist};
use polyfish::ai::strategist_input::{FixedAgent, FixedOpponent, Input};
use polyfish::research::{self, MatchConfig, Opponent};
use polyfish::{Action, Game, MapSize, TribeType};

const OPPONENTS: [FixedOpponent; 2] = [FixedOpponent::Greedy, FixedOpponent::Strategist];

fn game(seed: i64) -> Game {
    research::new_match(
        MapSize::Tiny,
        [TribeType::Imperius, TribeType::Bardur],
        seed,
        MatchConfig::new(Opponent::Human, 2),
    )
}

fn actions(input: &Input) -> Vec<Action> {
    (0..input.moves.len())
        .map(|index| input.action(index).unwrap())
        .collect()
}

#[test]
fn adapter_is_stable_and_only_returns_live_non_resign_actions() {
    let mut first = game(42);
    let mut second = first.clone();
    let before = serde_json::to_value(&first.state).unwrap();
    let simulated_exploration = first.state.settings._sim_explored.clone();
    let decision = first.decision();
    let other_decision = second.decision();
    let input = Input::new(&decision).unwrap();
    let again = Input::new(&decision).unwrap();
    let cloned = Input::new(&other_decision).unwrap();
    let allowed = actions(&input);
    assert!(allowed.len() > 1);
    assert_eq!(allowed, actions(&again));
    assert_eq!(allowed, actions(&cloned));
    assert!(input.action(input.moves.len()).is_err());
    for (index, action) in allowed.iter().enumerate() {
        assert_ne!(*action, Action::Resign);
        assert_eq!(
            *action,
            Action::from_move(input.moves[index].as_ref()).unwrap()
        );
        assert_eq!(
            decision
                .moves()
                .iter()
                .filter(|m| Action::from_move(m.as_ref()).unwrap() == *action)
                .count(),
            1
        );
    }
    for opponent in OPPONENTS {
        let mut agent = opponent.agent();
        let choice = agent.choose(&input.view, &input.moves).unwrap();
        assert!(choice < allowed.len());
        assert_eq!(Some(choice), agent.choose(&input.view, &input.moves));
        assert_eq!(
            Some(choice),
            opponent.agent().choose(&cloned.view, &cloned.moves)
        );
    }
    assert_eq!(
        serde_json::to_value(&decision.game().state).unwrap(),
        before
    );
    assert_eq!(
        decision.game().state.settings._sim_explored,
        simulated_exploration
    );
}

#[test]
fn only_one_action_and_terminal_state_are_handled() {
    let mut g = game(42);
    let decision = g.decision();
    let input = Input::new(&decision).unwrap();
    assert!(!input.moves.is_empty());
    for opponent in OPPONENTS {
        assert_eq!(
            opponent.agent().choose(&input.view, &input.moves[..1]),
            Some(0)
        );
    }
    drop(decision);
    g.state.settings._game_over = true;
    let decision = g.decision();
    let input = Input::new(&decision).unwrap();
    assert!(input.moves.is_empty());
    for opponent in OPPONENTS {
        assert_eq!(opponent.agent().choose(&input.view, &input.moves), None);
    }
}

#[test]
fn mandatory_city_rewards_are_chosen_and_committed() {
    for opponent in OPPONENTS {
        let mut g = game(42);
        g.state.tribes.get_mut(&1).unwrap().cities[0].level = 2;
        let decision = g.decision();
        let input = Input::new(&decision).unwrap();
        assert!(!input.moves.is_empty());
        assert!(
            actions(&input)
                .iter()
                .all(|a| matches!(a, Action::Reward { .. }))
        );
        let index = opponent.agent().choose(&input.view, &input.moves).unwrap();
        let action = input.action(index).unwrap();
        let _undo = decision
            .play(&action)
            .expect("reward must commit through the same decision");
    }
}

fn play_turns(mut g: Game, opponent: FixedOpponent) -> Vec<Action> {
    let mut seats = [opponent.agent(), opponent.agent()];
    let mut sequence = Vec::new();
    let mut ended_turns = 0;
    for _ in 0..300 {
        let before = serde_json::to_value(&g.state).unwrap();
        let agent = &mut seats[(g.current_player_id() - 1) as usize];
        let decision = g.decision();
        let input = Input::new(&decision).unwrap();
        let index = agent
            .choose(&input.view, &input.moves)
            .expect("live decision must choose");
        let action = input.action(index).unwrap();
        assert_eq!(
            serde_json::to_value(&decision.game().state).unwrap(),
            before
        );
        let _undo = decision.play(&action).expect("selected action must commit");
        if action == Action::EndTurn {
            ended_turns += 1;
        }
        sequence.push(action);
        if ended_turns == 4 {
            return sequence;
        }
    }
    panic!("four complete turns did not finish in 300 actions");
}

#[test]
fn complete_turns_replay_with_the_same_commands() {
    let initial = game(42);
    for opponent in OPPONENTS {
        let first = play_turns(initial.clone(), opponent);
        assert!(first.len() > 4);
        assert_eq!(first, play_turns(initial.clone(), opponent));
    }
}

#[test]
fn hidden_tile_changes_do_not_change_equal_observations_or_choices() {
    let mut first = game(42);
    assert!(first.state.settings._fow);
    let player = first.current_player_id();
    let hidden = *first
        .state
        .tiles
        .iter()
        .find(|(_, tile)| !tile.explorers.contains(&player))
        .expect("fixture needs hidden tiles")
        .0;
    let mut second = first.clone();
    let tile = second.state.tiles.get_mut(&hidden).unwrap();
    tile.has_road = !tile.has_road;
    let decision1 = first.decision();
    let decision2 = second.decision();
    let a = Input::new(&decision1).unwrap();
    let b = Input::new(&decision2).unwrap();
    assert_eq!(
        serde_json::to_value(&a.view.state).unwrap(),
        serde_json::to_value(&b.view.state).unwrap()
    );
    assert_eq!(actions(&a), actions(&b));
    for opponent in OPPONENTS {
        let ia = opponent.agent().choose(&a.view, &a.moves).unwrap();
        let ib = opponent.agent().choose(&b.view, &b.moves).unwrap();
        assert_eq!(a.action(ia).unwrap(), b.action(ib).unwrap());
    }
}

#[test]
fn indexed_filter_matches_the_exact_live_observation_intersection() {
    let mut g = game(17);
    let mut policy = Strategist::new();
    let mut turns = 0;
    for _ in 0..300 {
        let decision = g.decision();
        let input = Input::new(&decision).unwrap();
        let live: Vec<_> = decision
            .moves()
            .iter()
            .map(|m| Action::from_move(m.as_ref()).unwrap())
            .collect();
        let reference: Vec<_> = input
            .view
            .legal_actions()
            .into_iter()
            .filter(|a| *a != Action::Resign && live.contains(a))
            .collect();
        let common = actions(&input);
        assert_eq!(reference.len(), common.len());
        assert!(reference.iter().all(|a| common.contains(a)));
        let choice = policy.choose(&input.view, &input.moves).unwrap();
        let _undo = decision.play(&common[choice]).unwrap();
        if common[choice] == Action::EndTurn {
            turns += 1;
            if turns == 12 {
                return;
            }
        }
    }
    panic!("fixture did not finish 12 player turns");
}

fn directed_turn(g: &mut Game, agent: &mut FixedAgent, goal: Option<&MacroGoal>) -> Vec<Action> {
    let mut commands = Vec::new();
    for _ in 0..200 {
        if polyfish::functions::is_game_over(&g.state) {
            return commands;
        }
        let decision = g.decision();
        let mv =
            polyfish::ai::strategist_input::select_for_study(agent, &decision, goal, None).unwrap();
        let action = Action::from_move(mv.as_ref()).unwrap();
        let _undo = decision.play(&action).unwrap();
        let done = action == Action::EndTurn;
        commands.push(action);
        if done {
            return commands;
        }
    }
    panic!("turn did not reach EndTurn");
}

#[test]
fn autonomous_archery_leads_to_an_archer_in_a_complete_turn() {
    use polyfish::mapgen::{MapGenSettings, generate};
    use polyfish::{MapType, ModeType, TechnologyType, UnitType};

    let mut g = Game::new();
    g.state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes: vec![TribeType::Imperius, TribeType::Bardur],
        seed: 1_410_008,
        symmetric: true,
        ..Default::default()
    });
    g.state.settings.mode = ModeType::Domination;
    g.state.settings.max_turns = 45;
    g.post_load();
    assert!(g.state.settings._fow);
    let mut strategist = FixedOpponent::Strategist.agent();
    let mut opponent = FixedOpponent::Greedy.agent();
    for _ in 0..8 {
        let turn = directed_turn(&mut g, &mut strategist, None);
        if let Some(buy) = turn.iter().position(|action| {
            matches!(
                action,
                Action::Research {
                    technology: TechnologyType::Archery
                }
            )
        }) {
            assert_eq!(turn.last(), Some(&Action::EndTurn));
            assert!(turn[buy + 1..].iter().any(|action| {
                matches!(
                    action,
                    Action::Summon {
                        unit: UnitType::Archer,
                        ..
                    }
                )
            }));
            return;
        }
        directed_turn(&mut g, &mut opponent, None);
    }
    panic!("expected autonomous Archery research in the opening");
}

#[test]
fn optional_goal_controls_the_whole_opening_and_can_be_removed() {
    let mut agent = FixedOpponent::Strategist.agent();
    for seed in 42..58 {
        let g = game(seed);
        let cap = g.state.tribes[&g.current_player_id()].cities[0].idx;
        let baseline = directed_turn(&mut g.clone(), &mut agent, None);
        let arm = MacroGoal {
            stance: Stance::Arm,
            ..Default::default()
        };
        let mobilize = directed_turn(&mut g.clone(), &mut agent, Some(&arm));
        assert!(
            mobilize
                .iter()
                .any(|m| matches!(m, Action::Summon {target,..} if *target == cap)),
            "seed {seed}: {mobilize:?}"
        );
        let save = MacroGoal {
            stance: Stance::Save,
            ..Default::default()
        };
        let hold = MacroGoal {
            orders: vec![(OrderKind::Defend, cap)],
            ..save.clone()
        };
        let free = directed_turn(&mut g.clone(), &mut agent, Some(&save));
        assert!(
            free.iter()
                .any(|m| matches!(m,Action::Step {source,..} if *source == cap)),
            "seed {seed}: {free:?}"
        );
        assert!(
            free.iter()
                .all(|m| matches!(m, Action::Step { .. } | Action::EndTurn))
        );
        assert_eq!(
            directed_turn(&mut g.clone(), &mut agent, Some(&hold)),
            vec![Action::EndTurn]
        );
        assert_eq!(directed_turn(&mut g.clone(), &mut agent, None), baseline);
    }
}

#[test]
fn goal_reaches_a_visible_village_and_captures_on_the_next_turn() {
    use polyfish::types::StructureType;
    let mut checked = 0;
    for seed in 42..58 {
        let mut g = game(seed);
        let mut seats = [
            FixedOpponent::Strategist.agent(),
            FixedOpponent::Strategist.agent(),
        ];
        for _ in 0..12 {
            let agent = &mut seats[(g.current_player_id() - 1) as usize];
            let input = Input::new(&g.decision()).unwrap();
            let village = actions(&input).into_iter().find_map(|action| {
                let Action::Step { target, .. } = action else {
                    return None;
                };
                let state = &input.view.state;
                (state.tiles[&target].owner == 0
                    && polyfish::functions::get_structure_at(state, target)
                        .is_some_and(|s| s.structure_type == StructureType::Village))
                .then_some(target)
            });
            if let Some(target) = village {
                let goal = MacroGoal {
                    orders: vec![(OrderKind::Expand, target)],
                    ..Default::default()
                };
                let player = g.current_player_id();
                let approach = directed_turn(&mut g, agent, Some(&goal));
                assert!(
                    approach
                        .iter()
                        .any(|m| matches!(m, Action::Step {target: t,..} if *t == target))
                );
                assert_eq!(
                    polyfish::functions::get_unit_at(&g.state, target)
                        .unwrap()
                        .owner,
                    player
                );
                let _undo = g.decision().play(&Action::EndTurn).unwrap();
                let follow = directed_turn(&mut g, agent, Some(&goal));
                assert!(
                    follow
                        .iter()
                        .any(|m| matches!(m, Action::Capture {source,..} if *source == target))
                );
                assert_eq!(g.state.tiles[&target].owner, player);
                checked += 1;
                break;
            }
            directed_turn(&mut g, agent, None);
        }
    }
    assert!(checked >= 8, "only {checked} eligible maps");
}

/// Matched forks of complete turns. Each target must be directly reachable or already held.
#[test]
#[ignore = "32-game goal adherence diagnostic"]
fn report_goal_adherence() {
    use polyfish::{
        functions::{get_structure_at, get_unit_at, is_game_over},
        types::StructureType,
    };
    let mut counts = [[0usize; 3]; 3];
    for seed in 801..833 {
        let mut g = game(seed);
        let mut seats = [
            FixedOpponent::Strategist.agent(),
            FixedOpponent::Strategist.agent(),
        ];
        for _ in 0..50 {
            if is_game_over(&g.state) {
                break;
            }
            let who = g.current_player_id();
            let input = Input::new(&g.decision()).unwrap();
            let v = &input.view.state;
            let mut cases = [None; 3];
            for i in 0..input.moves.len() {
                let Action::Step { source, target } = input.action(i).unwrap() else {
                    continue;
                };
                let city = |idx| {
                    get_structure_at(v, idx)
                        .is_some_and(|s| s.structure_type == StructureType::Village)
                };
                if city(source) && v.tiles[&source].owner == who {
                    cases[2].get_or_insert(source);
                }
                if city(target) && v.tiles[&target].owner != who {
                    let j = usize::from(v.tiles[&target].owner != 0);
                    cases[j].get_or_insert(target);
                }
            }
            let mut baseline = g.clone();
            let agent = &mut seats[(who - 1) as usize];
            let before = agent.fork();
            directed_turn(&mut baseline, agent, None);
            for (j, goal) in cases.iter().enumerate() {
                let Some(t) = *goal else { continue };
                let kind = [OrderKind::Expand, OrderKind::Attack, OrderKind::Defend][j];
                let goal = MacroGoal {
                    orders: vec![(kind, t)],
                    stance: Stance::Grow,
                    ..Default::default()
                };
                let mut directed = g.clone();
                directed_turn(&mut directed, &mut before.fork(), Some(&goal));
                counts[j][0] += 1;
                for (k, x) in [&baseline, &directed].iter().enumerate() {
                    if get_unit_at(&x.state, t).is_some_and(|u| u.owner == who)
                        || (j != 2 && x.state.tiles[&t].owner == who)
                    {
                        counts[j][k + 1] += 1;
                    }
                }
            }
            g = baseline;
        }
    }
    for (kind, [eligible, autonomous, directed]) in
        ["Expand", "Attack", "Defend"].into_iter().zip(counts)
    {
        println!("{kind} eligible={eligible}, autonomous={autonomous}, directed={directed}");
        assert!(eligible > 0 && directed >= autonomous);
    }
}

#[path = "strategist/tech_saving.rs"]
mod tech_saving;

#[test]
fn advanced_research_gets_used_in_complete_games_under_fog() {
    use polyfish::mapgen::{MapGenSettings, generate};
    use polyfish::{MapType, ModeType, TechnologyType, UnitType};
    for (seed, tribes, seat, tech, recruit) in [
        (
            1_617_002,
            vec![TribeType::Bardur, TribeType::Oumaji],
            1,
            TechnologyType::Smithery,
            UnitType::Swordsman,
        ),
        (
            1_616_004,
            vec![TribeType::Hoodrick, TribeType::Yadakk],
            2,
            TechnologyType::Chivalry,
            UnitType::Knight,
        ),
    ] {
        let mut game = Game::new();
        game.state = generate(MapGenSettings {
            size: MapSize::Tiny,
            map_type: MapType::Drylands,
            tribes,
            seed,
            symmetric: true,
            ..Default::default()
        });
        game.state.settings.mode = ModeType::Domination;
        game.state.settings.max_turns = 45;
        game.post_load();
        assert!(game.state.settings._fow);
        let mut strategist = FixedOpponent::Strategist.agent();
        let mut opponent = FixedOpponent::Greedy.agent();
        let mut used = false;
        for _ in 0..90 {
            if polyfish::functions::is_game_over(&game.state) {
                break;
            }
            if game.current_player_id() != seat {
                directed_turn(&mut game, &mut opponent, None);
                continue;
            }
            let turn = directed_turn(&mut game, &mut strategist, None);
            if let Some(buy) = turn
                .iter()
                .position(|a| matches!(a,Action::Research{technology} if *technology==tech))
            {
                assert_eq!(turn.last(), Some(&Action::EndTurn));
                used = turn[buy + 1..]
                    .iter()
                    .any(|a| matches!(a,Action::Summon{unit,..} if *unit==recruit));
                if tech == TechnologyType::Smithery {
                    assert!(turn[buy + 1..].iter().any(|a| matches!(
                        a,
                        Action::Build {
                            structure: polyfish::StructureType::Forge,
                            ..
                        }
                    )));
                }
                break;
            }
        }
        assert!(used, "{tech:?} should enable {recruit:?} on seed {seed}");
    }
}
#[test]
fn identical_observed_histories_ignore_hidden_changes_for_both_seats() {
    let mut game = game(42);
    let mut policies = [(); 2].map(|_| [(); 2].map(|_| Strategist::new()));
    let mut turns = 0;
    for _ in 0..500 {
        let player = game.current_player_id();
        let mut other = game.clone();
        for (_, tile) in &mut other.state.tiles {
            if !tile.explorers.contains(&player) {
                tile.has_road = !tile.has_road;
            }
        }
        let decision = game.decision();
        let alt = other.decision();
        let a = Input::new(&decision).unwrap();
        let b = Input::new(&alt).unwrap();
        assert_eq!(
            serde_json::to_value(&a.view.state).unwrap(),
            serde_json::to_value(&b.view.state).unwrap()
        );
        assert_eq!(actions(&a), actions(&b));
        let [left, right] = &mut policies[(player - 1) as usize];
        let action = a.action(left.choose(&a.view, &a.moves).unwrap()).unwrap();
        assert_eq!(
            action,
            b.action(right.choose(&b.view, &b.moves).unwrap()).unwrap()
        );
        let _undo = decision.play(&action).unwrap();
        if action == Action::EndTurn {
            turns += 1;
            if turns == 12 {
                return;
            }
        }
    }
    panic!("did not finish twelve player turns");
}

#[cfg(feature = "strategist-study")]
#[test]
fn four_income_plan_still_recruits_from_surplus() {
    use polyfish::mapgen::{MapGenSettings, generate};
    use polyfish::{MapType, ModeType};
    let mut game = Game::new();
    game.state = generate(MapGenSettings {
        size: MapSize::Tiny,
        map_type: MapType::Drylands,
        tribes: vec![TribeType::Hoodrick, TribeType::Yadakk],
        seed: 1_633_006,
        symmetric: true,
        ..Default::default()
    });
    game.state.settings.mode = ModeType::Domination;
    game.state.settings.max_turns = 45;
    game.post_load();
    let mut agent = FixedOpponent::Strategist.agent();
    let mut opponent = FixedOpponent::Greedy.agent();
    let mut floors = vec![];
    let mut recruited = false;
    for _ in 0..500 {
        if game.current_player_id() != 1 {
            directed_turn(&mut game, &mut opponent, None);
            continue;
        }
        let turn = game.turn();
        let decision = game.decision();
        let input = Input::new(&decision).unwrap();
        let action = input
            .action(agent.choose(&input.view, &input.moves).unwrap())
            .unwrap();
        if (9..=13).contains(&turn) {
            let d = agent.diagnostics(&input.view, &input.moves);
            let floor = d["growth"]["protected_floor"].as_i64().unwrap();
            if floor > 0 && matches!(action, Action::Summon { .. }) {
                recruited = true;
            }
            if action == Action::EndTurn {
                if turn < 13 {
                    assert_eq!(d["growth"]["deadline"], 13);
                }
                assert!(d["stars"].as_i64().unwrap() >= floor);
                floors.push(floor);
            }
        }
        let _undo = decision.play(&action).unwrap();
        if turn == 13 && action == Action::EndTurn {
            break;
        }
    }
    assert!(recruited);
    assert_eq!(floors, [0, 2, 7, 12, 0]);
}

#[test]
fn fixed_opponent_labels_are_stable_across_cli_and_study_records() {
    use clap::ValueEnum;
    let names: Vec<_> = FixedOpponent::value_variants()
        .iter()
        .map(|kind| {
            let name = kind.name();
            assert_eq!(name, kind.to_possible_value().unwrap().get_name());
            assert_eq!(serde_json::to_value(kind).unwrap(), name);
            name
        })
        .collect();
    assert_eq!(names, ["greedy", "strategist"]);
}
