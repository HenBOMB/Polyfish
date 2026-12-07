use super::super::{MacroGoal, Stance, Strategist};
use super::*;
use crate::moves::{EndTurnMove, ResearchMove};
use crate::states::{CityState, StructureState, TechnologyState, TileState, UnitState};

fn unit(owner: i32, kind: UnitType, idx: i32) -> UnitState {
    UnitState {
        owner,
        unit_type: kind,
        health: get_unit_setting(kind).health,
        coords: crate::coords::Coords::from_index(idx, 7),
        ..Default::default()
    }
}

fn board() -> Game {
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
                coords: crate::coords::Coords::from_index(idx, 7),
                owner: 1,
                terrain_type: TerrainType::Field,
                ..Default::default()
            },
        );
    }
    game.state.structures.insert(
        24,
        Some(StructureState {
            structure_type: StructureType::Village,
            ..Default::default()
        }),
    );
    game.state.tribes.insert(
        1,
        TribeState {
            id: 1,
            tribe_type: crate::TribeType::Imperius,
            stars: 30,
            cities: vec![CityState {
                idx: 24,
                owner: 1,
                level: 3,
                production: 3,
                ..Default::default()
            }],
            units: vec![unit(1, UnitType::Warrior, 25)],
            tech_vanilla: vec![TechnologyState {
                tech_type: TechnologyType::Hunting,
                discovered: true,
                discovered_turn: 0,
            }],
            ..Default::default()
        },
    );
    game.state.tribes.insert(
        2,
        TribeState {
            id: 2,
            units: vec![unit(2, UnitType::Defender, 26)],
            ..Default::default()
        },
    );
    game
}

fn archery_investment(game: &Game, technology: TechnologyType) -> Option<TechnologyType> {
    let moves: Vec<Box<dyn Move>> = vec![Box::new(ResearchMove::new(technology))];
    let mut analysis = Analysis::default();
    analysis.prepare(game, &moves);
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&analysis, game.state.settings.turn);
    let mut economy = Economy::default();
    economy.prepare(&analysis, &moves);
    let mut growth = Growth::default();
    growth.prepare(game, &analysis, &moves, &economy, &recruitment);
    growth
        .investment
        .filter(|candidate| candidate.unit == Some(UnitType::Archer))
        .and_then(|candidate| candidate.technology)
}

fn recruit_scores(game: &Game) -> (f32, f32) {
    let mut analysis = Analysis::default();
    analysis.prepare(game, &[]);
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&analysis, game.state.settings.turn);
    (
        recruitment.score(&analysis, &SummonMove::new(24, UnitType::Warrior)),
        recruitment.score(&analysis, &SummonMove::new(24, UnitType::Archer)),
    )
}

#[test]
fn screened_slow_melee_support_can_research_and_recruit_archers() {
    let game = board();
    assert_eq!(
        archery_investment(&game, TechnologyType::Archery),
        Some(TechnologyType::Archery)
    );
    let (warrior, archer) = recruit_scores(&game);
    assert!(archer > warrior + 2.0, "warrior={warrior} archer={archer}");
}

#[test]
fn archery_requires_screen_target_and_unfilled_support_role() {
    let mut game = board();
    game.state.tribes.get_mut(&1).unwrap().units.clear();
    assert!(archery_investment(&game, TechnologyType::Archery).is_none());
    let mut game = board();
    game.state.tribes.get_mut(&2).unwrap().units.clear();
    assert!(archery_investment(&game, TechnologyType::Archery).is_none());
    let mut game = board();
    game.state
        .tribes
        .get_mut(&1)
        .unwrap()
        .units
        .push(unit(1, UnitType::Archer, 17));
    assert!(archery_investment(&game, TechnologyType::Archery).is_none());
    let mut game = board();
    game.state.tribes.get_mut(&2).unwrap().units[0].coords =
        crate::coords::Coords::from_index(27, 7);
    game.state.tribes.get_mut(&1).unwrap().units[0].health = 1.0;
    assert!(archery_investment(&game, TechnologyType::Archery).is_none());
}

#[test]
fn mobile_melee_cancels_archery_and_archer_recruitment_bonus() {
    let mut game = board();
    game.state
        .tribes
        .get_mut(&2)
        .unwrap()
        .units
        .push(unit(2, UnitType::Rider, 20));
    assert!(archery_investment(&game, TechnologyType::Archery).is_none());
    let (warrior, archer) = recruit_scores(&game);
    assert!(warrior > archer, "warrior={warrior} archer={archer}");
}

#[test]
fn archery_requires_current_funds_and_usable_city_production() {
    let mut full = board();
    let tribe = full.state.tribes.get_mut(&1).unwrap();
    tribe.cities[0].level = 1;
    tribe.units.push(unit(1, UnitType::Warrior, 0));
    for u in &mut tribe.units {
        u.home_coords = Some(crate::coords::Coords::from_index(24, 7));
    }
    assert!(archery_investment(&full, TechnologyType::Archery).is_none());
    let mut game = board();
    let cost = crate::functions::get_tech_cost(&game.state.tribes[&1], TechnologyType::Archery)
        + get_unit_setting(UnitType::Archer).cost;
    game.state.tribes.get_mut(&1).unwrap().stars = cost - 1;
    assert!(archery_investment(&game, TechnologyType::Archery).is_none());
    game.state.tribes.get_mut(&1).unwrap().stars = cost;
    assert!(archery_investment(&game, TechnologyType::Archery).is_some());
    game.state
        .tribes
        .get_mut(&1)
        .unwrap()
        .units
        .push(unit(1, UnitType::Warrior, 24));
    assert!(archery_investment(&game, TechnologyType::Archery).is_none());
}

#[test]
fn archery_can_fund_prerequisites_but_yields_to_explicit_saving() {
    let mut game = board();
    game.state.tribes.get_mut(&1).unwrap().tech_vanilla.clear();
    assert_eq!(
        archery_investment(&game, TechnologyType::Hunting),
        Some(TechnologyType::Hunting)
    );
    let moves: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(ResearchMove::new(TechnologyType::Hunting)),
    ];
    let mut agent = Strategist::new();
    assert_eq!(agent.choose(&game, &moves), Some(1));
    assert_eq!(
        agent.choose_with_goal(
            &game,
            &moves,
            Some(&MacroGoal {
                stance: Stance::Save,
                ..Default::default()
            })
        ),
        Some(0)
    );
}

#[test]
fn local_rider_groups_change_both_research_and_recruitment() {
    let mut g = board();
    let tribe = g.state.tribes.get_mut(&1).unwrap();
    for tech_type in [TechnologyType::Organization, TechnologyType::Forestry] {
        tribe.tech_vanilla.push(TechnologyState {
            tech_type,
            discovered: true,
            ..Default::default()
        });
    }
    tribe
        .units
        .extend([unit(1, UnitType::Warrior, 0), unit(1, UnitType::Warrior, 1)]);
    let mut agent = Strategist::new();
    let purchase: Vec<Box<dyn Move>> = vec![
        Box::new(EndTurnMove),
        Box::new(ResearchMove::new(TechnologyType::Mathematics)),
        Box::new(ResearchMove::new(TechnologyType::Strategy)),
        Box::new(SummonMove::new(24, UnitType::Warrior)),
    ];
    let recruits: Vec<Box<dyn Move>> = vec![
        Box::new(SummonMove::new(24, UnitType::Catapult)),
        Box::new(SummonMove::new(24, UnitType::Warrior)),
        Box::new(SummonMove::new(24, UnitType::Defender)),
        Box::new(SummonMove::new(24, UnitType::Archer)),
    ];
    g.state.tribes.get_mut(&2).unwrap().units =
        vec![unit(2, UnitType::Rider, 27), unit(2, UnitType::Rider, 20)];
    assert_eq!(agent.choose(&g, &purchase), Some(2));
    assert_eq!(agent.choose(&g, &recruits), Some(2));
    assert_eq!(agent.choose(&g, &recruits[..2]), Some(1));
    for foe in &mut g.state.tribes.get_mut(&2).unwrap().units {
        foe.unit_type = UnitType::Defender;
        foe.health = get_unit_setting(UnitType::Defender).health;
    }
    assert_eq!(agent.choose(&g, &recruits[..2]), Some(0));
    assert_ne!(agent.choose(&g, &purchase), Some(2));
}
