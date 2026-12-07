use super::*;
use crate::ai::strategist::analysis::{Cell, CityInfo, UnitInfo};
use crate::moves::SummonMove;

fn board(kind: Option<UnitType>) -> Analysis {
    let mut analysis = Analysis::default();
    analysis.size = 11;
    analysis.player = 1;
    analysis.cells = vec![Cell::default(); 121];
    analysis.neighbors = vec![[MISSING; 8]; 121];
    analysis.cities = vec![CityInfo { idx: 60, need: 1 }];
    analysis.cells[60].city = 0;
    if let Some(kind) = kind {
        for idx in [62, 63] {
            analysis.cells[idx].unit = Some(UnitInfo {
                owner: 2,
                kind,
                health: get_unit_setting(kind).health,
                veteran: false,
            });
            analysis.enemies.push(idx);
        }
    }
    analysis
}

fn score(recruitment: &Recruitment, analysis: &Analysis, kind: UnitType) -> f32 {
    recruitment.score(analysis, &SummonMove::new(60, kind))
}

#[test]
fn knight_rejects_lethal_sequential_archer_replies() {
    let mut analysis = board(Some(UnitType::Archer));
    analysis.cells[59].unit = analysis.cells[63].unit.take();
    analysis.enemies = vec![59, 62];
    analysis.cells[59].unit.as_mut().unwrap().health = 4.0;
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&analysis, 1);
    assert_eq!(score(&recruitment, &analysis, UnitType::Knight), -1.0);

    analysis.cells[60].walls = true;
    recruitment.prepare_turn(&analysis, 1);
    assert!(score(&recruitment, &analysis, UnitType::Knight) > 0.0);

    analysis.cells[60].walls = false;
    analysis.cells[59].unit.as_mut().unwrap().health = 3.0;
    recruitment.prepare_turn(&analysis, 1);
    assert!(score(&recruitment, &analysis, UnitType::Knight) > 0.0);
}

#[test]
fn local_mobile_pressure_favors_swordsmen() {
    let mut analysis = board(Some(UnitType::Rider));
    analysis.cities.push(CityInfo { idx: 0, need: 1 });
    analysis.cells[0].city = 1;
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&analysis, 1);
    assert_eq!(recruitment.pressure(&analysis, 60), (2, 0));
    assert_eq!(recruitment.pressure(&analysis, 0), (0, 0));
    assert_eq!(
        Recruitment::preference(&recruitment.jobs[0], UnitType::Swordsman),
        7.0
    );
    assert_eq!(
        Recruitment::preference(&recruitment.jobs[1], UnitType::Swordsman),
        0.0
    );
}

#[test]
fn recent_contact_changes_recruitment_without_creating_current_enemy() {
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&board(Some(UnitType::Rider)), 1);
    let clear = board(None);
    recruitment.prepare_turn(&clear, 2);
    let historical = score(&recruitment, &clear, UnitType::Swordsman);
    let mut fresh = Recruitment::default();
    fresh.prepare_turn(&clear, 2);
    assert!(historical > score(&fresh, &clear, UnitType::Swordsman));
    assert_eq!(recruitment.jobs[0].enemies[0], MISSING);
    recruitment.prepare_turn(&clear, 5);
    assert_eq!(recruitment.pressure(&clear, 60), (0, 0));
    assert_eq!(
        score(&recruitment, &clear, UnitType::Swordsman),
        score(&fresh, &clear, UnitType::Swordsman)
    );
}

#[test]
fn adequate_friendly_counter_coverage_removes_extra_preference() {
    let mut analysis = board(Some(UnitType::Rider));
    for idx in [48, 49, 50] {
        analysis.cells[idx].unit = Some(UnitInfo {
            owner: 1,
            kind: UnitType::Defender,
            health: 15.0,
            veteran: false,
        });
        analysis.own_units.push(idx);
    }
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&analysis, 1);
    assert_eq!(recruitment.pressure(&analysis, 60), (2, 0));
    let covered = score(&recruitment, &analysis, UnitType::Swordsman);
    for idx in analysis.own_units.drain(..) {
        analysis.cells[idx].unit = None;
    }
    recruitment.prepare_turn(&analysis, 1);
    assert_eq!(
        score(&recruitment, &analysis, UnitType::Swordsman),
        covered + 7.0
    );
}

#[test]
fn knight_counts_full_dash_damage_only_with_an_open_approach() {
    let mut analysis = board(Some(UnitType::Archer));
    analysis.cells[93].unit = analysis.cells[62].unit.take();
    analysis.enemies = vec![63, 93];
    for (archer, approaches) in [(63, [51, 62, 73]), (93, [81, 82, 83])] {
        analysis.neighbors[archer][..3].copy_from_slice(&approaches);
        for tile in approaches {
            analysis.cells[tile].known = true;
            analysis.cells[tile].terrain = crate::types::TerrainType::Field;
        }
    }
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&analysis, 1);
    assert_eq!(score(&recruitment, &analysis, UnitType::Knight), -1.0);

    for tile in [81, 82, 83] {
        analysis.cells[tile].unit = Some(UnitInfo {
            owner: 1,
            kind: UnitType::Warrior,
            health: 10.0,
            veteran: false,
        });
    }
    recruitment.prepare_turn(&analysis, 1);
    assert!(score(&recruitment, &analysis, UnitType::Knight) > 0.0);
}

#[test]
fn knight_survival_includes_attackers_outside_the_four_scored_matchups() {
    let mut analysis = board(None);
    let mut recruitment = Recruitment::default();
    for idx in [48, 49, 50, 59, 61] {
        analysis.cells[idx].unit = Some(UnitInfo {
            owner: 2,
            kind: UnitType::Archer,
            health: if idx == 61 { 10.0 } else { 1.0 },
            veteran: false,
        });
        analysis.enemies.push(idx);
    }
    recruitment.prepare_turn(&analysis, 1);
    assert_eq!(score(&recruitment, &analysis, UnitType::Knight), -1.0);
    analysis.cells[61].unit.as_mut().unwrap().health = 3.0;
    recruitment.prepare_turn(&analysis, 1);
    assert_eq!(score(&recruitment, &analysis, UnitType::Knight), -1.0);
    analysis.enemies.pop();
    analysis.cells[61].unit = None;
    recruitment.prepare_turn(&analysis, 1);
    assert!(score(&recruitment, &analysis, UnitType::Knight) > 0.0);
}

#[test]
fn knight_reassigns_contested_dash_tiles_without_double_counting() {
    let mut analysis = board(Some(UnitType::Archer));
    analysis.cells[25].unit = analysis.cells[62].unit.take();
    analysis.cells[35].unit = analysis.cells[63].unit.take();
    analysis.enemies = vec![25, 35];
    analysis.neighbors[25][..2].copy_from_slice(&[36, 37]);
    analysis.neighbors[35][..2].copy_from_slice(&[36, 47]);
    for idx in [36, 37, 47] {
        analysis.cells[idx].known = true;
        analysis.cells[idx].terrain = crate::types::TerrainType::Field;
    }
    let blocker = Some(UnitInfo {
        owner: 1,
        kind: UnitType::Warrior,
        health: 10.0,
        veteran: false,
    });
    analysis.cells[47].unit = blocker;
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&analysis, 1);
    assert_eq!(score(&recruitment, &analysis, UnitType::Knight), -1.0);

    analysis.cells[37].unit = blocker;
    recruitment.prepare_turn(&analysis, 1);
    assert!(score(&recruitment, &analysis, UnitType::Knight) > 0.0);
}

#[test]
fn knight_distinguishes_flying_and_ground_dash_over_water() {
    for (kind, lethal) in [(UnitType::BabyDragon, true), (UnitType::Warrior, false)] {
        let mut analysis = board(Some(kind));
        analysis.cells[51].unit = analysis.cells[62].unit.take();
        analysis.cells[73].unit = analysis.cells[63].unit.take();
        analysis.enemies = vec![51, 73];
        analysis.neighbors[51][..2].copy_from_slice(&[50, 61]);
        analysis.neighbors[73][..2].copy_from_slice(&[61, 72]);
        for tile in [50, 61, 72] {
            analysis.cells[tile].known = true;
            analysis.cells[tile].terrain = crate::types::TerrainType::Water;
        }
        let mut recruitment = Recruitment::default();
        recruitment.prepare_turn(&analysis, 1);
        assert_eq!(
            score(&recruitment, &analysis, UnitType::Knight) < 0.0,
            lethal
        );
    }
}
