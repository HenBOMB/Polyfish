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
    recruitment.prepare_turn(&analysis, 1, 4);
    assert_eq!(score(&recruitment, &analysis, UnitType::Knight), -1.0);

    analysis.cells[60].walls = true;
    recruitment.prepare_turn(&analysis, 1, 4);
    assert!(score(&recruitment, &analysis, UnitType::Knight) > 0.0);

    analysis.cells[60].walls = false;
    analysis.cells[59].unit.as_mut().unwrap().health = 3.0;
    recruitment.prepare_turn(&analysis, 1, 4);
    assert!(score(&recruitment, &analysis, UnitType::Knight) > 0.0);
}

#[test]
fn tracking_stage_preserves_v1_scores() {
    let analysis = board(Some(UnitType::Rider));
    let mut old = Recruitment::default();
    old.prepare(&analysis);
    let mut tracking = Recruitment::default();
    tracking.prepare_turn(&analysis, 1, 1);
    for kind in [
        UnitType::Warrior,
        UnitType::Defender,
        UnitType::Archer,
        UnitType::Swordsman,
    ] {
        assert_eq!(
            score(&old, &analysis, kind),
            score(&tracking, &analysis, kind)
        );
    }
    assert_eq!(tracking.pressure(&analysis, 60), (0, 0));
}

#[test]
fn swordsman_uplift_requires_stage_and_local_mobile_pressure() {
    let analysis = board(Some(UnitType::Rider));
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&analysis, 1, 2);
    let baseline = score(&recruitment, &analysis, UnitType::Swordsman);
    recruitment.prepare_turn(&analysis, 1, 3);
    assert!(score(&recruitment, &analysis, UnitType::Swordsman) > baseline + 6.0);
    assert_eq!(recruitment.pressure(&analysis, 0), (0, 0));
}

#[test]
fn recent_contact_changes_recruitment_without_creating_current_enemy() {
    let mut recruitment = Recruitment::default();
    recruitment.prepare_turn(&board(Some(UnitType::Rider)), 1, 3);
    let clear = board(None);
    recruitment.prepare_turn(&clear, 2, 3);
    let historical = score(&recruitment, &clear, UnitType::Swordsman);
    let mut fresh = Recruitment::default();
    fresh.prepare_turn(&clear, 2, 3);
    assert!(historical > score(&fresh, &clear, UnitType::Swordsman));
    assert_eq!(recruitment.jobs[0].enemies[0], MISSING);
    recruitment.prepare_turn(&clear, 5, 3);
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
    recruitment.prepare_turn(&analysis, 1, 2);
    let baseline = score(&recruitment, &analysis, UnitType::Swordsman);
    recruitment.prepare_turn(&analysis, 1, 3);
    assert_eq!(
        score(&recruitment, &analysis, UnitType::Swordsman),
        baseline
    );
}
