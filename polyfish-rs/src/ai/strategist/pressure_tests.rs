use super::*;
use crate::ai::strategist::analysis::{Cell, CityInfo, UnitInfo, MISSING};

fn board(enemies: &[(i32, UnitType, usize)]) -> Analysis {
    let mut analysis = Analysis::default();
    analysis.size = 11;
    analysis.player = 1;
    analysis.cells = vec![Cell::default(); 121];
    analysis.neighbors = vec![[MISSING; 8]; 121];
    analysis.cities = vec![CityInfo { idx: 60, need: 1 }];
    analysis.cells[60].city = 0;
    for &(owner, kind, idx) in enemies {
        analysis.cells[idx].unit = Some(UnitInfo {
            owner,
            kind,
            health: get_unit_setting(kind).health,
            veteran: false,
        });
        analysis.enemies.push(idx);
    }
    analysis
}

fn observe(memory: &mut Pressure, analysis: &Analysis, turn: i32) {
    memory.observe(analysis, turn);
    let nearby = analysis
        .enemies
        .iter()
        .copied()
        .filter(|&idx| analysis.distance(60, idx) <= 4)
        .collect::<Vec<_>>();
    memory.record_city(analysis, 60, &nearby);
}

#[test]
fn plies_merge_peaks_without_adding_turn_evidence() {
    let mut memory = Pressure::default();
    let analysis = board(&[(2, UnitType::Rider, 61), (2, UnitType::Rider, 62)]);
    for _ in 0..20 {
        observe(&mut memory, &analysis, 3);
    }
    assert_eq!(memory.opponents[0].turns.len(), 1);
    assert_eq!(memory.opponents[0].turns[0].global.totals(), [2, 2, 0]);
    assert_eq!(memory.confidence(60), (2, 0));
    observe(&mut memory, &analysis, 4);
    assert_eq!(memory.confidence(60), (3, 0));
}

#[test]
fn local_history_expires_before_global_and_never_spreads_to_remote_city() {
    let mut memory = Pressure::default();
    observe(&mut memory, &board(&[(2, UnitType::Rider, 61)]), 3);
    assert_eq!(memory.confidence(0), (0, 0));
    observe(&mut memory, &board(&[]), 4);
    assert_eq!(memory.confidence(60), (0, 0));
    observe(&mut memory, &board(&[]), 7);
    assert_eq!(memory.confidence(60), (0, 0));
    assert_eq!(memory.opponents.len(), 1);
    observe(&mut memory, &board(&[]), 11);
    assert!(memory.opponents.is_empty());
}

#[test]
fn recent_composition_shift_replaces_old_mobile_preference() {
    let mut memory = Pressure::default();
    observe(&mut memory, &board(&[(2, UnitType::Rider, 61)]), 1);
    observe(
        &mut memory,
        &board(&[(2, UnitType::Archer, 61), (2, UnitType::Archer, 62)]),
        2,
    );
    observe(
        &mut memory,
        &board(&[(2, UnitType::Archer, 61), (2, UnitType::Archer, 62)]),
        3,
    );
    let confidence = memory.confidence(60);
    assert_eq!(confidence.0, 0);
    assert!(confidence.1 >= 2);
}

#[test]
fn opponent_compositions_remain_separate_and_backwards_turn_resets() {
    let mut memory = Pressure::default();
    let analysis = board(&[(2, UnitType::Rider, 61), (3, UnitType::Archer, 62)]);
    observe(&mut memory, &analysis, 8);
    assert_eq!(memory.opponents.len(), 2);
    assert_eq!(memory.confidence(60), (1, 1));
    observe(&mut memory, &board(&[]), 1);
    assert!(memory.opponents.is_empty());
}

#[test]
fn changing_visible_types_within_a_turn_preserves_simultaneous_total_peak() {
    let mut memory = Pressure::default();
    observe(&mut memory, &board(&[(2, UnitType::Rider, 61)]), 1);
    observe(&mut memory, &board(&[(2, UnitType::Archer, 61)]), 1);
    let composition = &memory.opponents[0].turns[0].global;
    assert_eq!(composition.counts.len(), 2);
    assert_eq!(composition.totals(), [1, 1, 1]);
}
