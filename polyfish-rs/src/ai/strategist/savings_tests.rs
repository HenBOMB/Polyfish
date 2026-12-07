use super::*;
use crate::types::TechnologyType;

fn candidate(cost: i32) -> Investment {
    Investment {
        key: Key {
            technology: TechnologyType::Smithery,
            city: 12,
            unit: None,
            giant: true,
        },
        cost,
        benefit: 32.0,
        action: None,
        technology: Some(TechnologyType::Climbing),
        source: 12,
        unit: None,
        population: 5,
    }
}

fn analysis(stars: i32, income: i32) -> Analysis {
    let mut analysis = Analysis::default();
    analysis.stars = stars;
    analysis.income = income;
    analysis.player = 1;
    analysis
}

#[test]
fn deadline_is_fixed_and_floor_preserves_surplus() {
    let mut savings = Savings::default();
    savings.reprice(10, &analysis(14, 3), Some(candidate(24)), true);
    assert_eq!(savings.active.unwrap().expires, 14);
    assert_eq!(savings.floor, 12);
    savings.reprice(11, &analysis(17, 3), Some(candidate(24)), true);
    assert_eq!(savings.active.unwrap().expires, 14);
    assert_eq!(savings.floor, 15);
}

#[test]
fn expired_investment_cannot_restart_its_deadline() {
    let mut savings = Savings::default();
    savings.reprice(10, &analysis(14, 3), Some(candidate(24)), true);
    savings.reprice(14, &analysis(20, 3), Some(candidate(24)), true);
    assert!(savings.active.is_none());
    savings.reprice(15, &analysis(20, 3), Some(candidate(24)), true);
    assert!(savings.active.is_none());
    assert_eq!(savings.floor, 0);
}

#[test]
fn emergency_and_infeasibility_release_savings() {
    for (turn, stars, income, cost, allowed) in [(11, 17, 3, 24, false), (11, 14, 1, 24, true)] {
        let mut savings = Savings::default();
        savings.reprice(10, &analysis(14, 3), Some(candidate(24)), true);
        savings.reprice(
            turn,
            &analysis(stars, income),
            Some(candidate(cost)),
            allowed,
        );
        assert!(savings.active.is_none());
        assert_eq!(savings.floor, 0);
    }
}

#[test]
fn cheaper_route_keeps_original_deadline() {
    let mut savings = Savings::default();
    savings.reprice(10, &analysis(14, 3), Some(candidate(24)), true);
    savings.reprice(11, &analysis(17, 3), Some(candidate(20)), true);
    assert_eq!(savings.active.unwrap().expires, 14);
    assert_eq!(savings.floor, 11);
}
