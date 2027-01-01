use super::*;
use catalog::Input;
use polyfish::{functions::get_city_unit_count, types::UnitType};
use std::collections::BTreeSet;

pub(super) fn training_row(b: &Board, view: &Game, input: &Input) -> Result<Value, String> {
    let seat = view.current_player_id();
    let own = &view.state.tribes[&seat];
    let decision = b.decision.as_ref().ok_or("training row needs live moves")?;
    if input.real != decision.legal.len() || input.real == 0 || input.real > input.rows.len() {
        return Err("training legal set mismatch".into());
    }
    let legal: Vec<_> = (0..input.real).map(|i| input.code(i)).collect();
    let features: Vec<_> = input.rows[..input.real].iter().map(|r| &r[..N]).collect();
    let distinct = |kind: usize, field: usize| {
        legal
            .iter()
            .filter(|m| m[0] == kind)
            .map(|m| m[field])
            .collect::<BTreeSet<_>>()
            .len()
    };
    let actions = |kind: usize| legal.iter().filter(|m| m[0] == kind).count();
    let capacity: i32 = own
        .cities
        .iter()
        .map(|c| (c.level + 1 - get_city_unit_count(&view.state, c)).max(0))
        .sum();
    let ready = [
        own.units.iter().filter(|u| !u.moved).count(),
        own.units.iter().filter(|u| !u.attacked).count(),
        own.units.iter().filter(|u| !u.moved && !u.attacked).count(),
        own.units
            .iter()
            .filter(|u| u.unit_type == UnitType::Knight && !u.attacked)
            .count(),
        distinct(2, 1),
        distinct(2, 2),
        distinct(1, 1),
        distinct(1, 2),
        actions(1),
        actions(3),
        distinct(4, 1),
        distinct(5, 1),
        distinct(5, 3),
        capacity as usize,
        actions(6) + actions(7),
        actions(8),
    ];
    Ok(json!({"state": features::state(view,seat), "ready":ready,
        "legal":legal, "features":features}))
}
