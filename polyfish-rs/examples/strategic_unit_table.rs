//! Unit attributes indexed by the pilot's packed six-plane code.
use polyfish::{SkillType, UnitType, settings::get_unit_setting};
use serde_json::json;
use strum::IntoEnumIterator;

fn main() {
    let mut rows = vec![json!([0, 0, 0, 0, 0])];
    for kind in UnitType::iter() {
        let unit = get_unit_setting(kind);
        let reach = unit.range
            + if unit.skills.contains(&SkillType::Dash) {
                unit.movement
            } else {
                0
            };
        rows.push(json!([
            unit.cost,
            unit.attack,
            unit.defense,
            unit.health,
            reach
        ]));
    }
    println!("{}", json!(rows));
}
