use super::*;
use crate::states::{TribeState, UnitState};
use crate::types::{TribeType, UnitType};
use serde_json::json;
use strum::IntoEnumIterator;

#[test]
fn unit_effect_set_reports_membership_changes_for_every_variant() {
    assert_eq!(std::mem::size_of::<UnitEffects>(), 2);
    let mut effects = UnitEffects::default();
    assert!(effects.is_empty());
    for effect in UnitEffect::iter() {
        assert!(!effects.contains(&effect));
        assert!(!effects.remove(&effect));
        assert!(effects.insert(effect));
        assert!(!effects.insert(effect));
        assert!(effects.contains(&effect));
    }
    assert!(!effects.is_empty());

    let all = effects;
    for effect in UnitEffect::iter() {
        assert!(effects.remove(&effect));
        assert!(!effects.remove(&effect));
        assert!(!effects.contains(&effect));
        assert!(all.contains(&effect));
    }
    assert!(effects.is_empty());

    effects = all;
    effects.clear();
    assert!(effects.is_empty());
    assert_eq!(serde_json::to_value(effects).unwrap(), json!([]));
}

#[test]
fn unit_effect_legacy_arrays_are_deduplicated_and_saved_in_id_order() {
    let mut legacy = json!({
        "owner": 1,
        "type": UnitType::Warrior,
        "hp": 10,
        "coords": {"x": 1, "y": 1, "idx": 12},
    });
    let without_effects: UnitState = serde_json::from_value(legacy.clone()).unwrap();
    assert!(without_effects.effects.is_empty());

    legacy["effects"] = json!([8, 6, 4, 2, 0, 7, 5, 3, 1, 0, 8]);
    let unit: UnitState = serde_json::from_value(legacy).unwrap();
    let saved = serde_json::to_value(&unit).unwrap();
    assert_eq!(saved["effects"], json!([0, 1, 2, 3, 4, 5, 6, 7, 8]));
    let restored: UnitState = serde_json::from_value(saved).unwrap();
    assert_eq!(restored.effects, unit.effects);
}

#[test]
fn unit_effect_serde_rejects_invalid_values_and_shapes() {
    for input in [
        "[-1]",
        "[9]",
        "[16]",
        "[128]",
        "[null]",
        "[\"Poison\"]",
        "[1.0]",
        "{}",
        "null",
        "0",
    ] {
        assert!(
            serde_json::from_str::<UnitEffects>(input).is_err(),
            "{input}"
        );
    }
}

#[test]
fn tribe_sets_load_legacy_arrays_and_default_to_empty() {
    let mut legacy = json!({"id": 1, "type": TribeType::Imperius});
    let defaulted: TribeState = serde_json::from_value(legacy.clone()).unwrap();
    assert!(defaulted.built_unique_improvements.is_empty());
    assert!(defaulted.known_players.is_empty());

    legacy["builtUniqueImprovements"] = json!([123, 70, 23, 0, 123]);
    legacy["knownPlayers"] = json!([64, -1, 63, 2, -1, i32::MAX, i32::MIN]);
    let tribe: TribeState = serde_json::from_value(legacy).unwrap();
    assert_eq!(tribe.known_players.len(), 6);
    let saved = serde_json::to_value(&tribe).unwrap();
    assert_eq!(saved["builtUniqueImprovements"], json!([0, 23, 70, 123]));
    assert_eq!(
        saved["knownPlayers"],
        json!([2, 63, i32::MIN, -1, 64, i32::MAX])
    );

    let mut restored: TribeState = serde_json::from_value(saved).unwrap();
    assert_eq!(
        restored.built_unique_improvements,
        tribe.built_unique_improvements
    );
    assert_eq!(restored.known_players, tribe.known_players);
    assert!(restored.known_players.remove(&64));
    assert!(!restored.known_players.remove(&64));
    assert_eq!(restored.known_players.len(), 5);
    restored.known_players.retain(|id| *id == 2);
    assert_eq!(restored.known_players.len(), 1);
    assert!(restored.known_players.remove(&2));
    assert!(restored.known_players.is_empty());
}

#[test]
fn unique_improvement_set_preserves_all_structure_ids_and_rejects_holes() {
    assert_eq!(std::mem::size_of::<UniqueImprovements>(), 16);
    let mut improvements = UniqueImprovements::default();
    for structure in StructureType::iter() {
        assert!(!improvements.contains(&structure));
        assert!(improvements.insert(structure));
        assert!(!improvements.insert(structure));
    }
    let saved = serde_json::to_string(&improvements).unwrap();
    let mut restored: UniqueImprovements = serde_json::from_str(&saved).unwrap();
    assert_eq!(restored, improvements);
    for structure in StructureType::iter() {
        assert!(restored.remove(&structure));
        assert!(!restored.remove(&structure));
    }
    assert!(restored.is_empty());
    for input in ["[-1]", "[4]", "[127]", "[128]"] {
        assert!(
            serde_json::from_str::<UniqueImprovements>(input).is_err(),
            "{input}"
        );
    }
}
