use super::*;
use crate::mapgen::get_resource_prob;
use strum::IntoEnumIterator;

fn original_chance(key: &str, tribe: TribeType, inner: bool) -> f32 {
    let base = match key {
        "fruit" => {
            if inner {
                0.18
            } else {
                0.06
            }
        }
        "crop" | "spores" => {
            if inner {
                0.18
            } else {
                0.06
            }
        }
        "game" => {
            if inner {
                0.19
            } else {
                0.06
            }
        }
        "metal" => {
            if inner {
                0.11
            } else {
                0.03
            }
        }
        "fish" => 0.50,
        _ => 0.0,
    };

    let mult = match (key, tribe) {
        // Metal modifiers
        ("metal", TribeType::XinXi) => 1.5,
        ("metal", TribeType::Vengir) => 2.0,
        // Fruit modifiers
        ("fruit", TribeType::Imperius) => 2.0,
        ("fruit", TribeType::Vengir) => 0.1,
        ("fruit", TribeType::Zebasi) => 0.5,
        ("fruit", TribeType::Quetzali) => 2.0,
        ("fruit", TribeType::Yadakk) => 1.5,
        // Game modifiers
        ("game", TribeType::Bardur) => 2.0,
        ("game", TribeType::Imperius) => 0.5,
        ("game", TribeType::Oumaji) => 0.2,
        ("game", TribeType::Vengir) => 0.1,
        // Crop modifiers
        ("crop", TribeType::Zebasi) => 2.0,
        ("crop", TribeType::Bardur) => 0.0,
        ("crop", TribeType::AiMo) => 0.1,
        ("crop", TribeType::Quetzali) => 0.1,
        ("crop", TribeType::Elyrion) => 1.5,
        ("crop", TribeType::Cymanti) => 0.0,
        // Fish modifiers
        ("fish", TribeType::Kickoo) => 1.5,
        ("fish", TribeType::Vengir) => 0.1,
        _ => 1.0,
    };

    base * mult
}

#[test]
fn typed_table_and_string_adapter_match_original_bits() {
    for tribe in TribeType::iter() {
        for inner in [false, true] {
            for key in [
                "fruit", "crop", "spores", "game", "metal", "fish", "", "starfish", "Fruit", "🍐",
            ] {
                assert_eq!(
                    get_resource_prob(key, tribe, inner).to_bits(),
                    original_chance(key, tribe, inner).to_bits()
                );
            }
        }
    }
}

#[test]
fn threshold_cap_matches_original_branch() {
    for (chance, count) in [
        (0.18, 2),
        (0.18, 3),
        (0.18, 4),
        (f32::NAN, 9),
        (-0.0, usize::MAX),
    ] {
        for count_tag in [false, true] {
            let expected = if count_tag && count >= 3 { 0.0 } else { chance };
            assert_eq!(
                capped(chance, count, count_tag).to_bits(),
                expected.to_bits()
            );
        }
    }
}
