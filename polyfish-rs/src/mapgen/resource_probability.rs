use super::PRIMARY_RESOURCE_CAP;
use crate::types::{ResourceType, TribeType};

fn factor_bits(resource: ResourceType, tribe: TribeType, inner: bool) -> (u32, u32) {
    use ResourceType::{Crop, Fish, Fruit, Game, Metal, Spores};
    use TribeType::{
        AiMo, Bardur, Cymanti, Elyrion, Imperius, Kickoo, Oumaji, Quetzali, Vengir, XinXi, Yadakk,
        Zebasi,
    };

    let base = match resource {
        Fruit | Crop | Spores => {
            if inner {
                const { 0.18f32.to_bits() }
            } else {
                const { 0.06f32.to_bits() }
            }
        }
        Game => {
            if inner {
                const { 0.19f32.to_bits() }
            } else {
                const { 0.06f32.to_bits() }
            }
        }
        Metal => {
            if inner {
                const { 0.11f32.to_bits() }
            } else {
                const { 0.03f32.to_bits() }
            }
        }
        Fish => const { 0.50f32.to_bits() },
        _ => const { 0.0f32.to_bits() },
    };

    let multiplier = match (resource, tribe) {
        (Metal, XinXi) => const { 1.5f32.to_bits() },
        (Metal, Vengir) => const { 2.0f32.to_bits() },
        (Fruit, Imperius | Quetzali) => const { 2.0f32.to_bits() },
        (Fruit, Vengir) => const { 0.1f32.to_bits() },
        (Fruit, Zebasi) => const { 0.5f32.to_bits() },
        (Fruit, Yadakk) => const { 1.5f32.to_bits() },
        (Game, Bardur) => const { 2.0f32.to_bits() },
        (Game, Imperius) => const { 0.5f32.to_bits() },
        (Game, Oumaji) => const { 0.2f32.to_bits() },
        (Game, Vengir) => const { 0.1f32.to_bits() },
        (Crop, Zebasi) => const { 2.0f32.to_bits() },
        (Crop, Bardur | Cymanti) => const { 0.0f32.to_bits() },
        (Crop, AiMo | Quetzali) => const { 0.1f32.to_bits() },
        (Crop, Elyrion) => const { 1.5f32.to_bits() },
        (Fish, Kickoo) => const { 1.5f32.to_bits() },
        (Fish, Vengir) => const { 0.1f32.to_bits() },
        _ => const { 1.0f32.to_bits() },
    };

    (base, multiplier)
}

pub(super) fn chance(resource: ResourceType, tribe: TribeType, inner: bool) -> f32 {
    let (base, multiplier) = factor_bits(resource, tribe, inner);
    f32::from_bits(base) * f32::from_bits(multiplier)
}

pub(super) fn capped(chance: f32, count: usize, count_tag: bool) -> f32 {
    if count_tag && count >= PRIMARY_RESOURCE_CAP {
        0.0
    } else {
        chance
    }
}

#[cfg(test)]
#[path = "resource_probability_tests.rs"]
mod tests;
