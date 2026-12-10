use super::*;
use strum::IntoEnumIterator;

fn previous_roll(
    rng: &mut DotNetRandom,
    mut current_res_count: usize,
    tribe: TribeType,
    primary_res: &str,
    inner: bool,
    terrain: TerrainType,
) -> (Option<String>, usize) {
    let tag = match terrain {
        TerrainType::Field => {
            let fp = resource_probability::chance(ResourceType::Fruit, tribe, inner);
            let count_fruit = primary_res == "fruit" && inner;
            let fp = if count_fruit && current_res_count >= 3 {
                0.0
            } else {
                fp
            };

            let (cp, res_name) = if tribe == TribeType::Cymanti {
                (
                    resource_probability::chance(ResourceType::Spores, tribe, inner),
                    "spores",
                )
            } else {
                (
                    resource_probability::chance(ResourceType::Crop, tribe, inner),
                    "crop",
                )
            };

            let count_farm = primary_res == res_name && inner;
            let cp = if count_farm && current_res_count >= 3 {
                0.0
            } else {
                cp
            };

            let r = rng.next_float();
            let (tag, count) = resource_rolls::field(
                r,
                fp,
                cp,
                res_name,
                current_res_count,
                count_fruit,
                count_farm,
            );
            current_res_count = count;
            tag.map(|value| value.to_string())
        }
        TerrainType::Forest => {
            let gp = resource_probability::chance(ResourceType::Game, tribe, inner);
            let count_game = primary_res == "game" && inner;
            let gp = if count_game && current_res_count >= 3 {
                0.0
            } else {
                gp
            };

            let (tag, count) =
                resource_rolls::single(rng.next_float(), gp, "game", current_res_count, count_game);
            current_res_count = count;
            tag.map(|value| value.to_string())
        }
        TerrainType::Mountain => {
            let (tag, _) = resource_rolls::single(
                rng.next_float(),
                resource_probability::chance(ResourceType::Metal, tribe, inner),
                "metal",
                current_res_count,
                false,
            );
            tag.map(|value| value.to_string())
        }
        TerrainType::Water => {
            let fip = resource_probability::chance(ResourceType::Fish, tribe, inner);
            let count_fish = primary_res == "fish" && inner;
            let fip = if count_fish && current_res_count >= 3 {
                0.0
            } else {
                fip
            };

            let (tag, count) = resource_rolls::single(
                rng.next_float(),
                fip,
                "fish",
                current_res_count,
                count_fish,
            );
            current_res_count = count;
            tag.map(|value| value.to_string())
        }
        _ => None,
    };
    (tag, current_res_count)
}

#[test]
fn extracted_choice_matches_previous_callback_and_full_rng_state() {
    for seed in [i32::MIN, -9876, -1, 0, 1, 42, 33171, i32::MAX] {
        let mut actual_rng = DotNetRandom::new(seed);
        let mut previous_rng = actual_rng.clone();
        for tribe in TribeType::iter() {
            for primary in [
                "", "fruit", "crop", "spores", "game", "metal", "fish", "FRUIT", "é",
            ] {
                for terrain in TerrainType::iter() {
                    for inner in [false, true] {
                        for mut count in [0, 1, 2, 3, 7, usize::MAX] {
                            let expected = previous_roll(
                                &mut previous_rng,
                                count,
                                tribe,
                                primary,
                                inner,
                                terrain,
                            );
                            let tag =
                                choose(&mut actual_rng, &mut count, tribe, primary, inner, terrain);
                            assert_eq!(
                                (tag, count),
                                expected,
                                "{seed} {tribe:?} {primary} {terrain:?} {inner}"
                            );
                            assert_eq!(actual_rng, previous_rng);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn extracted_preparation_matches_previous_radius_and_tag_matcher() {
    let width = 4;
    let mut map: Vec<_> = (0..width * width).map(GenTile::new).collect();
    for (tile, tag) in map.iter_mut().zip(
        [Some("fruit"), None, Some("game"), Some(""), Some("é")]
            .into_iter()
            .cycle(),
    ) {
        tile.above = tag.map(str::to_string);
    }
    for center in 0..width * width {
        for primary in ["", "fruit", "crop", "game", "é"] {
            let mut expected = 0;
            if !primary.is_empty() {
                for index in get_square_indices(center, 1, width) {
                    if map[index as usize].above.as_deref() == Some(primary) {
                        expected += 1;
                    }
                }
            }
            assert_eq!(prepare(&map, center, width, primary), expected);
        }
    }
}
