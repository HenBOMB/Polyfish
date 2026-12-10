fn selected(tag: &'static str, count: usize, count_tag: bool) -> (Option<&'static str>, usize) {
    (Some(tag), if count_tag { count + 1 } else { count })
}

pub(super) fn field(
    sample: f32,
    fruit: f32,
    farm: f32,
    farm_tag: &'static str,
    count: usize,
    count_fruit: bool,
    count_farm: bool,
) -> (Option<&'static str>, usize) {
    if sample < fruit {
        selected("fruit", count, count_fruit)
    } else if sample < fruit + farm {
        selected(farm_tag, count, count_farm)
    } else {
        (None, count)
    }
}

pub(super) fn single(
    sample: f32,
    threshold: f32,
    tag: &'static str,
    count: usize,
    count_tag: bool,
) -> (Option<&'static str>, usize) {
    if sample < threshold {
        selected(tag, count, count_tag)
    } else {
        (None, count)
    }
}

#[cfg(test)]
mod tests {
    use super::{field, single};

    #[test]
    fn matches_original_field_branch_at_binary32_boundaries() {
        for fruit in [0.0, 0.06, 0.18, 0.36, 1.0, f32::NAN] {
            for farm in [0.0, f32::from_bits(0x33800000), 0.06, 0.18, 0.36] {
                let rounded_sum = fruit + farm;
                for sample in [0.0, fruit, rounded_sum, 1.0, f32::NAN] {
                    for farm_tag in ["crop", "spores"] {
                        for count_fruit in [false, true] {
                            for count_farm in [false, true] {
                                let mut count = 2;
                                let tag = if sample < fruit {
                                    if count_fruit {
                                        count += 1;
                                    }
                                    Some("fruit")
                                } else if sample < fruit + farm {
                                    if count_farm {
                                        count += 1;
                                    }
                                    Some(farm_tag)
                                } else {
                                    None
                                };
                                assert_eq!(
                                    field(
                                        sample,
                                        fruit,
                                        farm,
                                        farm_tag,
                                        2,
                                        count_fruit,
                                        count_farm
                                    ),
                                    (tag, count),
                                );
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            field(1.0, 1.0, f32::from_bits(0x33800000), "crop", 2, true, true),
            (None, 2)
        );
    }

    #[test]
    fn matches_original_single_branch_and_counter() {
        for tag in ["game", "metal", "fish"] {
            for threshold in [0.0, 0.06, 0.19, 0.5, 0.75, f32::NAN] {
                for sample in [-0.0, 0.0, threshold, 1.0, f32::NAN] {
                    for count_tag in [false, true] {
                        let mut count = usize::MAX - 1;
                        let selected = if sample < threshold {
                            if count_tag {
                                count += 1;
                            }
                            Some(tag)
                        } else {
                            None
                        };
                        assert_eq!(
                            single(sample, threshold, tag, usize::MAX - 1, count_tag),
                            (selected, count),
                        );
                    }
                }
            }
        }
    }
}
