use polyfish_range_spike::dotnet_rng::DotNetRandom;

fn round_significand(value: u128) -> u128 {
    let bits = u128::BITS - value.leading_zeros();
    let shift = bits.saturating_sub(53);
    if shift == 0 {
        return value;
    }
    let quantum = 1u128 << shift;
    let quotient = value >> shift;
    let remainder = value & (quantum - 1);
    let round_up = 2 * remainder > quantum || (2 * remainder == quantum && quotient & 1 == 1);
    (quotient + u128::from(round_up)) << shift
}

fn dyadic_reference(sample: i32, min: i32, max: i32) -> i32 {
    let span = (i64::from(max) - i64::from(min)) as u128;
    let unit_sample = round_significand((sample as u128) * 2_147_483_649);
    let offset = round_significand(unit_sample * span) >> 62;
    (i64::from(min) + (offset as i64)) as i32
}

fn main() {
    let mut seed_zero = DotNetRandom::new(0);
    let integer_sample = seed_zero.clone().internal_sample();
    let span = 568_587_932;
    let floating = seed_zero.next_range(0, span);
    let integer = (i64::from(integer_sample) * i64::from(span)) / 2_147_483_647;
    let reciprocal_bits = (1.0 / (i32::MAX as f64)).to_bits();
    assert_eq!(
        (integer_sample, floating, integer),
        (1_559_595_546, 412_933_159, 412_933_158)
    );
    assert_eq!(reciprocal_bits, 0x3e00000000200000);
    println!(
        "sample={integer_sample}, width={span}, production={floating}, integer quotient={integer}, reciprocal bits={reciprocal_bits:#018x}"
    );

    let mut unchanged = seed_zero.clone();
    assert_eq!(unchanged.next_range(8, 8), 8);
    assert_eq!(unchanged.next_range(8, -8), 8);
    assert_eq!(unchanged, seed_zero);

    let ranges = [
        (0, 1),
        (2, 4),
        (2, 5),
        (3, 7),
        (0, 5),
        (0, 6),
        (0, 7),
        (0, 8),
        (0, 9),
        (0, 10),
        (0, 11),
        (0, 568_587_932),
        (0, i32::MAX),
        (i32::MIN, i32::MAX),
        (i32::MIN, -22),
        (999, i32::MAX),
    ];
    let mut checks = 0;
    for seed in [i32::MIN, i32::MAX, 1_333_158_113, 1_235_545_220]
        .into_iter()
        .chain(0..64)
    {
        let mut raw = DotNetRandom::new(seed);
        let mut sampled = raw.clone();
        for (min, max) in ranges.into_iter().cycle().take(4096) {
            let raw_draw = raw.internal_sample();
            let actual = sampled.next_range(min, max);
            assert_eq!(actual, dyadic_reference(raw_draw, min, max));
            assert!((min..max).contains(&actual));
            assert_eq!(sampled, raw);
            checks += 1;
        }
    }
    println!(
        "{checks} production draws matched the independent dyadic evaluator, range bounds and RNG state"
    );
}
