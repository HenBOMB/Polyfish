pub(super) fn retain(candidates: &mut Vec<i32>, keep: impl Fn(i32) -> bool) {
    let mut read = 0;
    let mut write = 0;
    while read < candidates.len() {
        let candidate = candidates[read];
        if keep(candidate) {
            candidates[write] = candidate;
            write += 1;
        }
        read += 1;
    }
    candidates.resize(write, 0);
}

#[cfg(test)]
mod tests {
    use super::retain;

    fn assert_matches_standard(original: &[i32], keep: impl Fn(i32) -> bool) {
        let mut expected = original.to_vec();
        expected.retain(|&candidate| keep(candidate));
        let mut actual = original.to_vec();
        let original_capacity = actual.capacity();
        retain(&mut actual, keep);
        assert_eq!(actual, expected);
        assert_eq!(actual.capacity(), original_capacity);
    }

    #[test]
    fn stable_compaction_boundaries() {
        assert_matches_standard(&[], |_| true);
        assert_matches_standard(&[i32::MIN, 0, i32::MAX], |_| false);
        assert_matches_standard(&[i32::MIN, 0, i32::MAX], |_| true);
        assert_matches_standard(&[3, -7, 5, 5, -4, 9], |x| x == 3 || x == 5 || x == 9);
        assert_matches_standard(&[3, -7, 5, 5, -4, 9], |x| x < 0);
    }

    #[test]
    fn every_small_keep_mask() {
        let candidates: Vec<i32> = (0..10).rev().collect();
        for keep_mask in 0..(1 << candidates.len()) {
            assert_matches_standard(&candidates, |x| (keep_mask >> x) & 1 == 1);
        }
    }
}
