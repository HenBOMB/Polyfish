use super::GenTile;

pub(super) fn count_matching(
    map: &[GenTile],
    sites: &[i32],
    matches: &impl Fn(&Option<String>) -> bool,
) -> usize {
    let mut slot = 0;
    let mut count = 0;
    while slot < sites.len() {
        let index = sites[slot] as usize;
        count += matches(&map[index].above) as usize;
        slot += 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counting_matches_the_original_ordered_scan() {
        let mut map: Vec<_> = (0..5).map(GenTile::new).collect();
        for (index, tag) in [(0, "fruit"), (1, "village"), (3, "game"), (4, "fruit")] {
            map[index].above = Some(tag.to_string());
        }
        for sites in [vec![], vec![0], vec![1, 4, 3, 0, 2], vec![0, 0, 3]] {
            for primary in ["fruit", "game", "metal", ""] {
                let mut expected = 0;
                for &index in &sites {
                    if map[index as usize].above.as_deref() == Some(primary) {
                        expected += 1;
                    }
                }
                let trace = std::cell::RefCell::new(Vec::new());
                let matches = |tag: &Option<String>| {
                    trace.borrow_mut().push(tag.clone());
                    tag.as_deref() == Some(primary)
                };
                assert_eq!(count_matching(&map, &sites, &matches), expected);
                assert_eq!(
                    trace.into_inner(),
                    sites
                        .iter()
                        .map(|&index| map[index as usize].above.clone())
                        .collect::<Vec<_>>()
                );
            }
        }
    }
}
