use super::GenTile;

pub(super) fn corners(size: i32) -> [i32; 4] {
    [0, size - 1, size * (size - 1), size * size - 1]
}

pub(super) fn place(map: &mut [GenTile], size: i32, version: i32, make_tag: &impl Fn() -> String) {
    if version >= 114 {
        let sites = corners(size);
        let mut slot = 0;
        while slot < sites.len() {
            let tag = make_tag();
            let tile = &mut map[sites[slot] as usize];
            tile.above = Some(tag);
            slot += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn writes_only_corners_at_the_version_boundary() {
        for width in [1, 11, 14, 16, 18, 20, 30] {
            for version in [113, 114] {
                let mut map: Vec<_> = (0..width * width).map(GenTile::new).collect();
                for tile in &mut map {
                    tile.above = Some("old".to_string());
                }
                let writes = Cell::new(0);
                place(&mut map, width, version, &|| {
                    writes.set(writes.get() + 1);
                    writes.get().to_string()
                });
                assert_eq!(writes.get(), if version < 114 { 0 } else { 4 });
                let sites = [0, width - 1, width * (width - 1), width * width - 1];
                for (index, tile) in map.iter().enumerate() {
                    let expected = if version < 114 {
                        "old".to_string()
                    } else {
                        sites
                            .iter()
                            .rposition(|&site| site as usize == index)
                            .map_or_else(|| "old".to_string(), |slot| (slot + 1).to_string())
                    };
                    assert_eq!(tile.above.as_deref(), Some(expected.as_str()));
                }
            }
        }
    }
}
