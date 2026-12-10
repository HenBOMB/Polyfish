pub(super) fn empty<T>() -> Vec<(i32, T)> {
    Vec::new()
}

pub(super) fn get<T>(tiles: &[(i32, T)], key: i32) -> Option<&T> {
    match tiles.get(key as usize) {
        Some((_, tile)) => Some(tile),
        None => None,
    }
}

pub(super) fn get_mut<T>(tiles: &mut [(i32, T)], key: i32) -> Option<&mut T> {
    match tiles.get_mut(key as usize) {
        Some((_, tile)) => Some(tile),
        None => None,
    }
}

pub(super) fn insert<T>(tiles: &mut Vec<(i32, T)>, key: i32, tile: T) -> Result<Option<T>, T> {
    if key as usize == tiles.len() {
        tiles.push((key, tile));
        Ok(None)
    } else if let Some(previous) = get_mut(tiles, key) {
        Ok(Some(std::mem::replace(previous, tile)))
    } else {
        Err(tile)
    }
}
