pub(super) fn get<T>(slots: &[Option<T>], key: i32) -> Option<&T> {
    match slots.get(key as usize) {
        Some(Some(value)) => Some(value),
        _ => None,
    }
}

pub(super) fn put<T>(slots: &mut [Option<T>], key: usize, value: T) -> Option<T> {
    std::mem::replace(&mut slots[key], Some(value))
}
