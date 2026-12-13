use super::{PlayerId, TribeState};
use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::ops::{Index, IndexMut};

type Entry = (PlayerId, TribeState);

/// Generated seats have keys 1..=n. Imported and custom games retain their original keys and order.
#[derive(Clone, Debug)]
pub struct BoardTribes(Vec<Entry>);

impl Default for BoardTribes {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl BoardTribes {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self(Vec::with_capacity(n))
    }

    pub(crate) fn push_seat(&mut self, id: PlayerId, player: TribeState) {
        self.0.push((id, player));
    }

    #[inline]
    fn position(&self, key: PlayerId) -> Option<usize> {
        if key > 0 {
            let slot = (key - 1) as usize;
            if slot < self.0.len() && self.0[slot].0 == key {
                return Some(slot);
            }
        }
        let mut i = 0;
        while i < self.0.len() {
            if self.0[i].0 == key {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    #[inline]
    pub fn get(&self, key: &PlayerId) -> Option<&TribeState> {
        match self.position(*key) {
            Some(i) => Some(&self.0[i].1),
            None => None,
        }
    }

    pub fn get_mut(&mut self, key: &PlayerId) -> Option<&mut TribeState> {
        let i = self.position(*key)?;
        Some(&mut self.0[i].1)
    }

    pub fn insert(&mut self, key: PlayerId, value: TribeState) -> Option<TribeState> {
        if let Some(old) = self.get_mut(&key) {
            return Some(std::mem::replace(old, value));
        }
        self.0.push((key, value));
        None
    }

    pub fn contains_key(&self, key: &PlayerId) -> bool {
        self.position(*key).is_some()
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn iter(&self) -> <&Self as IntoIterator>::IntoIter {
        self.into_iter()
    }

    pub fn iter_mut(&mut self) -> <&mut Self as IntoIterator>::IntoIter {
        self.into_iter()
    }

    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &PlayerId> + ExactSizeIterator + Clone {
        self.0.iter().map(|(key, _)| key)
    }

    pub fn values(
        &self,
    ) -> impl DoubleEndedIterator<Item = &TribeState> + ExactSizeIterator + Clone {
        self.0.iter().map(|(_, value)| value)
    }

    pub fn values_mut(
        &mut self,
    ) -> impl DoubleEndedIterator<Item = &mut TribeState> + ExactSizeIterator {
        self.0.iter_mut().map(|(_, value)| value)
    }
}

impl<'a> IntoIterator for &'a BoardTribes {
    type Item = (&'a PlayerId, &'a TribeState);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, Entry>, fn(&'a Entry) -> Self::Item>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter().map(|(key, value)| (key, value))
    }
}

impl<'a> IntoIterator for &'a mut BoardTribes {
    type Item = (&'a PlayerId, &'a mut TribeState);
    type IntoIter = std::iter::Map<std::slice::IterMut<'a, Entry>, fn(&'a mut Entry) -> Self::Item>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut().map(|(key, value)| (&*key, value))
    }
}

impl Index<&PlayerId> for BoardTribes {
    type Output = TribeState;
    fn index(&self, key: &PlayerId) -> &TribeState {
        self.get(key).expect("missing player")
    }
}

impl IndexMut<&PlayerId> for BoardTribes {
    fn index_mut(&mut self, key: &PlayerId) -> &mut TribeState {
        self.get_mut(key).expect("missing player")
    }
}

impl Serialize for BoardTribes {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self)
    }
}

impl<'de> Deserialize<'de> for BoardTribes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let ordered = IndexMap::<PlayerId, TribeState>::deserialize(deserializer)?;
        Ok(Self(ordered.into_iter().collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loaded_and_generated_keys_match_ordered_map_semantics() {
        for keys in [
            vec![1, 2, 3, 4, 5, 6],
            vec![2, 1, 4, 9, 0, -1, i32::MAX, i32::MIN],
            vec![4, 3, 2, 1, 2, 4],
        ] {
            let mut reference = IndexMap::new();
            let mut players = BoardTribes::default();
            for (n, &id) in keys.iter().enumerate() {
                let player = TribeState {
                    id: n as i32,
                    stars: n as i32,
                    ..Default::default()
                };
                let old = reference.insert(id, player.clone());
                assert_eq!(players.insert(id, player).map(|p| p.id), old.map(|p| p.id));
            }
            let json = serde_json::to_string(&reference).unwrap();
            assert_eq!(serde_json::to_string(&players).unwrap(), json);
            let mut loaded: BoardTribes = serde_json::from_str(&json).unwrap();
            assert_eq!(
                loaded.keys().collect::<Vec<_>>(),
                reference.keys().collect::<Vec<_>>()
            );
            for (&key, player) in &mut loaded {
                assert_eq!(player.id, reference[&key].id);
                player.stars += 1;
            }
            for &key in reference.keys() {
                assert_eq!(loaded.get(&key).unwrap().stars, reference[&key].stars + 1);
                loaded[&key].stars = reference[&key].stars;
            }
            assert_eq!(serde_json::to_string(&loaded).unwrap(), json);
            assert!(loaded.get(&99).is_none());
            assert!(loaded.get_mut(&99).is_none());
            loaded.clear();
            assert!(loaded.is_empty());
            assert!(!players.is_empty());
        }
    }
}
