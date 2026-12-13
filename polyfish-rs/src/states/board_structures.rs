use std::{ops::Index, slice};

use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::StructureState;

type Entry = Option<StructureState>;

/// Tile-indexed structures with insertion order and support for out-of-board keys.
#[derive(Clone, Debug)]
pub struct BoardStructures {
    slots: Vec<Option<Entry>>,
    order: Vec<i32>,
    overflow: Vec<(i32, Entry)>,
}

impl Default for BoardStructures {
    fn default() -> Self {
        Self::from_rows(Vec::new(), Vec::new())
    }
}

impl BoardStructures {
    /// Every occupied slot must appear exactly once in `order`.
    pub(crate) fn from_rows(slots: Vec<Option<Entry>>, order: Vec<i32>) -> Self {
        Self {
            slots,
            order,
            overflow: Vec::new(),
        }
    }

    pub fn get(&self, key: &i32) -> Option<&Entry> {
        match self.slots.get(*key as usize) {
            Some(Some(entry)) => Some(entry),
            Some(None) => None,
            None => {
                match Self::overflow_position(&self.overflow, *key) {
                    Some(position) => Some(&self.overflow[position].1),
                    None => None,
                }
            }
        }
    }

    pub fn get_mut(&mut self, key: &i32) -> Option<&mut Entry> {
        match self.slots.get_mut(*key as usize) {
            Some(slot) => slot.as_mut(),
            None => {
                let position = Self::overflow_position(&self.overflow, *key)?;
                Some(&mut self.overflow[position].1)
            }
        }
    }

    pub fn insert(&mut self, key: i32, entry: Entry) -> Option<Entry> {
        let previous = match self.slots.get_mut(key as usize) {
            Some(slot) => slot.replace(entry),
            None => match Self::overflow_position(&self.overflow, key) {
                Some(position) => Some(std::mem::replace(&mut self.overflow[position].1, entry)),
                None => {
                    self.overflow.push((key, entry));
                    None
                }
            },
        };
        if previous.is_none() {
            self.order.push(key);
        }
        previous
    }

    pub fn shift_remove(&mut self, key: &i32) -> Option<Entry> {
        let previous = match self.slots.get_mut(*key as usize) {
            Some(slot) => slot.take()?,
            None => self
                .overflow
                .remove(Self::overflow_position(&self.overflow, *key)?)
                .1,
        };
        let position = self.order.iter().position(|stored| stored == key).unwrap();
        self.order.remove(position);
        Some(previous)
    }

    fn overflow_position(overflow: &[(i32, Entry)], key: i32) -> Option<usize> {
        let mut i = 0;
        while i < overflow.len() {
            if overflow[i].0 == key {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    pub fn contains_key(&self, key: &i32) -> bool {
        self.get(key).is_some()
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub fn clear(&mut self) {
        self.slots.fill(None);
        self.order.clear();
        self.overflow.clear();
    }

    pub fn keys(&self) -> slice::Iter<'_, i32> {
        self.order.iter()
    }

    pub fn iter(&self) -> BoardStructuresIter<'_> {
        BoardStructuresIter {
            board: self,
            keys: self.keys(),
        }
    }

    pub(super) fn for_each_mut(&mut self, mut visit: impl FnMut(i32, &mut Entry)) {
        for &key in &self.order {
            let entry = match self.slots.get_mut(key as usize) {
                Some(slot) => slot.as_mut().unwrap(),
                None => {
                    let position = Self::overflow_position(&self.overflow, key).unwrap();
                    &mut self.overflow[position].1
                }
            };
            visit(key, entry);
        }
    }
}

impl Index<&i32> for BoardStructures {
    type Output = Entry;

    fn index(&self, key: &i32) -> &Entry {
        self.get(key).expect("Structure index not found")
    }
}

#[derive(Clone)]
pub struct BoardStructuresIter<'a> {
    board: &'a BoardStructures,
    keys: slice::Iter<'a, i32>,
}

impl<'a> Iterator for BoardStructuresIter<'a> {
    type Item = (&'a i32, &'a Entry);

    fn next(&mut self) -> Option<Self::Item> {
        let key = self.keys.next()?;
        Some((key, &self.board[key]))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.keys.size_hint()
    }
}

impl DoubleEndedIterator for BoardStructuresIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let key = self.keys.next_back()?;
        Some((key, &self.board[key]))
    }
}

impl ExactSizeIterator for BoardStructuresIter<'_> {}

impl<'a> IntoIterator for &'a BoardStructures {
    type Item = (&'a i32, &'a Entry);
    type IntoIter = BoardStructuresIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl Serialize for BoardStructures {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self)
    }
}

impl<'de> Deserialize<'de> for BoardStructures {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let entries = IndexMap::<i32, Entry>::deserialize(deserializer)?;
        let tile_count = entries
            .keys()
            .filter(|key| (0..900).contains(*key))
            .max()
            .map_or(0, |key| *key as usize + 1);
        let mut board = Self::from_rows(vec![None; tile_count], Vec::with_capacity(entries.len()));
        for (key, entry) in entries {
            board.insert(key, entry);
        }
        Ok(board)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_and_overflow_entries_preserve_order_and_explicit_nulls() {
        let mut board = BoardStructures::from_rows(vec![None, Some(None), None], vec![1]);
        assert!(matches!(board.get(&0), None));
        assert!(matches!(board.get(&1), Some(None)));
        assert!(matches!(board.insert(i32::MAX, None), None));
        assert!(matches!(board.insert(-4, None), None));
        assert!(matches!(board.insert(1, Some(StructureState::default())), Some(None)));
        assert!(matches!(board.shift_remove(&-4), Some(None)));
        assert!(matches!(board.shift_remove(&0), None));
        board.insert(-4, None);
        board.for_each_mut(|key, entry| {
            if key == 1 {
                entry.as_mut().unwrap().level = 3;
            }
        });
        let keys = [1, i32::MAX, -4];
        assert_eq!(board.keys().copied().collect::<Vec<_>>(), keys);
        assert_eq!(board[&1].as_ref().unwrap().level, 3);
        let json = serde_json::to_string(&board).unwrap();
        let restored: BoardStructures = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.keys().copied().collect::<Vec<_>>(), keys);
        assert!(matches!(restored.get(&-4), Some(None)));
        assert_eq!(serde_json::to_string(&restored).unwrap(), json);
        board.clear();
        assert!(board.is_empty());
        assert!(board.get(&1).is_none());
        assert!(board.get(&i32::MAX).is_none());
    }
}
