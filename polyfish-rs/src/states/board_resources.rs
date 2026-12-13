use std::ops::Index;

use indexmap::IndexMap;
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::ResourceState;

mod slots;

type Entry = Option<ResourceState>;

/// Generated boards use tile-indexed slots and retain insertion order.
#[derive(Clone, Debug)]
pub struct BoardResources(Storage);

#[derive(Clone, Debug)]
enum Storage {
    Dense {
        slots: Vec<Option<Entry>>,
        order: Vec<u16>,
    },
    Sparse(IndexMap<i32, Entry>),
}

impl BoardResources {
    pub(crate) fn from_rows(slots: Vec<Option<Entry>>, order: Vec<u16>) -> Self {
        Self(Storage::Dense { slots, order })
    }

    pub(crate) fn for_board(tile_count: usize) -> Self {
        if tile_count > usize::from(u16::MAX) + 1 {
            return Self::default();
        }
        let mut slots = Vec::with_capacity(tile_count);
        while slots.len() < tile_count {
            slots.push(None);
        }
        Self(Storage::Dense {
            slots,
            order: Vec::new(),
        })
    }

    #[inline]
    pub fn get(&self, key: &i32) -> Option<&Entry> {
        match &self.0 {
            Storage::Dense { slots, .. } => slots::get(slots, *key),
            Storage::Sparse(entries) => entries.get(key),
        }
    }

    #[inline]
    pub fn get_mut(&mut self, key: &i32) -> Option<&mut Entry> {
        match &mut self.0 {
            Storage::Dense { slots, .. } => slots.get_mut(*key as usize)?.as_mut(),
            Storage::Sparse(entries) => entries.get_mut(key),
        }
    }

    pub fn insert(&mut self, key: i32, value: Entry) -> Option<Entry> {
        let index = key as usize;
        match &mut self.0 {
            Storage::Sparse(entries) => return entries.insert(key, value),
            Storage::Dense { slots, order } if index < slots.len() => {
                let previous = slots::put(slots, index, value);
                if previous.is_none() {
                    order.push(key as u16);
                }
                return previous;
            }
            Storage::Dense { .. } => {}
        }
        promote_to_sparse(self, key, value);
        None
    }

    pub fn shift_remove(&mut self, key: &i32) -> Option<Entry> {
        match &mut self.0 {
            Storage::Dense { slots, order } => {
                let previous = slots.get_mut(*key as usize)?.take()?;
                let position = order
                    .iter()
                    .position(|&index| i32::from(index) == *key)
                    .expect("occupied resource slot has a key");
                order.remove(position);
                Some(previous)
            }
            Storage::Sparse(entries) => entries.shift_remove(key),
        }
    }

    pub fn len(&self) -> usize {
        match &self.0 {
            Storage::Dense { order, .. } => order.len(),
            Storage::Sparse(entries) => entries.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains_key(&self, key: &i32) -> bool {
        self.get(key).is_some()
    }

    pub fn clear(&mut self) {
        match &mut self.0 {
            Storage::Dense { slots, order } => {
                slots.fill(None);
                order.clear();
            }
            Storage::Sparse(entries) => entries.clear(),
        }
    }

    pub fn keys(&self) -> impl Iterator<Item = i32> + '_ {
        self.iter().map(|(key, _)| key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (i32, &Entry)> + '_ {
        let (order, slots, sparse) = match &self.0 {
            Storage::Dense { order, slots } => (order.as_slice(), slots.as_slice(), None),
            Storage::Sparse(entries) => (&[][..], &[][..], Some(entries.iter())),
        };
        order
            .iter()
            .map(move |&key| (i32::from(key), slots[usize::from(key)].as_ref().unwrap()))
            .chain(
                sparse
                    .into_iter()
                    .flatten()
                    .map(|(&key, value)| (key, value)),
            )
    }

    pub(super) fn for_each_mut(&mut self, mut visit: impl FnMut(i32, &mut Entry)) {
        match &mut self.0 {
            Storage::Dense { slots, order } => {
                for &key in order.iter() {
                    visit(i32::from(key), slots[usize::from(key)].as_mut().unwrap());
                }
            }
            Storage::Sparse(entries) => {
                for (&key, entry) in entries {
                    visit(key, entry);
                }
            }
        }
    }
}

fn promote_to_sparse(board: &mut BoardResources, key: i32, value: Entry) {
    let mut ordered: IndexMap<_, _> = board
        .iter()
        .map(|(idx, value)| (idx, value.clone()))
        .collect();
    ordered.insert(key, value);
    board.0 = Storage::Sparse(ordered);
}

impl Default for BoardResources {
    fn default() -> Self {
        Self::from_rows(Vec::new(), Vec::new())
    }
}

impl Index<&i32> for BoardResources {
    type Output = Entry;

    fn index(&self, key: &i32) -> &Entry {
        self.get(key).expect("Resource index not found")
    }
}

impl Serialize for BoardResources {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.len()))?;
        for (key, value) in self.iter() {
            map.serialize_entry(&key, value)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for BoardResources {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        IndexMap::deserialize(deserializer).map(|entries| Self(Storage::Sparse(entries)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ResourceType;

    #[test]
    fn dense_round_trip_preserves_order_null_and_missing() {
        let mut resources = BoardResources::for_board(121);
        resources.insert(40, None);
        resources.insert(
            7,
            Some(ResourceState {
                resource_type: ResourceType::Fruit,
            }),
        );
        assert!(matches!(resources.get(&40), Some(None)));
        assert!(resources.get(&41).is_none());
        assert!(matches!(resources.shift_remove(&40), Some(None)));
        assert!(resources.get(&40).is_none());
        resources.insert(40, None);
        assert!(matches!(resources.insert(40, None), Some(None)));

        let json = serde_json::to_string(&resources).unwrap();
        let baseline = IndexMap::from([
            (
                7,
                Some(ResourceState {
                    resource_type: ResourceType::Fruit,
                }),
            ),
            (40, None),
        ]);
        assert_eq!(json, serde_json::to_string(&baseline).unwrap());
        let loaded: BoardResources = serde_json::from_str(&json).unwrap();
        assert_eq!(loaded.keys().collect::<Vec<_>>(), vec![7, 40]);
        assert!(matches!(loaded.get(&40), Some(None)));
        assert!(loaded.get(&41).is_none());
        assert_eq!(serde_json::to_string(&loaded).unwrap(), json);
    }

    #[test]
    fn out_of_range_key_preserves_dense_entries_in_order() {
        let mut resources = BoardResources::for_board(121);
        resources.insert(120, None);
        resources.insert(0, None);
        resources.insert(-7, None);
        assert_eq!(resources.keys().collect::<Vec<_>>(), vec![120, 0, -7]);
        assert!(matches!(resources.get(&120), Some(None)));
        assert!(matches!(resources.get(&-7), Some(None)));
        resources.clear();
        assert!(resources.is_empty());
    }
}
