use indexmap::{IndexMap, map::Entry};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A new game needs neither a hash seed nor an allocation for an empty map.
#[derive(Clone, Debug)]
pub struct DeferredMap<V>(Option<Box<IndexMap<i32, V>>>);

impl<V> Default for DeferredMap<V> {
    fn default() -> Self {
        Self(None)
    }
}

impl<V> DeferredMap<V> {
    pub fn get(&self, key: &i32) -> Option<&V> {
        match &self.0 {
            Some(entries) => entries.get(key),
            None => None,
        }
    }

    pub fn get_mut(&mut self, key: &i32) -> Option<&mut V> {
        self.0.as_mut()?.get_mut(key)
    }

    pub fn contains_key(&self, key: &i32) -> bool {
        self.get(key).is_some()
    }

    pub fn entry(&mut self, key: i32) -> Entry<'_, i32, V> {
        self.0.get_or_insert_with(Box::default).entry(key)
    }

    pub fn insert(&mut self, key: i32, value: V) -> Option<V> {
        self.0.get_or_insert_with(Box::default).insert(key, value)
    }

    pub fn shift_remove(&mut self, key: &i32) -> Option<V> {
        self.0.as_mut()?.shift_remove(key)
    }

    pub fn retain(&mut self, keep: impl FnMut(&i32, &mut V) -> bool) {
        if let Some(map) = &mut self.0 {
            map.retain(keep);
        }
    }

    pub fn clear(&mut self) {
        self.0 = None;
    }

    pub fn len(&self) -> usize {
        self.0.as_deref().map_or(0, IndexMap::len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn iter(&self) -> indexmap::map::Iter<'_, i32, V> {
        self.0
            .as_deref()
            .map_or_else(Default::default, IndexMap::iter)
    }
}

impl<V: PartialEq> PartialEq for DeferredMap<V> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 || (self.is_empty() && other.is_empty())
    }
}

impl<'a, V> IntoIterator for &'a DeferredMap<V> {
    type Item = (&'a i32, &'a V);
    type IntoIter = indexmap::map::Iter<'a, i32, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<V: Serialize> Serialize for DeferredMap<V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self)
    }
}

impl<'de, V: Deserialize<'de>> Deserialize<'de> for DeferredMap<V> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let map = IndexMap::deserialize(d)?;
        Ok(Self((!map.is_empty()).then(|| Box::new(map))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_maps_keep_keys_order_and_empty_object_encoding() {
        let mut m = DeferredMap::<i32>::default();
        assert_eq!(serde_json::to_string(&m).unwrap(), "{}");
        assert!(m.get(&0).is_none());
        m.retain(|_, _| false);
        assert!(m.0.is_none());
        let raw = r#"{"33":3,"-5":1,"0":2}"#;
        m = serde_json::from_str(raw).unwrap();
        assert_eq!(serde_json::to_string(&m).unwrap(), raw);
        *m.entry(33).or_default() += 1;
        assert_eq!(m.shift_remove(&33), Some(4));
        m.retain(|_, _| false);
        assert_eq!(m, DeferredMap::default());
        assert!(serde_json::from_str::<DeferredMap<i32>>("null").is_err());
    }
}
