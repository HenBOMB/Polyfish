use std::fmt;

use serde::de::{SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::types::{StructureType, UnitEffect};

macro_rules! enum_set {
    ($(#[$attribute:meta])* $name:ident($mask:ty), $entry:ty) => {
        $(#[$attribute])*
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
        #[repr(transparent)]
        pub struct $name($mask);

        // Check the full enum representation range even when a variant has no callers.
        const _: () = {
            let mut id = i8::MIN as i16;
            while id <= i8::MAX as i16 {
                if <$entry>::from_repr(id as i8).is_some() {
                    assert!(id >= 0 && (id as u32) < <$mask>::BITS);
                }
                id += 1;
            }
        };

        impl $name {
            pub fn is_empty(&self) -> bool {
                self.0 == 0
            }

            pub fn contains(&self, entry: &$entry) -> bool {
                self.0 & Self::bit(*entry) != 0
            }

            pub fn insert(&mut self, entry: $entry) -> bool {
                let bit = Self::bit(entry);
                let inserted = self.0 & bit == 0;
                self.0 |= bit;
                inserted
            }

            pub fn remove(&mut self, entry: &$entry) -> bool {
                let bit = Self::bit(*entry);
                let removed = self.0 & bit != 0;
                self.0 &= !bit;
                removed
            }

            fn bit(entry: $entry) -> $mask {
                (1 as $mask) << entry as u32
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut sequence = serializer.serialize_seq(Some(self.0.count_ones() as usize))?;
                let mut mask = self.0;
                while mask != 0 {
                    let id = mask.trailing_zeros() as i8;
                    sequence.serialize_element(&id)?;
                    mask &= mask - 1;
                }
                sequence.end()
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct SetVisitor;

                impl<'de> Visitor<'de> for SetVisitor {
                    type Value = $name;

                    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                        formatter.write_str("a sequence of numeric enum IDs")
                    }

                    fn visit_seq<A: SeqAccess<'de>>(
                        self,
                        mut sequence: A,
                    ) -> Result<Self::Value, A::Error> {
                        let mut set = $name::default();
                        while let Some(entry) = sequence.next_element()? {
                            set.insert(entry);
                        }
                        Ok(set)
                    }
                }

                deserializer.deserialize_seq(SetVisitor)
            }
        }
    };
}

enum_set!(
    /// Unit effects stored inline by numeric effect ID.
    UnitEffects(u16),
    UnitEffect
);

enum_set!(
    /// Improvements with limited builds, stored inline by structure ID.
    UniqueImprovements(u128),
    StructureType
);

impl UnitEffects {
    pub fn clear(&mut self) {
        self.0 = 0;
    }
}

#[cfg(test)]
#[path = "enum_sets_tests.rs"]
mod tests;
