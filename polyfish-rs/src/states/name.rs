use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{fmt, ops::Deref};

/// Unnamed cities, games and players start without constructing an owned string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateName(Option<String>);

impl Default for StateName {
    fn default() -> Self {
        Self(None)
    }
}

impl Deref for StateName {
    type Target = str;

    fn deref(&self) -> &str {
        self.0.as_deref().unwrap_or("")
    }
}

impl fmt::Display for StateName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self)
    }
}

impl From<String> for StateName {
    fn from(name: String) -> Self {
        Self((!name.is_empty()).then_some(name))
    }
}

impl From<&str> for StateName {
    fn from(name: &str) -> Self {
        name.to_owned().into()
    }
}

impl Serialize for StateName {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self)
    }
}

impl<'de> Deserialize<'de> for StateName {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d).map(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_still_strings() {
        for name in ["", "Λήμνος", "New Town 🐟"] {
            let json = serde_json::to_string(name).unwrap();
            let loaded: StateName = serde_json::from_str(&json).unwrap();
            assert_eq!(&*loaded, name);
            assert_eq!(serde_json::to_string(&loaded).unwrap(), json);
        }
        assert!(serde_json::from_str::<StateName>("null").is_err());
    }
}
