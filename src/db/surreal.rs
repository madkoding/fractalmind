//! Helpers for the SurrealDB 4.x client.
//!
//! SurrealDB 1.x converted Rust values with serde. From 3.x on, every value
//! bound to a query or read from a response must implement
//! [`surrealdb::types::SurrealValue`]. The models in this crate keep their
//! serde attributes (string timestamps, lowercase enums, custom id parsing),
//! so they implement `SurrealValue` through serde with
//! [`impl_surreal_value_via_serde`], which keeps the stored shape unchanged.

use std::borrow::Cow;

pub use surrealdb::types::RecordId;
use surrealdb::types::{RecordIdKey, ToSql};

/// Implements [`surrealdb::types::SurrealValue`] for types that derive
/// `Serialize` and `Deserialize`, by converting them with
/// [`surrealdb::types::SerdeWrapper`].
///
/// A `RecordId` field is stored as a record link, as `Thing` was in 1.x.
macro_rules! impl_surreal_value_via_serde {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl ::surrealdb::types::SurrealValue for $ty {
                fn kind_of() -> ::surrealdb::types::Kind {
                    ::surrealdb::types::Kind::Any
                }

                fn into_value(self) -> ::surrealdb::types::Value {
                    ::surrealdb::types::SurrealValue::into_value(
                        ::surrealdb::types::SerdeWrapper(self),
                    )
                }

                fn from_value(
                    value: ::surrealdb::types::Value,
                ) -> ::std::result::Result<Self, ::surrealdb::types::Error> {
                    <::surrealdb::types::SerdeWrapper<Self> as ::surrealdb::types::SurrealValue>::from_value(value)
                        .map(|wrapper| wrapper.0)
                }
            }
        )+
    };
}

pub(crate) use impl_surreal_value_via_serde;

/// Formats a record id as `table:key`.
///
/// This is the text SurrealDB 1.x printed for a `Thing`: plain keys are
/// written as they are, and keys that are all digits or hold other characters
/// than ASCII letters, digits and `_` are wrapped in `⟨…⟩`. The API returns
/// node ids in this form, so it must not change with the client version.
pub fn record_id_to_string(id: &RecordId) -> String {
    let key = match &id.key {
        RecordIdKey::Number(number) => number.to_string(),
        RecordIdKey::String(key) => escape_rid(key).into_owned(),
        other => other.to_sql(),
    };
    format!("{}:{}", escape_rid(id.table.as_str()), key)
}

/// Escapes a table name or string key the way SurrealDB 1.x did.
fn escape_rid(s: &str) -> Cow<'_, str> {
    let plain = s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    let numeric = s.bytes().all(|b| b.is_ascii_digit());
    if plain && !numeric {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(format!("⟨{}⟩", s.replace('⟩', "\\⟩")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};
    use surrealdb::types::{SurrealValue, Value};

    #[test]
    fn plain_keys_are_not_escaped() {
        let id = RecordId::new("nodes", "abc123");
        assert_eq!(record_id_to_string(&id), "nodes:abc123");
    }

    #[test]
    fn keys_like_1x_things_are_escaped() {
        assert_eq!(
            record_id_to_string(&RecordId::new("nodes", "1")),
            "nodes:⟨1⟩"
        );
        assert_eq!(
            record_id_to_string(&RecordId::new(
                "fractal_models",
                "550e8400-e29b-41d4-a716-446655440000"
            )),
            "fractal_models:⟨550e8400-e29b-41d4-a716-446655440000⟩"
        );
        assert_eq!(
            record_id_to_string(&RecordId::new("nodes", 7i64)),
            "nodes:7"
        );
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct Linked {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<RecordId>,
        target: RecordId,
        name: String,
    }

    impl_surreal_value_via_serde!(Linked);

    #[test]
    fn record_ids_round_trip_as_record_links() {
        let linked = Linked {
            id: Some(RecordId::new("edges", "e1")),
            target: RecordId::new("nodes", "n1"),
            name: "link".to_string(),
        };

        let value = linked.clone().into_value();
        let Value::Object(object) = &value else {
            panic!("expected an object, got {value:?}");
        };
        assert!(matches!(object.get("target"), Some(Value::RecordId(_))));
        assert!(matches!(object.get("id"), Some(Value::RecordId(_))));

        assert_eq!(Linked::from_value(value).unwrap(), linked);
    }
}
