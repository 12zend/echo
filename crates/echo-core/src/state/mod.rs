//! World state store: field registration, typed access and declaration checks.
//!
//! Fields are registered with a name, a dimension, a length and an owning process
//! (`docs/01_architecture.md` §2.3 and §3.1). Values are stored as
//! `Vec<Quantity<D>>` and retrieved with the dimension checked at run time.
//!
//! Terms: PH-01-006, PH-01-007, PH-01-021

mod error;
mod field;
mod store;

pub use error::{Access, StateError};
pub use field::{FieldId, FieldSet, FieldSpec, ProcessId};
pub use store::{MutPair, StateStore};
