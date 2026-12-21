//! `echo-params` — Counterfactual parameter registry: loads `params/**/*.toml`, defaults equal reality, overrides and propagation modes.
//!
//! 担当分野: 反事実パラメータ（全分野）（`docs/01_architecture.md` §11）。
//!
//! - [`Registry`] loads the definitions and answers typed lookups of defaults.
//! - [`Overrides`] collects scene-level changes. [`Registry::with_overrides`] validates
//!   them and returns a [`ParamSet`].
//! - [`ParamSet::non_default`] lists the changes for reproduction metadata.
//! - [`Registry::defaults_hash`] is checked against `params/DEFAULTS.lock` by the
//!   `golden` test. Changing a default requires lead approval.
//!
//! Propagation modes are recorded and validated only. Recomputing the dependency
//! graph is a later task.

mod def;
mod error;
mod overrides;
mod registry;
mod unit;

pub use def::{ParamDef, Propagation};
pub use error::ParamError;
pub use overrides::{NonDefault, Override, Overrides, ParamSet};
pub use registry::{ParamQuantity, Registry};
pub use unit::parse_unit;
