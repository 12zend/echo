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
//! In the consistent mode the parameters that declare `derived` are recomputed from their
//! changed inputs; [`ParamSet::warnings`] lists what stays at its real value. The local mode
//! changes one parameter of the set it is given to, so the region is whatever that set drives
//! (one lab, one object). The direct mode replaces the value and nothing else.
//!
//! - [`Preset`] is a named set of overrides from `presets/*.toml`.
//! - [`Keyframes`] animates the parameters declared `keyframable`.

mod def;
mod error;
mod keyframes;
mod overrides;
mod preset;
mod registry;
mod unit;

pub use def::{ParamDef, Propagation};
pub use error::ParamError;
pub use keyframes::{Interpolation, Keyframes, Track};
pub use overrides::{NonDefault, Override, Overrides, ParamSet};
pub use preset::Preset;
pub use registry::{ParamQuantity, Registry};
pub use unit::parse_unit;
