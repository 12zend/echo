//! `echo-validate` — Validation harness: analytic comparison, convergence order estimation, golden comparisons, JSON reports.
//!
//! 担当分野: 検証ハーネス（`docs/01_architecture.md` §11）。
//! 検証の階層は `docs/06_validation_and_realism.md` §1 に従う（`report::Level`）。
//!
//! Terms: PH-30-015

pub mod foundations_a;
pub mod foundations_b;
pub mod labs;
pub mod model_distinctions;
pub mod numerics_a;
pub mod numerics_b;
pub mod numerics_c;

pub mod compare;
pub mod convergence;
pub mod error;
pub mod golden;
pub mod photo;
pub mod photo_compare;
pub mod report;
pub mod solar;
pub mod tolerance;

pub use compare::{Comparison, compare, compare_quantities};
pub use convergence::{OrderEstimate, estimate_order};
pub use error::ValidateError;
pub use golden::{Golden, check_golden, load_golden, save_golden};
pub use report::{Level, Report};
pub use tolerance::Tolerance;
